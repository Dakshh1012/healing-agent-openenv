"""Core simulator for distributed system debugging tasks."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

try:
    from .models import Action, Info
    from .tasks import TaskSpec, grade_score
except ImportError:
    from models import Action, Info
    from tasks import TaskSpec, grade_score


ROOT_CAUSE_FIXES = {
    "memory_leak": "fix_memory_limit_payments",
    "network_latency": "fix_connection_pool_timeout_users",
    "misconfiguration": "fix_circuit_breaker_config_rollout",
    "deadlock": "fix_lock_ordering",
}


@dataclass
class EpisodeStats:
    relevant_actions: int = 0
    irrelevant_actions: int = 0
    repeated_actions: int = 0
    wrong_fix_attempts: int = 0
    diagnosed_correctly: bool = False
    success: bool = False
    applied_fix_id: Optional[str] = None
    discovered_signals: set[str] = field(default_factory=set)
    penalties: list[str] = field(default_factory=list)


class SystemSimulator:
    """Stateful simulator with hidden state and noisy observations."""

    def __init__(self, task: TaskSpec, seed: int = 0):
        self.task = task
        self.seed = seed
        self.rng = random.Random(seed)
        self.step_count = 0
        self.previous_actions: list[str] = []
        self.visible_logs: list[str] = []
        self.stats = EpisodeStats()
        self.hidden_root_cause = task.root_cause
        self.hidden_affected = set(task.affected_services)

        self.true_metrics: dict[str, float] = {}
        self._build_true_metrics()
        self._prime_initial_logs()

    def _build_true_metrics(self) -> None:
        for service in self.task.all_services:
            hot = service in self.hidden_affected
            self.true_metrics[f"{service}.cpu"] = 84.0 if hot else 36.0
            self.true_metrics[f"{service}.memory"] = 88.0 if hot else 42.0
            self.true_metrics[f"{service}.latency_ms"] = 620.0 if hot else 120.0

        if self.hidden_root_cause == "network_latency":
            for service in self.hidden_affected:
                self.true_metrics[f"{service}.cpu"] -= 10.0
                self.true_metrics[f"{service}.latency_ms"] += 250.0
        elif self.hidden_root_cause == "misconfiguration":
            for service in self.hidden_affected:
                self.true_metrics[f"{service}.latency_ms"] += 420.0
        elif self.hidden_root_cause == "memory_leak":
            for service in self.hidden_affected:
                self.true_metrics[f"{service}.memory"] += 7.0

    def _prime_initial_logs(self) -> None:
        if self.task.clear_logs:
            svc = self.task.affected_services[0]
            if self.hidden_root_cause == "memory_leak":
                self.visible_logs.extend(
                    [
                        f"{svc}: worker restarted after OOM killed",
                        f"{svc}: heap growth exceeded threshold",
                    ]
                )
            else:
                self.visible_logs.append(f"{svc}: repeated failures detected")
        else:
            self.visible_logs.extend(
                [
                    "api-gateway: intermittent 503 from downstream",
                    "users: retry budget exhausted on one shard",
                ]
            )
            if self.task.noise_level > 0.2:
                self.visible_logs.append("search: warning transient cache eviction storm")

    def _noise(self, value: float) -> float:
        spread = max(0.5, self.task.noise_level * 100.0)
        return value + self.rng.uniform(-spread, spread)

    def observed_metrics(self) -> dict[str, float]:
        return {
            metric: round(self._noise(value), 2) for metric, value in self.true_metrics.items()
        }

    def observed_alerts(self) -> list[str]:
        alerts = []
        for service in self.task.affected_services:
            if self.hidden_root_cause == "memory_leak":
                alerts.append(f"{service}: memory pressure critical")
            elif self.hidden_root_cause == "network_latency":
                alerts.append(f"{service}: p95 latency above SLO")
            elif self.hidden_root_cause == "misconfiguration":
                alerts.append(f"{service}: error rate elevated after recent rollout")
            else:
                alerts.append(f"{service}: instability detected")

        for false_alert in self.task.false_alerts:
            if self.rng.random() < self.task.noise_level + 0.15:
                alerts.append(false_alert)

        return alerts

    def _mark_repetition(self, action_str: str) -> float:
        if action_str in self.previous_actions:
            self.stats.repeated_actions += 1
            self.stats.penalties.append("repeated_action")
            return -0.12
        return 0.0

    def _inspect_service(self, action: Action) -> tuple[float, list[str], list[str]]:
        reward = 0.0
        logs: list[str] = []
        signals: list[str] = []
        if action.service_name in self.hidden_affected:
            reward += 0.18
            self.stats.relevant_actions += 1
            signals.append(action.service_name or "")
            if self.hidden_root_cause == "memory_leak":
                logs.append(f"{action.service_name}: resident memory keeps climbing")
            elif self.hidden_root_cause == "network_latency":
                logs.append(f"{action.service_name}: upstream request timeout spikes")
            elif self.hidden_root_cause == "misconfiguration":
                logs.append(f"{action.service_name}: config digest mismatch across pods")
        else:
            reward -= 0.08
            self.stats.irrelevant_actions += 1
            logs.append(f"{action.service_name}: no abnormal behavior observed")
        return reward, logs, signals

    def _query_logs(self, action: Action) -> tuple[float, list[str], list[str]]:
        reward = 0.0
        logs: list[str] = []
        signals: list[str] = []
        keyword = (action.keyword or "").lower()
        is_relevant_service = action.service_name in self.hidden_affected
        is_relevant_keyword = keyword in self.task.relevant_keywords

        if is_relevant_service and is_relevant_keyword:
            reward += 0.22
            self.stats.relevant_actions += 1
            signals.append(keyword)
            logs.append(
                f"{action.service_name}: keyword '{keyword}' found near {self.hidden_root_cause} symptom"
            )
        else:
            reward -= 0.09
            self.stats.irrelevant_actions += 1
            logs.append(
                f"{action.service_name}: query for '{keyword}' returned unrelated traces"
            )

        return reward, logs, signals

    def _run_test(self, action: Action) -> tuple[float, list[str], list[str]]:
        test = (action.test_name or "").lower()
        if test in self.task.relevant_tests:
            self.stats.relevant_actions += 1
            self.stats.diagnosed_correctly = True
            return (
                0.26,
                [f"diagnostic {test}: points to root cause '{self.hidden_root_cause}'"],
                [self.hidden_root_cause],
            )

        self.stats.irrelevant_actions += 1
        return (-0.10, [f"diagnostic {test}: inconclusive"], [])

    def _restart_service(self, action: Action) -> tuple[float, list[str], list[str]]:
        if action.service_name in self.hidden_affected:
            self.stats.relevant_actions += 1
            return (
                0.05,
                [f"{action.service_name}: restarted, symptom returned after short recovery"],
                ["restart_attempt"],
            )

        self.stats.irrelevant_actions += 1
        return (-0.07, [f"{action.service_name}: restarted, no impact on incident"], [])

    def _apply_fix(self, action: Action) -> tuple[float, list[str], list[str], bool]:
        self.stats.applied_fix_id = action.fix_id
        if action.fix_id == self.task.correct_fix_id:
            self.stats.success = True
            self.stats.relevant_actions += 1
            return (
                1.0,
                [f"fix '{action.fix_id}' applied successfully, incident resolved"],
                ["fix_success"],
                True,
            )

        self.stats.wrong_fix_attempts += 1
        self.stats.penalties.append("wrong_fix")
        return (
            -0.35,
            [f"fix '{action.fix_id}' had no effect on the incident"],
            ["wrong_fix_attempt"],
            False,
        )

    def step(self, action: Action) -> tuple[float, bool, list[str]]:
        self.step_count += 1
        action_str = action.to_action_str()

        reward = self._mark_repetition(action_str)
        new_logs: list[str] = []
        signals: list[str] = []
        done = False

        if action.action_type == "inspect_service":
            r, logs, sig = self._inspect_service(action)
            reward += r
            new_logs.extend(logs)
            signals.extend(sig)
        elif action.action_type == "query_logs":
            r, logs, sig = self._query_logs(action)
            reward += r
            new_logs.extend(logs)
            signals.extend(sig)
        elif action.action_type == "run_diagnostic_test":
            r, logs, sig = self._run_test(action)
            reward += r
            new_logs.extend(logs)
            signals.extend(sig)
        elif action.action_type == "restart_service":
            r, logs, sig = self._restart_service(action)
            reward += r
            new_logs.extend(logs)
            signals.extend(sig)
        elif action.action_type == "apply_fix":
            r, logs, sig, fix_done = self._apply_fix(action)
            reward += r
            new_logs.extend(logs)
            signals.extend(sig)
            done = fix_done
        else:
            reward -= 0.10
            self.stats.irrelevant_actions += 1
            self.stats.penalties.append("wasted_step")
            new_logs.append("no operation performed while incident remained active")

        if not signals:
            reward -= 0.04

        self.previous_actions.append(action_str)
        self.visible_logs.extend(new_logs)
        self.stats.discovered_signals.update(signals)

        if self.step_count >= self.task.max_steps:
            done = True

        reward = max(-1.0, min(1.2, reward))
        return reward, done, new_logs

    def build_info(self) -> Info:
        score = grade_score(
            diagnosed_correctly=self.stats.diagnosed_correctly,
            correct_fix_applied=self.stats.success,
            relevant_actions=self.stats.relevant_actions,
            irrelevant_actions=self.stats.irrelevant_actions,
            repeated_actions=self.stats.repeated_actions,
            wrong_fix_attempts=self.stats.wrong_fix_attempts,
            steps_used=self.step_count,
            max_steps=self.task.max_steps,
        )
        return Info(
            task_name=self.task.name,
            difficulty=self.task.difficulty,
            root_cause=self.hidden_root_cause,
            diagnosed_root_cause=(
                self.hidden_root_cause if self.stats.diagnosed_correctly else None
            ),
            correct_fix_id=self.task.correct_fix_id,
            applied_fix_id=self.stats.applied_fix_id,
            success=self.stats.success,
            score=score,
            penalties=self.stats.penalties,
            signals_found=sorted(self.stats.discovered_signals),
        )
