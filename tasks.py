"""Task catalog and deterministic grading rules."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskSpec:
	name: str
	difficulty: str
	max_steps: int
	root_cause: str
	affected_services: tuple[str, ...]
	all_services: tuple[str, ...]
	clear_logs: bool
	noise_level: float
	correct_fix_id: str
	relevant_keywords: tuple[str, ...]
	relevant_tests: tuple[str, ...]
	false_alerts: tuple[str, ...] = field(default_factory=tuple)


TASKS: dict[str, TaskSpec] = {
	"easy": TaskSpec(
		name="easy",
		difficulty="easy",
		max_steps=8,
		root_cause="memory_leak",
		affected_services=("payments",),
		all_services=("api-gateway", "payments", "users", "inventory"),
		clear_logs=True,
		noise_level=0.08,
		correct_fix_id="fix_memory_limit_payments",
		relevant_keywords=("oom", "heap", "gc", "memory"),
		relevant_tests=("heap_dump", "memory_profile"),
		false_alerts=("inventory p95 slightly elevated",),
	),
	"medium": TaskSpec(
		name="medium",
		difficulty="medium",
		max_steps=10,
		root_cause="network_latency",
		affected_services=("api-gateway", "users"),
		all_services=("api-gateway", "payments", "users", "inventory", "search"),
		clear_logs=False,
		noise_level=0.22,
		correct_fix_id="fix_connection_pool_timeout_users",
		relevant_keywords=("timeout", "latency", "retry", "connection"),
		relevant_tests=("network_trace", "latency_probe"),
		false_alerts=("search cpu transient spike", "payments warning: slow cron"),
	),
	"hard": TaskSpec(
		name="hard",
		difficulty="hard",
		max_steps=12,
		root_cause="misconfiguration",
		affected_services=("api-gateway", "payments", "inventory"),
		all_services=(
			"api-gateway",
			"payments",
			"users",
			"inventory",
			"search",
			"notifications",
		),
		clear_logs=False,
		noise_level=0.35,
		correct_fix_id="fix_circuit_breaker_config_rollout",
		relevant_keywords=("config", "circuit", "503", "dependency"),
		relevant_tests=("config_audit", "dependency_chain_check", "rollback_simulation"),
		false_alerts=(
			"notifications queue depth warning",
			"users memory nearing threshold",
		),
	),
}


def get_task(task_name: str) -> TaskSpec:
	"""Return task spec by name."""
	key = task_name.strip().lower()
	if key not in TASKS:
		valid = ", ".join(sorted(TASKS.keys()))
		raise ValueError(f"Unknown task '{task_name}'. Valid tasks: {valid}")
	return TASKS[key]


def grade_score(
	*,
	diagnosed_correctly: bool,
	correct_fix_applied: bool,
	relevant_actions: int,
	irrelevant_actions: int,
	repeated_actions: int,
	wrong_fix_attempts: int,
	steps_used: int,
	max_steps: int,
) -> float:
	"""Deterministic score in [0, 1] for all tasks."""
	diagnosis_part = 0.45 if diagnosed_correctly else 0.0
	progress_part = min(0.30, 0.06 * relevant_actions)
	efficiency_part = 0.15 * max(0.0, (max_steps - steps_used) / max_steps)
	fix_part = 0.40 if correct_fix_applied else 0.0

	penalties = (
		min(0.25, 0.04 * irrelevant_actions)
		+ min(0.20, 0.05 * repeated_actions)
		+ min(0.35, 0.12 * wrong_fix_attempts)
	)

	raw = diagnosis_part + progress_part + efficiency_part + fix_part - penalties
	if correct_fix_applied:
		return 1.0
	return max(0.0, min(1.0, raw))
