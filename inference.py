"""Inference runner for all three SRE debugging tasks."""

from __future__ import annotations

import json
import os
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

from models import Action, Observation
from server.healing_agent_environment import HealingAgentEnvironment


def _clean_bool(value: bool) -> str:
    return "true" if value else "false"


def _fmt_reward(value: float) -> str:
    return f"{value:.2f}"


def _derive_action_from_observation(observation: Observation) -> Action:
    logs_blob = " ".join(observation.visible_logs).lower()
    alerts_blob = " ".join(observation.alerts).lower()

    target_service = "api-gateway"
    for candidate in ["payments", "users", "inventory", "search", "notifications", "api-gateway"]:
        if candidate in alerts_blob or candidate in logs_blob:
            target_service = candidate
            break

    history = " ".join(observation.previous_actions)

    if "run_diagnostic_test" not in history:
        if any(k in alerts_blob for k in ["latency", "timeout", "slo"]):
            return Action.run_diagnostic_test("network_trace")
        if any(k in alerts_blob for k in ["rollout", "error rate", "config"]):
            return Action.run_diagnostic_test("config_audit")
        if any(k in logs_blob for k in ["config", "circuit", "rollout", "503", "digest mismatch"]):
            return Action.run_diagnostic_test("config_audit")
        if any(k in logs_blob for k in ["oom", "heap", "memory"]):
            return Action.run_diagnostic_test("heap_dump")
        if any(k in logs_blob for k in ["timeout", "latency", "retry"]):
            return Action.run_diagnostic_test("network_trace")

    if "inspect_service" not in history:
        return Action.inspect_service(target_service)

    if "query_logs" not in history:
        if any(k in logs_blob for k in ["oom", "heap", "memory"]):
            return Action.query_logs(target_service, "memory")
        if any(k in logs_blob for k in ["timeout", "latency", "retry"]):
            return Action.query_logs(target_service, "latency")
        return Action.query_logs(target_service, "config")

    if "memory_leak" in logs_blob or any(k in logs_blob for k in ["oom", "heap"]):
        return Action.apply_fix("fix_memory_limit_payments")

    if "root cause 'misconfiguration'" in logs_blob:
        return Action.apply_fix("fix_circuit_breaker_config_rollout")

    if "root cause 'network_latency'" in logs_blob:
        return Action.apply_fix("fix_connection_pool_timeout_users")

    if "misconfiguration" in logs_blob or any(
        k in logs_blob for k in ["config", "circuit", "rollout", "503", "digest mismatch"]
    ):
        return Action.apply_fix("fix_circuit_breaker_config_rollout")

    if "network_latency" in logs_blob or any(k in logs_blob for k in ["timeout", "latency", "connection"]):
        return Action.apply_fix("fix_connection_pool_timeout_users")

    if observation.step_count <= 2:
        return Action.restart_service(target_service)

    return Action.do_nothing()


def _llm_suggest_action(
    client: Optional[OpenAI], model_name: str, observation: Observation
) -> Optional[Action]:
    if client is None:
        return None

    prompt = {
        "visible_logs": observation.visible_logs,
        "alerts": observation.alerts,
        "metrics": observation.metrics,
        "previous_actions": observation.previous_actions,
        "step_count": observation.step_count,
        "instruction": (
            "Return JSON with keys action_type, service_name, keyword, test_name, fix_id. "
            "Use only allowed actions: inspect_service, query_logs, run_diagnostic_test, "
            "restart_service, apply_fix, do_nothing."
        ),
    }

    try:
        response = client.chat.completions.create(
            model=model_name,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "You are an SRE policy selecting the next debugging action.",
                },
                {"role": "user", "content": json.dumps(prompt)},
            ],
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
        return Action(**data)
    except Exception:
        return None


def run_task(task_name: str, model_name: str, env_name: str, llm_client: Optional[OpenAI]) -> None:
    env = HealingAgentEnvironment(task_name=task_name)
    obs = env.reset()

    rewards: list[float] = []
    done = False

    print(f"[START] task={task_name} env={env_name} model={model_name}")

    while not done:
        suggested = _llm_suggest_action(llm_client, model_name, obs)
        action = suggested if suggested is not None else _derive_action_from_observation(obs)

        error_text = "null"
        reward_value = 0.0
        try:
            obs = env.step(action)
            reward_value = float(obs.reward or 0.0)
            done = bool(obs.done)
        except Exception as ex:
            error_text = str(ex).replace("\n", " ")
            done = False
            reward_value = -0.25
            obs = Observation(
                visible_logs=[],
                metrics={},
                alerts=[],
                previous_actions=[],
                step_count=env.state.step_count,
                done=False,
                reward=reward_value,
            )

        rewards.append(reward_value)
        print(
            "[STEP] "
            f"step={obs.step_count} "
            f"action={action.to_action_str()} "
            f"reward={_fmt_reward(reward_value)} "
            f"done={_clean_bool(done)} "
            f"error={error_text}"
        )

        if obs.step_count >= get_max_steps(task_name):
            done = True

    info = env.info
    rewards_str = ",".join(_fmt_reward(value) for value in rewards)
    print(
        "[END] "
        f"success={_clean_bool(info.success)} "
        f"steps={env.state.step_count} "
        f"score={info.score:.2f} "
        f"rewards={rewards_str}"
    )


def get_max_steps(task_name: str) -> int:
    if task_name == "easy":
        return 8
    if task_name == "medium":
        return 10
    return 12


def main() -> None:
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("API_BASE_URL") or "https://api.groq.com/openai/v1"
    model_name = os.getenv("MODEL_NAME") or "llama-3.1-8b-instant"
    _ = os.getenv("HF_TOKEN")
    _ = os.getenv("IMAGE_NAME")

    llm_client: Optional[OpenAI] = None
    if api_key:
        llm_client = OpenAI(api_key=api_key, base_url=base_url)

    env_name = "healing_agent"
    for task_name in ["easy", "medium", "hard"]:
        run_task(task_name=task_name, model_name=model_name, env_name=env_name, llm_client=llm_client)


if __name__ == "__main__":
    main()
