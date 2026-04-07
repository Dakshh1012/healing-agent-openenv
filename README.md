---
title: Healing Agent Environment Server
emoji: ":satellite:"
colorFrom: red
colorTo: blue
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
    - openenv
    - sre
    - debugging
---

# Distributed System Debugging Simulator (SRE Environment)

## 1. Environment Description

This OpenEnv environment simulates a production microservices incident where an SRE agent must diagnose and fix failures under noisy and partial observability. The simulator contains hidden incident truth and only exposes imperfect operational signals.

The environment is designed for reinforcement learning, tool-using agents, and policy evaluation workflows.

## 2. Real-World Motivation

Real incidents rarely expose root cause directly. Operators must correlate noisy logs, uncertain metrics, and occasionally misleading alerts under time pressure. This simulator reproduces those constraints and rewards effective investigative strategy rather than one-shot guessing.

## 3. Action Space

Typed actions (strict validation):

- `inspect_service(service_name: str)`
- `query_logs(service_name: str, keyword: str)`
- `run_diagnostic_test(test_name: str)`
- `restart_service(service_name: str)`
- `apply_fix(fix_id: str)`
- `do_nothing()`

## 4. Observation Space

Each step returns:

- `visible_logs: list[str]`
- `metrics: dict[str, float]`
- `alerts: list[str]`
- `previous_actions: list[str]`
- `step_count: int`

The observation is partial and noisy by task difficulty.

## 5. Task Descriptions

### EASY

- Single service failure
- Clear logs
- Low noise
- Root cause family: memory leak
- Max steps: 8

### MEDIUM

- Multi-service issue
- Partial + misleading logs
- Moderate noise
- Root cause family: network latency
- Max steps: 10

### HARD

- Cascading/configuration-driven failure
- High noise and false positives
- Requires multi-step investigation and targeted fix
- Root cause family: misconfiguration
- Max steps: 12

All tasks include deterministic graders returning scores in [0.0, 1.0].

## 6. Reward Design

Dense shaping reward includes:

- Positive:
    - Inspecting affected services
    - Querying relevant logs
    - Running relevant diagnostics
    - Correct root-cause narrowing
- Negative:
    - Repeated actions
    - Irrelevant actions
    - Wasted/no-op steps
    - Wrong fix attempts
- Final:
    - Correct fix: +1.0 terminal reward
    - Wrong fix: penalty and continued episode until max steps or success

Deterministic grading emphasizes diagnosis quality, fix correctness, efficiency, and penalties.

## 7. Setup

### Python setup

```bash
pip install -r server/requirements.txt
```

### Validate environment

```bash
openenv validate
```

### Run server locally

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

### Docker build

```bash
docker build -t healing_agent-env:latest -f server/Dockerfile .
```

### Docker run

```bash
docker run --rm -p 8000:8000 healing_agent-env:latest
```

Server endpoints (HTTP 200):

- `POST /reset`
- `POST /step`
- `GET /state`

## 8. Running inference.py

1. Copy environment variables:

```bash
cp .env.example .env
```

2. Configure `.env`:

- `GROQ_API_KEY`
- `HF_TOKEN`
- `API_BASE_URL`
- `MODEL_NAME`
- `IMAGE_NAME`

`GROQ_API_KEY` is the primary key used by `inference.py`.

3. Run inference:

```bash
python inference.py
```

The script runs all three tasks and prints strict lines only:

- `[START] task=<task_name> env=<env_name> model=<model_name>`
- `[STEP] step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>`
- `[END] success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...>`

## 9. Expected Baseline Scores

Heuristic baseline (no external LLM) typically lands in these ranges:

- EASY: 0.70 - 1.00
- MEDIUM: 0.50 - 0.90
- HARD: 0.35 - 0.80

With a tuned model policy and strong tool-use prompting, all tasks can achieve near-perfect score.

## Performance Constraints

- Designed to run within 2 vCPU and 8GB RAM.
- Inference completes well under 20 minutes for standard model and network conditions.

## Hugging Face Spaces Deployment

Deploy with OpenEnv tooling:

```bash
openenv push
```

The repository includes `openenv.yaml` and a Docker server entrypoint compatible with Spaces.
