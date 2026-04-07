# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Distributed system debugging environment implementation."""

from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import Action, Info, Observation
    from ..simulator import SystemSimulator
    from ..tasks import get_task
except ImportError:
    from models import Action, Info, Observation
    from simulator import SystemSimulator
    from tasks import get_task


class HealingAgentEnvironment(Environment):
    """SRE debugging environment with hidden root-cause simulator."""

    # Enable concurrent WebSocket sessions.
    # Set to True if your environment isolates state between instances.
    # When True, multiple WebSocket clients can connect simultaneously, each
    # getting their own environment instance (when using factory mode in app.py).
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self, task_name: str = "easy", seed: int = 0):
        """Initialize environment for a task difficulty."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count = 0
        self._task_name = task_name
        self._seed = seed
        self._simulator = None
        self._last_info: Info | None = None

    def reset(self) -> Observation:
        """Reset environment and return initial noisy partial observation."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1
        task = get_task(self._task_name)
        self._simulator = SystemSimulator(task=task, seed=self._seed + self._reset_count)
        self._last_info = self._simulator.build_info()

        return Observation(
            visible_logs=list(self._simulator.visible_logs),
            metrics=self._simulator.observed_metrics(),
            alerts=self._simulator.observed_alerts(),
            previous_actions=[],
            step_count=0,
            done=False,
            reward=0.0,
            metadata={
                "task": task.name,
                "difficulty": task.difficulty,
                "max_steps": task.max_steps,
            },
        )

    def step(self, action: Action) -> Observation:  # type: ignore[override]
        """Apply action and return next observation with dense reward."""
        if self._simulator is None:
            self.reset()

        assert self._simulator is not None
        self._state.step_count += 1

        reward, done, _ = self._simulator.step(action)
        info = self._simulator.build_info()
        self._last_info = info

        return Observation(
            visible_logs=list(self._simulator.visible_logs[-8:]),
            metrics=self._simulator.observed_metrics(),
            alerts=self._simulator.observed_alerts(),
            previous_actions=list(self._simulator.previous_actions),
            step_count=self._state.step_count,
            done=done,
            reward=reward,
            metadata={
                "task": info.task_name,
                "difficulty": info.difficulty,
                "score": info.score,
                "success": info.success,
                "diagnosed_root_cause": info.diagnosed_root_cause,
                "applied_fix_id": info.applied_fix_id,
                "correct_fix_id": info.correct_fix_id,
            },
        )

    @property
    def state(self) -> State:
        """Get current OpenEnv state payload."""
        return self._state

    @property
    def info(self) -> Info:
        """Return the latest deterministic grading info."""
        if self._last_info is None:
            self.reset()
        assert self._last_info is not None
        return self._last_info
