# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Data models for the distributed system debugging environment."""

from typing import Literal, Optional

from openenv.core.env_server.types import Action as OpenEnvAction
from openenv.core.env_server.types import Observation as OpenEnvObservation
from pydantic import BaseModel, Field, model_validator


ActionType = Literal[
    "inspect_service",
    "query_logs",
    "run_diagnostic_test",
    "restart_service",
    "apply_fix",
    "do_nothing",
]


class Action(OpenEnvAction):
    """Typed action space for SRE debugging."""

    action_type: ActionType = Field(..., description="Action identifier")
    service_name: Optional[str] = Field(
        default=None, description="Target service for service-level actions"
    )
    keyword: Optional[str] = Field(default=None, description="Keyword for log queries")
    test_name: Optional[str] = Field(
        default=None, description="Diagnostic test name for test execution"
    )
    fix_id: Optional[str] = Field(default=None, description="Fix identifier")

    @model_validator(mode="after")
    def _validate_arguments(self) -> "Action":
        required = {
            "inspect_service": ["service_name"],
            "query_logs": ["service_name", "keyword"],
            "run_diagnostic_test": ["test_name"],
            "restart_service": ["service_name"],
            "apply_fix": ["fix_id"],
            "do_nothing": [],
        }
        forbidden = {
            "inspect_service": ["keyword", "test_name", "fix_id"],
            "query_logs": ["test_name", "fix_id"],
            "run_diagnostic_test": ["service_name", "keyword", "fix_id"],
            "restart_service": ["keyword", "test_name", "fix_id"],
            "apply_fix": ["service_name", "keyword", "test_name"],
            "do_nothing": ["service_name", "keyword", "test_name", "fix_id"],
        }

        for field_name in required[self.action_type]:
            if getattr(self, field_name) in (None, ""):
                raise ValueError(
                    f"{field_name} is required for action_type='{self.action_type}'"
                )

        for field_name in forbidden[self.action_type]:
            if getattr(self, field_name) not in (None, ""):
                raise ValueError(
                    f"{field_name} must be unset for action_type='{self.action_type}'"
                )
        return self

    def to_action_str(self) -> str:
        """Stable string form used in logs and previous_actions."""
        if self.action_type == "inspect_service":
            return f"inspect_service(service_name={self.service_name})"
        if self.action_type == "query_logs":
            return (
                "query_logs("
                f"service_name={self.service_name},keyword={self.keyword}"
                ")"
            )
        if self.action_type == "run_diagnostic_test":
            return f"run_diagnostic_test(test_name={self.test_name})"
        if self.action_type == "restart_service":
            return f"restart_service(service_name={self.service_name})"
        if self.action_type == "apply_fix":
            return f"apply_fix(fix_id={self.fix_id})"
        return "do_nothing()"

    @classmethod
    def inspect_service(cls, service_name: str) -> "Action":
        return cls(action_type="inspect_service", service_name=service_name)

    @classmethod
    def query_logs(cls, service_name: str, keyword: str) -> "Action":
        return cls(action_type="query_logs", service_name=service_name, keyword=keyword)

    @classmethod
    def run_diagnostic_test(cls, test_name: str) -> "Action":
        return cls(action_type="run_diagnostic_test", test_name=test_name)

    @classmethod
    def restart_service(cls, service_name: str) -> "Action":
        return cls(action_type="restart_service", service_name=service_name)

    @classmethod
    def apply_fix(cls, fix_id: str) -> "Action":
        return cls(action_type="apply_fix", fix_id=fix_id)

    @classmethod
    def do_nothing(cls) -> "Action":
        return cls(action_type="do_nothing")


class Observation(OpenEnvObservation):
    """Partial noisy view exposed to the agent."""

    visible_logs: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    alerts: list[str] = Field(default_factory=list)
    previous_actions: list[str] = Field(default_factory=list)
    step_count: int = Field(default=0)


class Reward(BaseModel):
    """Reward wrapper for structured introspection."""

    value: float = Field(..., ge=-2.0, le=2.0)
    reason: str = Field(default="")


class Info(BaseModel):
    """Deterministic grading and episode debug metadata."""

    task_name: str
    difficulty: str
    root_cause: str
    diagnosed_root_cause: Optional[str] = None
    correct_fix_id: str
    applied_fix_id: Optional[str] = None
    success: bool = False
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    penalties: list[str] = Field(default_factory=list)
    signals_found: list[str] = Field(default_factory=list)


# Backward-compatible exports used by scaffolded server/client code.
HealingAgentAction = Action
HealingAgentObservation = Observation
