"""Bounded execution: steps, tool calls, wall-clock (active) time, tokens, node visits, retries, concurrency.

Counters live in the checkpointed graph state, so limits survive interrupts and worker restarts; the wall-clock
budget counts *active* execution only (time spent waiting for an approval is not charged)."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

from app.config.settings import Settings
from app.schemas.agent import ExecutionPolicy
from app.utils.exceptions import LimitExceededError


def effective_policy(policy: ExecutionPolicy, settings: Settings) -> ExecutionPolicy:
    """Spec values can never exceed platform ceilings."""
    return policy.model_copy(update={
        "maxSteps": min(policy.maxSteps, settings.agent_max_steps_ceiling),
        "maxToolCalls": min(policy.maxToolCalls, settings.agent_max_tool_calls_ceiling),
        "timeoutSeconds": min(policy.timeoutSeconds, settings.agent_timeout_ceiling_seconds),
        "maxTokens": min(policy.maxTokens, settings.agent_max_tokens_ceiling),
    })


@dataclass
class ExecutionLimits:
    max_steps: int
    max_tool_calls: int
    max_tokens: int
    max_node_visits: int
    time_budget_seconds: float  # remaining ACTIVE budget when this invocation started
    started: float = 0.0

    def __post_init__(self) -> None:
        self.started = self.started or time.monotonic()

    @classmethod
    def from_policy(cls, policy: ExecutionPolicy, settings: Settings, consumed_seconds: float = 0.0) -> "ExecutionLimits":
        p = effective_policy(policy, settings)
        return cls(p.maxSteps, p.maxToolCalls, p.maxTokens, p.maxNodeVisits, max(p.timeoutSeconds - consumed_seconds, 0.0))

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def child(self, *, max_steps_abs: int, timeout_seconds: float) -> "ExecutionLimits":
        return replace(self, max_steps=min(self.max_steps, max_steps_abs), time_budget_seconds=min(self.time_budget_seconds - self.elapsed(), timeout_seconds), started=time.monotonic())

    def check_time(self) -> None:
        if self.elapsed() >= self.time_budget_seconds:
            raise LimitExceededError("Execution time limit reached", details={"limit": "timeoutSeconds"})

    def before_node(self, state: dict, node_id: str, node_max_visits: int | None, visits: int) -> None:
        self.check_time()
        if state.get("stepCount", 0) >= self.max_steps:
            raise LimitExceededError("Step limit reached", details={"limit": "maxSteps"})
        if visits > (node_max_visits or self.max_node_visits):
            raise LimitExceededError(f"Node '{node_id}' exceeded its visit limit", details={"limit": "maxNodeVisits"})
        used = (state.get("usage") or {}).get("totalTokens", 0)
        if used >= self.max_tokens:
            raise LimitExceededError("Token budget exhausted", details={"limit": "maxTokens"})

    def before_tool_call(self, state: dict) -> None:
        if state.get("toolCallCount", 0) >= self.max_tool_calls:
            raise LimitExceededError("Tool call limit reached", details={"limit": "maxToolCalls"})
