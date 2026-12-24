"""Thin executor around a compiled graph: start / resume (approval) / recover (worker restart)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langgraph.types import Command

from app.schemas.agent import RunStatus


@dataclass
class ExecutionOutcome:
    status: RunStatus
    state: dict[str, Any]
    interrupt: dict[str, Any] | None = None


class GraphExecutor:
    def __init__(self, graph, config: dict, recursion_limit: int) -> None:
        self.graph = graph
        self.config = {**config, "recursion_limit": recursion_limit}

    def _outcome(self, result: dict | None) -> ExecutionOutcome:
        snapshot = self.graph.get_state(self.config)
        values = dict(snapshot.values or {})
        pending = [i for t in (snapshot.tasks or []) for i in (getattr(t, "interrupts", None) or [])]
        if pending:
            value = pending[0].value if isinstance(pending[0].value, dict) else {}
            return ExecutionOutcome(RunStatus.APPROVAL_REQUIRED, values, value)
        raw = values.get("executionStatus")
        status = RunStatus(raw) if raw in ("COMPLETED", "FAILED", "CANCELLED") else RunStatus.FAILED
        return ExecutionOutcome(status, values)

    def start(self, initial: dict[str, Any]) -> ExecutionOutcome:
        return self._outcome(self.graph.invoke(initial, self.config))

    def resume(self, resume_value: dict[str, Any]) -> ExecutionOutcome:
        return self._outcome(self.graph.invoke(Command(resume=resume_value), self.config))

    def recover(self) -> ExecutionOutcome:
        """Continue from the last persisted checkpoint (e.g. after a worker crash)."""
        return self._outcome(self.graph.invoke(None, self.config))

    def snapshot(self) -> dict[str, Any]:
        return dict(self.graph.get_state(self.config).values or {})
