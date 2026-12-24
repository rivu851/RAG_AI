"""Adapter contract + shared result type."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.schemas.agent import ToolDefinition


@dataclass
class AdapterContext:
    workspace_id: str
    run_id: str
    secret: dict | None  # resolved credential material - adapters only, never logged or returned
    idempotency_key: str | None = None
    sandbox: bool = False


@dataclass
class ToolOutcome:
    output: dict[str, Any]
    side_effect_performed: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class AdapterTimeout(Exception):
    """Raised by adapters that enforce their own deadline. `request_sent` says whether the request may have reached the remote system."""

    def __init__(self, message: str = "timeout", *, request_sent: bool = True) -> None:
        super().__init__(message)
        self.request_sent = request_sent


class ToolAdapter(ABC):
    adapter_type: str = ""
    is_mock: bool = False
    # "deadline": the adapter enforces its own socket-level deadline (cancellable, e.g. httpx) and returns by itself
    # "thread"  : runs in a worker thread; a timeout ABANDONS the thread, it does not stop the operation
    # "process" : runs in a killable child process (blocking vendor SDKs); the adapter must be picklable
    execution_mode: str = "thread"

    @abstractmethod
    def execute(self, tool: ToolDefinition, args: dict[str, Any], ctx: AdapterContext) -> ToolOutcome: ...

    def dry_run(self, tool: ToolDefinition, args: dict[str, Any], ctx: AdapterContext) -> ToolOutcome:
        """Sandbox/draft behaviour: never touches external systems."""
        if tool.sandboxResponse is not None:
            return ToolOutcome(dict(tool.sandboxResponse), False, {"dryRun": True})
        return ToolOutcome({"dryRun": True, "operation": tool.operation}, False, {"dryRun": True})
