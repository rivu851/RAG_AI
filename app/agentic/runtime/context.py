"""Per-invocation runtime context shared by node implementations (not persisted)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from app.agentic.runtime.execution_limits import ExecutionLimits
from app.config.llm_config import LLMProvider
from app.config.settings import Settings
from app.schemas.agent import AgentSpecification
from app.schemas.tenant import TenantContext
from app.agentic.runtime.concurrency import LeaseLost
from app.utils.exceptions import AppError
from app.utils.redaction import redact


class RunCancelled(AppError):
    status_code, code = 409, "run_cancelled"


@dataclass
class RuntimeContext:
    tenant: TenantContext
    spec: AgentSpecification
    run_id: str
    conversation_id: str
    knowledge_version: int
    settings: Settings
    llm: LLMProvider | None
    rag: Any  # RagTool
    executor: Any  # ToolExecutor
    approvals: Any  # ApprovalManager
    limits: ExecutionLimits
    memory: Any  # ConversationMemory
    backend: Any = None
    sandbox: bool = False
    requested_by: str | None = None
    permitted_tools: list[str] | None = None  # set inside subgraphs
    recorder: Callable[[str, dict], None] = lambda t, d: None
    cancelled: Callable[[], bool] = lambda: False
    secrets_to_redact: list[str] = field(default_factory=list)
    lease: Any = None  # concurrency Lease; heartbeat at every node boundary

    def emit(self, type_: str, **data: Any) -> None:
        self.recorder(type_, redact(data, self.secrets_to_redact))

    def check_cancel(self) -> None:
        if self.cancelled():
            raise RunCancelled("Run was cancelled")
        if self.lease is not None and not self.lease.renew():
            raise LeaseLost("The concurrency lease for this run was lost (expired and re-granted); stopping to respect workspace limits")
