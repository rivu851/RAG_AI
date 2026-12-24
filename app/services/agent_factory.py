"""Composition root for the agent pipeline (API + workers). Mock adapters are installed ONLY in development/test."""

from __future__ import annotations

from app.agentic.agent_pipeline import AgentPipeline
from app.agentic.memory.checkpoint_store import CheckpointStore
from app.agentic.runtime.approval_manager import ApprovalManager
from app.agentic.tools.api_tool import RestApiAdapter
from app.agentic.tools.crm_tool import CRMAdapter
from app.agentic.tools.demo_tools import MockStack
from app.agentic.tools.email_tool import EmailAdapter, SmtpEmailProvider
from app.agentic.tools.secrets import EnvSecretResolver, SecretResolver
from app.agentic.tools.tool_executor import ToolExecutor
from app.agentic.tools.tool_registry import ToolRegistry
from app.config.database import MongoManager
from app.config.settings import ConfigurationError, Settings
from app.rag.rag_pipeline import RagPipeline
from app.repositories.agents import ensure_agent_indexes
from app.schemas.agent import ToolDefinition
from app.services.backend_client import BackendClient


def build_agent_pipeline(
    settings: Settings, rag: RagPipeline, *, mongo: MongoManager | None = None, backend: BackendClient | None = None,
    checkpoints: CheckpointStore | None = None, secrets: SecretResolver | None = None, mock_stack: MockStack | None = None,
    extra_tools: list[ToolDefinition] | None = None,
) -> AgentPipeline:
    db = rag.db
    try:
        ensure_agent_indexes(db)  # the unique idempotency/approval indexes are what make side-effect dedupe durable
    except Exception as exc:
        raise ConfigurationError("Could not ensure agent runtime indexes (tool_execution_records uniqueness is required)") from exc
    backend = backend or rag.backend
    secrets = secrets or EnvSecretResolver()
    checkpoints = checkpoints or CheckpointStore.from_settings(settings, db)
    real = {
        "rest_api": RestApiAdapter(settings.agent_api_host_allowlist),
        "crm": CRMAdapter(None),  # no real CRM provider ships with this repo: fails closed until one is registered
        "email": EmailAdapter(SmtpEmailProvider()),
    }
    if mock_stack is not None and settings.app_env not in ("development", "test"):
        raise ConfigurationError("Mock adapters can only be installed in development/test")
    registry = ToolRegistry(db, extra=extra_tools)
    executor = ToolExecutor(db, registry, real, secrets, allow_real_side_effects=settings.agent_allow_real_side_effects,
                            mock_adapters=mock_stack.adapters if mock_stack else None, max_abandoned_threads=settings.agent_max_abandoned_tool_threads)
    return AgentPipeline(
        settings=settings, db=db, registry=registry, llm=rag.llm, rag=rag, backend=backend, checkpoints=checkpoints, executor=executor,
        approvals=ApprovalManager(db, backend, default_ttl_seconds=settings.agent_approval_ttl_seconds), versions=rag.versions, secrets=secrets,
    )
