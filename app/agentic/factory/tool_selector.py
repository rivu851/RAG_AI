"""Knowledge-base resolution and tool selection. Tools come ONLY from the authorized workspace registry."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pymongo.database import Database

from app.agentic.tools.secrets import SecretResolver
from app.agentic.tools.tool_registry import ToolRegistry
from app.config.settings import Settings
from app.repositories.knowledge import SourceRepository
from app.schemas.agent import AgentRequirements, FactoryStatus, ToolDefinition
from app.schemas.tenant import TenantContext
from app.services.knowledge_version import KnowledgeVersionResolver

_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass
class KnowledgeResolution:
    status: FactoryStatus
    knowledgeBaseId: str
    activeVersion: int = 0
    readySources: int = 0
    notReady: list[dict] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict:
        return {"status": self.status.value, "knowledgeBaseId": self.knowledgeBaseId, "activeVersion": self.activeVersion,
                "readySources": self.readySources, "notReady": self.notReady, "message": self.message}


def resolve_knowledge_base(db: Database, tenant: TenantContext, versions: KnowledgeVersionResolver, *, required: bool) -> KnowledgeResolution:
    """Reuses the existing sources/knowledge_state collections; no new crawler/embedder/vector DB."""
    srcs = list(SourceRepository(db, tenant).find({}, limit=500))
    ready = [s for s in srcs if s.get("status") == "READY"]
    pending = [{"sourceId": str(s["_id"]), "name": s.get("name"), "status": s.get("status")} for s in srcs if s.get("status") != "READY"]
    version = 0
    try:
        version = versions.resolve(tenant)
    except Exception:
        pass
    if required and not ready:
        return KnowledgeResolution(FactoryStatus.DEPENDENCY_NOT_READY, tenant.knowledge_base_id, version, 0, pending, "No READY knowledge sources; ingest and publish knowledge before generating a knowledge-based agent.")
    if required and version < 1:
        return KnowledgeResolution(FactoryStatus.DEPENDENCY_NOT_READY, tenant.knowledge_base_id, version, len(ready), pending, "Knowledge exists but no version is active/published yet.")
    return KnowledgeResolution(FactoryStatus.READY, tenant.knowledge_base_id, version, len(ready), pending)


@dataclass
class ToolSelection:
    tools: list[ToolDefinition]
    missing_capabilities: list[str]
    warnings: list[str]
    capability_map: dict[str, str]  # capability -> toolId


def _score(cap: str, t: ToolDefinition) -> int:
    ctoks = set(_TOKEN.findall(cap.lower()))
    if cap == t.toolId:
        return 100
    if cap == t.operation:
        return 80
    hay = set(_TOKEN.findall(f"{t.toolId} {t.name} {t.operation} {t.description}".lower()))
    return len(ctoks & hay) * 10 if ctoks and ctoks <= hay | {"get", "lookup", "find"} else len(ctoks & hay) * 5


def select_tools(registry: ToolRegistry, tenant: TenantContext, req: AgentRequirements, secrets: SecretResolver, settings: Settings, *, needs_knowledge: bool,
                 suggested: dict[str, str] | None = None, granted_scopes: list[str] | None = None) -> ToolSelection:
    """`suggested` (capability->toolId, e.g. from an LLM) is honored only if the tool exists in the registry."""
    catalog = registry.list(tenant.workspace_id)
    by_id = {t.toolId: t for t in catalog}
    chosen: dict[str, ToolDefinition] = {}
    cap_map: dict[str, str] = {}
    missing: list[str] = []
    warnings: list[str] = []
    caps = list(dict.fromkeys([*req.requiredToolCapabilities, *[i.capability for i in req.intents if i.kind == "action" and i.capability]]))
    for cap in caps:
        t = by_id.get((suggested or {}).get(cap, ""))
        if t is None:
            ranked = sorted(((_score(cap, t_), t_) for t_ in catalog if t_.toolId != "rag_search"), key=lambda x: -x[0])
            t = ranked[0][1] if ranked and ranked[0][0] >= 10 else None
        if t is None:
            missing.append(cap)
            continue
        if t.requiredScopes and granted_scopes is not None and any(s not in granted_scopes for s in t.requiredScopes):
            warnings.append(f"tool '{t.toolId}' needs scopes {t.requiredScopes} that must be granted at publication")
        if t.adapterType != "rag" and not (t.config.get("mock") or t.config.get("mockHandler")) and t.credentialRef and secrets.resolve(tenant.workspace_id, t.credentialRef) is None:
            warnings.append(f"integration for tool '{t.toolId}' is not available (credentials not configured)")
        if t.requiresApproval:
            warnings.append(f"tool '{t.toolId}' requires human approval at runtime")
        chosen[t.toolId] = t
        cap_map[cap] = t.toolId
    if needs_knowledge and "rag_search" in by_id:
        chosen["rag_search"] = by_id["rag_search"]
    return ToolSelection(list(chosen.values()), missing, warnings, cap_map)
