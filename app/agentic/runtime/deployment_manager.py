"""Deployment interface, local development runtime, and production isolation plan.

The future Express backend owns lifecycle records and publication/deployment authorization. This module provides
(a) the interface the backend/ops layer calls, (b) a LOCAL, in-process development runtime that is the only
implementation that can run code, and (c) a generator for production isolated-worker configuration.
`IsolatedWorkerPlanner` only EMITS configuration; nothing here claims container/Kubernetes isolation is deployed."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from pymongo.database import Database

from app.config.settings import Settings
from app.schemas.agent import AgentSpecification, AgentStatus
from app.schemas.tenant import TenantContext
from app.utils.exceptions import BadRequestError, ConfigurationError, NotFoundError


class DeploymentRuntime(ABC):
    kind: str = ""

    @abstractmethod
    def prepare(self, spec: AgentSpecification) -> dict[str, Any]: ...


class LocalDevRuntime(DeploymentRuntime):
    """Development only: the agent runs inside the API/worker process."""

    kind = "local"

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db, self.settings = db, settings

    def prepare(self, spec):
        return {"runtimeId": "local-dev", "runtimeClass": "local", "isolation": "none (in-process, development only)"}

    # The helpers below write backend-owned collections and exist ONLY for local demos/tests.
    def _guard(self) -> None:
        if not self.settings.agent_local_deployment_runtime or self.settings.app_env in ("staging", "production"):
            raise ConfigurationError("AGENT_LOCAL_DEPLOYMENT_RUNTIME must be enabled (development only) to write deployments")

    def publish_local(self, tenant: TenantContext, spec: AgentSpecification) -> dict[str, str]:
        self._guard()
        body = spec.model_copy(update={"status": AgentStatus.PUBLISHED})
        body.specHash = body.canonical_hash()
        doc = body.model_dump(mode="json")
        now = datetime.now(timezone.utc)
        spec_id = self.db["agent_specs"].insert_one({**doc, "createdAt": now}).inserted_id
        self.db["deployments"].update_many({"workspaceId": tenant.workspace_id, "assistantId": tenant.assistant_id, "status": "ACTIVE"}, {"$set": {"status": "SUPERSEDED"}})
        dep = self.db["deployments"].insert_one({"workspaceId": tenant.workspace_id, "assistantId": tenant.assistant_id, "agentSpecId": spec_id, "version": spec.version, "runtimeId": "local-dev", "status": "ACTIVE", "createdAt": now})
        return {"agentSpecId": str(spec_id), "deploymentId": str(dep.inserted_id)}

    def rollback_local(self, tenant: TenantContext, to_version: int) -> dict[str, str]:
        self._guard()
        spec = self.db["agent_specs"].find_one({"workspaceId": tenant.workspace_id, "assistantId": tenant.assistant_id, "version": to_version, "status": "PUBLISHED"})
        if spec is None:
            raise NotFoundError(f"No published version {to_version} to roll back to")
        self.db["deployments"].update_many({"workspaceId": tenant.workspace_id, "assistantId": tenant.assistant_id, "status": "ACTIVE"}, {"$set": {"status": "SUPERSEDED"}})
        dep = self.db["deployments"].insert_one({"workspaceId": tenant.workspace_id, "assistantId": tenant.assistant_id, "agentSpecId": spec["_id"], "version": to_version, "runtimeId": "local-dev", "status": "ACTIVE", "createdAt": datetime.now(timezone.utc)})
        return {"deploymentId": str(dep.inserted_id), "agentSpecId": str(spec["_id"])}

    def disable_local(self, tenant: TenantContext) -> int:
        self._guard()
        return self.db["deployments"].update_many({"workspaceId": tenant.workspace_id, "assistantId": tenant.assistant_id, "status": "ACTIVE"}, {"$set": {"status": "DISABLED"}}).modified_count


class IsolatedWorkerPlanner(DeploymentRuntime):
    """Emits the production deployment configuration (NOT applied, NOT verified by this repository)."""

    kind = "isolated_worker"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def prepare(self, spec: AgentSpecification) -> dict[str, Any]:
        d = spec.deployment
        ws = spec.workspaceId
        return {
            "runtimeId": f"agent-{ws}-{spec.assistantId}-v{spec.version}"[:63].lower(),
            "runtimeClass": "isolated_worker",
            "status": "PLAN_ONLY_NOT_DEPLOYED",
            "workload": {
                "image": "ragbot-ai-worker:<pinned-digest>", "command": ["celery", "-A", "app.workers.celery_app", "worker", "-Q", f"agents.{ws}"],
                "resources": {"limits": {"cpu": d.cpuLimit, "memory": d.memoryLimit}, "requests": {"cpu": "250m", "memory": "512Mi"}},
                "securityContext": {"runAsNonRoot": True, "readOnlyRootFilesystem": True, "allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
                "serviceAccount": d.workloadIdentity or f"sa-agent-{ws}",
            },
            "network": {"policy": d.networkPolicy, "egressAllowlist": d.egressAllowlist, "mustBlock": ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "127.0.0.0/8", "fc00::/7"]},
            "secrets": {"scope": d.secretsScope or f"workspace/{ws}", "mount": "per-workspace secret manager path only", "exposedToLlm": False},
            "requirements": ["Network-level egress restrictions are MANDATORY (application checks are defence in depth)", "Workload identity bound to this workspace only", "Per-workspace secret manager scope"],
        }


def verify_publishable(spec: AgentSpecification) -> None:
    if spec.status not in (AgentStatus.TESTED, AgentStatus.PUBLISHED):
        raise BadRequestError("Only TESTED specifications can be prepared for publication")
