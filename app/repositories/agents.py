"""Agent repositories.

AI-owned runtime collections: agent_runs, tool_execution_records (+ agent_checkpoints via the checkpointer).
Backend-owned configuration collections (agent_specs, deployments, tools, action_approvals) are READ-ONLY
here except through the explicit local-development deployment runtime."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from bson import ObjectId
from pymongo import ASCENDING, IndexModel, ReturnDocument
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from app.repositories.base import TenantRepository
from app.schemas.agent import AgentSpecification, AgentStatus
from app.schemas.tenant import TenantContext
from app.utils.exceptions import ConflictError, NotFoundError


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AgentRunRepository(TenantRepository):
    collection_name = "agent_runs"
    MAX_EVENTS = 300

    def create(self, doc: dict[str, Any]) -> ObjectId:
        now = utcnow()
        return self.insert_one({"createdAt": now, "updatedAt": now, "events": [], "eventSeq": 0, **doc})

    def get(self, run_id: str) -> dict[str, Any]:
        if not ObjectId.is_valid(run_id):
            raise NotFoundError("Run not found")
        doc = self.find_one({"_id": ObjectId(run_id)})
        if not doc:
            raise NotFoundError("Run not found")  # also the answer for other tenants' runs
        return doc

    def set(self, run_id: str, **fields: Any) -> None:
        self.update_one({"_id": ObjectId(run_id)}, {"$set": {**fields, "updatedAt": utcnow()}})

    def transition(self, run_id: str, from_status: list[str], to_status: str, **fields: Any) -> dict[str, Any]:
        """Atomic compare-and-set; used to make resume/cancel race-free."""
        doc = self.find_one_and_update(
            {"_id": ObjectId(run_id), "status": {"$in": from_status}},
            {"$set": {"status": to_status, "updatedAt": utcnow(), **fields}},
        )
        if not doc:
            current = self.get(run_id)["status"]
            raise ConflictError(f"Run is {current}; expected one of {', '.join(from_status)}")
        return doc

    def append_event(self, run_id: str, event: dict[str, Any]) -> int:
        doc = self.find_one_and_update({"_id": ObjectId(run_id)}, {"$inc": {"eventSeq": 1}})
        seq = int(doc["eventSeq"])
        self.update_one(
            {"_id": ObjectId(run_id)},
            {"$push": {"events": {"$each": [{"seq": seq, "ts": utcnow().isoformat(), **event}], "$slice": -self.MAX_EVENTS}}},
        )
        return seq

    def stale_running(self, older_than_seconds: int) -> list[dict[str, Any]]:
        cutoff = utcnow() - timedelta(seconds=older_than_seconds)
        return list(self.find({"status": "RUNNING", "updatedAt": {"$lt": cutoff}}, limit=100))


class ToolExecutionRepository(TenantRepository):
    collection_name = "tool_execution_records"

    def begin(self, doc: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Insert a STARTED record. Returns (record, created). If the idempotency key exists the existing record is returned."""
        now = utcnow()
        full = {"status": "STARTED", "attempts": 1, "createdAt": now, "updatedAt": now, **doc}
        try:
            self.insert_one(full)
            return self.find_one({"idempotencyKey": doc["idempotencyKey"]}), True
        except DuplicateKeyError:
            existing = self.find_one({"idempotencyKey": doc["idempotencyKey"]})
            if existing is None:  # unique clash on approvalId from a different action: replay of a consumed approval
                raise ConflictError("Approval has already been used for another action") from None
            return existing, False

    def complete(self, key: str, status: str, **fields: Any) -> None:
        self.update_one({"idempotencyKey": key}, {"$set": {"status": status, "updatedAt": utcnow(), **fields}})

    def bump_attempt(self, key: str) -> None:
        self.update_one({"idempotencyKey": key}, {"$inc": {"attempts": 1}, "$set": {"updatedAt": utcnow()}})

    def approval_used(self, approval_id: str) -> dict[str, Any] | None:
        return self.find_one({"approvalId": approval_id})


class SpecReader:
    """Read-only access to backend-owned `agent_specs` / `deployments`."""

    def __init__(self, db: Database, tenant: TenantContext) -> None:
        self._db, self._t = db, tenant

    def _deployment(self, deployment_id: str | None = None) -> dict[str, Any] | None:
        flt: dict[str, Any] = {"workspaceId": self._t.workspace_id, "assistantId": self._t.assistant_id, "status": "ACTIVE"}
        if deployment_id and ObjectId.is_valid(deployment_id):
            flt["_id"] = ObjectId(deployment_id)
        return self._db["deployments"].find_one(flt, sort=[("version", -1)])

    def resolve_published(self, version: int | None = None) -> tuple[dict[str, Any], AgentSpecification]:
        """Only a spec referenced by an ACTIVE deployment of THIS workspace+assistant can run."""
        dep = self._deployment()
        if dep is None:
            raise NotFoundError("No active deployment for this assistant")
        if version is not None and dep.get("version") != version:
            raise NotFoundError("Requested agent version is not the active deployment")
        doc = self._db["agent_specs"].find_one(
            {"_id": dep["agentSpecId"] if isinstance(dep["agentSpecId"], ObjectId) else ObjectId(str(dep["agentSpecId"])),
             "workspaceId": self._t.workspace_id, "assistantId": self._t.assistant_id}
        )
        if doc is None:
            raise NotFoundError("Deployed agent specification not found")
        if doc.get("status") != AgentStatus.PUBLISHED.value:
            raise ConflictError("Deployed specification is not PUBLISHED")
        spec = spec_from_doc(doc)
        return {"deploymentId": str(dep["_id"]), "agentSpecId": str(doc["_id"]), "runtimeId": dep.get("runtimeId")}, spec


def spec_from_doc(doc: dict[str, Any]) -> AgentSpecification:
    d = {k: v for k, v in doc.items() if k not in ("_id", "createdAt", "updatedAt")}
    d["workspaceId"] = str(d["workspaceId"])
    d["assistantId"] = str(d["assistantId"])
    spec = AgentSpecification.model_validate(d)
    if spec.specHash and spec.specHash != spec.canonical_hash():
        raise ConflictError("Published specification failed its integrity check (hash mismatch)")
    return spec


def ensure_agent_indexes(db: Database, *, include_backend_owned: bool = False) -> list[str]:
    """AI-owned collections always; backend-owned ones only for local dev/test or when ops asks (scripts/create_agent_indexes.py)."""
    created: list[str] = []
    plan = {
        "agent_runs": [
            IndexModel([("workspaceId", ASCENDING), ("assistantId", ASCENDING), ("status", ASCENDING)], name="run_tenant_status"),
            IndexModel([("workspaceId", ASCENDING), ("conversationId", ASCENDING), ("createdAt", -1)], name="run_conversation"),
            IndexModel([("updatedAt", ASCENDING)], name="run_ttl", expireAfterSeconds=90 * 86400),
        ],
        "tool_execution_records": [
            IndexModel([("workspaceId", ASCENDING), ("idempotencyKey", ASCENDING)], name="exec_idem_unique", unique=True),
            IndexModel([("workspaceId", ASCENDING), ("approvalId", ASCENDING)], name="exec_approval_unique", unique=True,
                       partialFilterExpression={"approvalId": {"$type": "string"}}),
            IndexModel([("workspaceId", ASCENDING), ("agentRunId", ASCENDING)], name="exec_run"),
        ],
    }
    backend_owned = {
        "agent_specs": [IndexModel([("workspaceId", ASCENDING), ("assistantId", ASCENDING), ("version", ASCENDING)], name="spec_version", unique=True)],
        "tools": [IndexModel([("workspaceId", ASCENDING), ("toolId", ASCENDING)], name="tool_ws_id", unique=True, sparse=True)],
        "deployments": [IndexModel([("workspaceId", ASCENDING), ("assistantId", ASCENDING), ("status", ASCENDING)], name="deploy_active")],
        "action_approvals": [IndexModel([("workspaceId", ASCENDING), ("agentRunId", ASCENDING)], name="approval_run")],
    }
    from app.agentic.runtime.concurrency import lease_indexes
    plan.update(lease_indexes())
    if include_backend_owned:
        plan.update(backend_owned)
    for coll, models in plan.items():
        created += db[coll].create_indexes(models)
    return created
