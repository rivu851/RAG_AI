"""Persistent LangGraph checkpoints.

Production: MongoDB (`agent_checkpoints` / `agent_checkpoint_writes`, TTL = retention). `PortableMongoSaver`
only replaces the bulk write with per-document upserts so it also runs on mongomock in tests; against a real
MongoDB it behaves like langgraph-checkpoint-mongodb's `MongoDBSaver` (UNVERIFIED against a live server here).
Development/test only: InMemorySaver (`AGENT_CHECKPOINTER=memory`; rejected by Settings in staging/production).

Thread ids embed workspace, assistant, conversation and run, and every access path first loads the run record
through a tenant-scoped repository, so one tenant can never address another tenant's checkpoint thread."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo.database import Database

from app.config.settings import Settings
from app.schemas.tenant import TenantContext
from app.utils.exceptions import ConfigurationError

CHECKPOINT_COLLECTION = "agent_checkpoints"
WRITES_COLLECTION = "agent_checkpoint_writes"
_SAFE = re.compile(r"[^A-Za-z0-9_\-:]")


def thread_id(tenant: TenantContext, conversation_id: str, run_id: str) -> str:
    c = _SAFE.sub("_", conversation_id)[:128]
    return f"{tenant.workspace_id}:{tenant.assistant_id}:{c}:{run_id}"


class PortableMongoSaver(MongoDBSaver):
    def put_writes(self, config, writes, task_id, task_path="") -> None:  # noqa: D401
        from langgraph.checkpoint.mongodb.saver import WRITES_IDX_MAP
        from langgraph.checkpoint.mongodb.utils import _validate_identifier

        cfg = config["configurable"]
        tid = _validate_identifier(cfg["thread_id"], "thread_id")
        ns = _validate_identifier(cfg["checkpoint_ns"], "checkpoint_ns")
        cid = _validate_identifier(cfg["checkpoint_id"], "checkpoint_id")
        _validate_identifier(task_id, "task_id")
        _validate_identifier(task_path, "task_path")
        method = "$set" if all(w[0] in WRITES_IDX_MAP for w in writes) else "$setOnInsert"
        now = datetime.now(tz=timezone.utc)
        for idx, (channel, value) in enumerate(writes):
            q = {"thread_id": tid, "checkpoint_ns": ns, "checkpoint_id": cid, "task_id": task_id, "task_path": task_path, "idx": WRITES_IDX_MAP.get(channel, idx)}
            type_, blob = self.serde.dumps_typed(value)
            doc: dict[str, Any] = {"channel": channel, "type": type_, "value": blob}
            if self.ttl:
                doc["created_at"] = now
            self.writes_collection.update_one(q, {method: doc}, upsert=True)


class CheckpointStore:
    def __init__(self, saver: BaseCheckpointSaver, kind: str) -> None:
        self.saver, self.kind = saver, kind

    @property
    def persistent(self) -> bool:
        return self.kind == "mongo"

    @classmethod
    def from_settings(cls, settings: Settings, db: Database | None) -> "CheckpointStore":
        if settings.agent_checkpointer == "memory":
            return cls(InMemorySaver(), "memory")  # explicit development/test configuration
        if db is None:
            raise ConfigurationError("MONGODB_URI is required for persistent agent checkpoints")
        saver = PortableMongoSaver(
            db.client, db_name=db.name, checkpoint_collection_name=CHECKPOINT_COLLECTION,
            writes_collection_name=WRITES_COLLECTION, ttl=settings.agent_checkpoint_retention_days * 86400,
        )
        return cls(saver, "mongo")

    @classmethod
    def in_memory(cls) -> "CheckpointStore":
        return cls(InMemorySaver(), "memory")

    def config(self, tenant: TenantContext, conversation_id: str, run_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id(tenant, conversation_id, run_id)}}

    def delete(self, tenant: TenantContext, conversation_id: str, run_id: str) -> None:
        self.saver.delete_thread(thread_id(tenant, conversation_id, run_id))
