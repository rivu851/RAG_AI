"""Atomic per-workspace concurrency reservations (leases).

A workspace owns `limit` numbered slots in `agent_concurrency_leases` (unique index workspaceId+slot). Acquiring a slot is ONE atomic
upsert whose filter only matches a free or expired slot; a held slot makes the upsert collide with the unique index
(DuplicateKeyError) and is skipped. There is no count-then-insert window, so concurrent starts can never exceed the limit.

* lease        : held by a unique `holder` token and expires at `leaseExpiresAt`.
* heartbeat    : renew() extends the lease while the run makes progress (called at every node boundary).
* crash recovery: a crashed worker stops renewing; the slot becomes reusable once its lease expires, and the run itself is
                  recovered via resume_agent(recover=True) which re-acquires a slot.
* safe release : release() only matches the caller's own holder token, so a worker whose lease expired and was re-granted can
                 never free someone else's slot. A worker whose lease was taken over fails its run on the next heartbeat (LeaseLost).
* paused runs (APPROVAL_REQUIRED) hold no slot; resuming re-acquires one (429 if the workspace is saturated; the run stays paused).

Limit decreases take effect as slots free up (slots numbered >= the new limit are never granted again)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from pymongo import ASCENDING, IndexModel
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from app.utils.exceptions import AppError, LimitExceededError

COLLECTION = "agent_concurrency_leases"


class LeaseLost(AppError):
    status_code, code = 409, "lease_lost"


def lease_indexes() -> dict[str, list[IndexModel]]:
    return {COLLECTION: [IndexModel([("workspaceId", ASCENDING), ("slot", ASCENDING)], name="lease_slot_unique", unique=True),
                         IndexModel([("holder", ASCENDING)], name="lease_holder")]}


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Lease:
    def __init__(self, mgr: "RunLeaseManager", workspace_id: str, slot: int, holder: str) -> None:
        self._mgr, self.workspace_id, self.slot, self.holder = mgr, workspace_id, slot, holder

    def renew(self) -> bool:
        return self._mgr.renew(self)

    def bind(self, run_id: str) -> None:
        self._mgr.bind(self, run_id)

    def release(self) -> None:
        self._mgr.release(self)


class RunLeaseManager:
    def __init__(self, db: Database, lease_seconds: int) -> None:
        self._c = db[COLLECTION]
        self.lease_seconds = lease_seconds

    def _expiry(self) -> datetime:
        return _now() + timedelta(seconds=self.lease_seconds)

    def acquire(self, workspace_id: str, limit: int, run_id: str | None = None) -> Lease:
        holder = uuid.uuid4().hex
        now = _now()
        for slot in range(limit):
            try:
                doc = self._c.find_one_and_update(
                    {"workspaceId": workspace_id, "slot": slot, "$or": [{"holder": None}, {"leaseExpiresAt": {"$lt": now}}]},
                    {"$set": {"holder": holder, "runId": run_id, "leaseExpiresAt": self._expiry(), "acquiredAt": now}},
                    upsert=True, return_document=True,
                )
            except DuplicateKeyError:
                continue  # slot is held and unexpired
            if doc and doc.get("holder") == holder:
                return Lease(self, workspace_id, slot, holder)
        raise LimitExceededError("Too many concurrent agent runs for this workspace", details={"limit": "maxConcurrentRuns"})

    def renew(self, lease: Lease) -> bool:
        res = self._c.update_one({"workspaceId": lease.workspace_id, "slot": lease.slot, "holder": lease.holder}, {"$set": {"leaseExpiresAt": self._expiry()}})
        return res.matched_count == 1

    def bind(self, lease: Lease, run_id: str) -> None:
        self._c.update_one({"workspaceId": lease.workspace_id, "slot": lease.slot, "holder": lease.holder}, {"$set": {"runId": run_id}})

    def release(self, lease: Lease) -> None:
        self._c.update_one({"workspaceId": lease.workspace_id, "slot": lease.slot, "holder": lease.holder},
                           {"$set": {"holder": None, "runId": None, "leaseExpiresAt": _now()}})

    def active(self, workspace_id: str) -> int:
        return self._c.count_documents({"workspaceId": workspace_id, "holder": {"$ne": None}, "leaseExpiresAt": {"$gte": _now()}})
