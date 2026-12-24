"""Human-in-the-loop approvals on top of LangGraph interrupt/resume.

Flow inside a node: gate() -> (create approval through the backend contract, persist reference in the run,
emit approval_required) -> interrupt() pauses and the checkpoint is persisted -> resume with an authenticated
decision -> verify() re-checks the AUTHORITATIVE backend record: approval id, run, tool, action hash (so the
original arguments), status, expiry, reviewer identity (no self approval) and replay."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from langgraph.types import interrupt
from pymongo.database import Database

from app.agentic.runtime.context import RuntimeContext
from app.repositories.agents import AgentRunRepository, ToolExecutionRepository
from app.schemas.agent import ApprovalStatus
from app.utils.exceptions import ServiceUnavailableError
from app.utils.redaction import redact

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_ts(v: Any) -> datetime | None:
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
    if isinstance(v, str):
        try:
            d = datetime.fromisoformat(v.replace("Z", "+00:00"))
            return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


@dataclass
class Verdict:
    status: ApprovalStatus
    approval_id: str | None = None
    reason: str | None = None
    reviewed_by: str | None = None

    @property
    def approved(self) -> bool:
        return self.status == ApprovalStatus.APPROVED


class ApprovalManager:
    def __init__(self, db: Database, backend: Any, *, default_ttl_seconds: int = 3600, now=_utcnow) -> None:
        self.db, self.backend, self.ttl, self._now = db, backend, default_ttl_seconds, now
        self.sandbox_records: dict[str, dict] = {}  # sandbox approvals never leave the process

    # ------------------------------------------------------------------ request
    def _runs(self, ctx: RuntimeContext) -> AgentRunRepository:
        return AgentRunRepository(self.db, ctx.tenant)

    def request(self, ctx: RuntimeContext, *, node_id: str, tool_id: str, action_hash: str, summary: dict, ttl: int | None, reason: str) -> dict:
        runs = self._runs(ctx)
        run = runs.get(ctx.run_id)
        pending = run.get("pendingApproval")
        if pending and pending.get("nodeId") == node_id and pending.get("actionHash") == action_hash and pending.get("status") == "PENDING":
            return pending  # re-executed node after resume: reuse, never create a second approval
        ttl = ttl or self.ttl
        expires = self._now() + timedelta(seconds=ttl)
        payload = {
            "agentRunId": ctx.run_id, "toolId": tool_id, "nodeId": node_id, "actionHash": action_hash, "summary": redact(summary),
            "reason": reason, "requestedBy": ctx.requested_by, "expiresAt": expires.isoformat(),
        }
        if ctx.sandbox:
            approval_id = f"sandbox-{action_hash[:16]}"
            self.sandbox_records[approval_id] = {"approvalId": approval_id, "agentRunId": ctx.run_id, "toolId": tool_id, "actionHash": action_hash, "status": "PENDING", "expiresAt": expires.isoformat()}
        else:
            if self.backend is None:
                raise ServiceUnavailableError("Approval service is not configured")
            try:
                created = self.backend.create_approval(ctx.tenant, payload)
            except Exception as exc:
                raise ServiceUnavailableError("Could not create the approval request") from exc
            approval_id = str(created["approvalId"])
            expires = _parse_ts(created.get("expiresAt")) or expires
        record = {"approvalId": approval_id, "nodeId": node_id, "toolId": tool_id, "actionHash": action_hash, "status": "PENDING", "expiresAt": expires.isoformat(), "summary": redact(summary), "reason": reason}
        runs.set(ctx.run_id, pendingApproval=record)
        return record

    def gate(self, ctx: RuntimeContext, *, node_id: str, tool_id: str, action_hash: str, summary: dict, ttl: int | None = None, reason: str = "Sensitive action requires approval") -> Verdict:
        record = self.request(ctx, node_id=node_id, tool_id=tool_id, action_hash=action_hash, summary=summary, ttl=ttl, reason=reason)
        ctx.emit("approval_required", nodeId=node_id, approvalId=record["approvalId"], toolId=tool_id, expiresAt=record["expiresAt"], summary=summary)
        claim = interrupt({"type": "approval_required", "approvalId": record["approvalId"], "nodeId": node_id, "actionHash": action_hash})
        return self.verify(ctx, record, claim, action_hash=action_hash, tool_id=tool_id)

    # ------------------------------------------------------------------ verify
    def fetch(self, ctx: RuntimeContext, approval_id: str) -> dict:
        if ctx.sandbox:
            return self.sandbox_records.get(approval_id, {})
        try:
            return self.backend.get_approval(ctx.tenant, approval_id)
        except Exception as exc:
            raise ServiceUnavailableError("Could not verify the approval with the backend") from exc

    def verify(self, ctx: RuntimeContext, pending: dict, claim: Any, *, action_hash: str, tool_id: str) -> Verdict:
        aid = pending["approvalId"]
        claim = claim if isinstance(claim, dict) else {}
        if claim.get("approvalId") != aid:
            return Verdict(ApprovalStatus.DENIED, aid, "approval_id_mismatch")
        if ctx.sandbox and claim.get("decision") in ("approved", "denied"):  # sandbox: decision comes from the test case
            self.sandbox_records.setdefault(aid, {})["status"] = "APPROVED" if claim["decision"] == "approved" else "DENIED"
            self.sandbox_records[aid]["reviewedBy"] = "sandbox-reviewer"
        rec = self.fetch(ctx, aid)
        if not rec:
            return Verdict(ApprovalStatus.DENIED, aid, "approval_not_found")
        if str(rec.get("approvalId", aid)) != aid or (rec.get("agentRunId") and str(rec["agentRunId"]) != ctx.run_id):
            return Verdict(ApprovalStatus.DENIED, aid, "approval_run_mismatch")
        if rec.get("toolId") and rec["toolId"] != tool_id:
            return Verdict(ApprovalStatus.DENIED, aid, "approval_tool_mismatch")
        if rec.get("actionHash") != action_hash or pending.get("actionHash") != action_hash:
            return Verdict(ApprovalStatus.DENIED, aid, "action_hash_mismatch")  # arguments changed since approval was requested
        status = str(rec.get("status", "")).upper()
        if status in ("DENIED", "REVOKED", "EXPIRED"):
            return Verdict(ApprovalStatus(status), aid, status.lower(), rec.get("reviewedBy"))
        if status != "APPROVED":
            return Verdict(ApprovalStatus.DENIED, aid, "approval_not_granted")
        expires = _parse_ts(rec.get("expiresAt")) or _parse_ts(pending.get("expiresAt"))
        if expires is None or self._now() > expires:
            return Verdict(ApprovalStatus.EXPIRED, aid, "expired")
        reviewer = rec.get("reviewedBy")
        if not reviewer:
            return Verdict(ApprovalStatus.DENIED, aid, "reviewer_missing")
        if ctx.spec.policies.forbidSelfApproval and ctx.requested_by and str(reviewer) == str(ctx.requested_by):
            return Verdict(ApprovalStatus.DENIED, aid, "self_approval_not_allowed")
        used = ToolExecutionRepository(self.db, ctx.tenant).approval_used(aid)
        if used and (used.get("actionHash") != action_hash or used.get("agentRunId") != ctx.run_id):
            return Verdict(ApprovalStatus.DENIED, aid, "approval_replay")
        return Verdict(ApprovalStatus.APPROVED, aid, None, str(reviewer))

    # ------------------------------------------------------------------ revoke
    def revoke(self, ctx: RuntimeContext, approval_id: str) -> None:
        if ctx.sandbox or self.backend is None:
            self.sandbox_records.pop(approval_id, None)
            return
        try:
            self.backend.revoke_approval(ctx.tenant, approval_id)
        except Exception:  # best effort: the run is cancelled regardless and its checkpoint can no longer resume
            logger.warning("approval_revoke_failed")
