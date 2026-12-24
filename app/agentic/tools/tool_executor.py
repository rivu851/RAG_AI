"""Runtime tool execution with authorization enforced independently of the LLM.

Order of checks for every call:
  allowlist (spec/subgraph) -> registry lookup (workspace scoped) -> enabled -> granted scopes ->
  argument schema -> approval proof (for approval-required tools) -> credential availability ->
  durable idempotency record -> adapter (timeout, bounded retries) -> output schema -> redacted record."""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

from pymongo.database import Database

from app.agentic.guardrails.permission_guard import assert_scopes
from app.agentic.guardrails.tool_guard import assert_tool_allowed, idempotency_key
from app.agentic.tools.base import AdapterContext, AdapterTimeout, ToolAdapter, ToolOutcome
from app.agentic.tools.process_runner import ProcessTimeout, run_in_process
from app.agentic.tools.secrets import SecretResolver
from app.agentic.tools.tool_registry import InvalidToolPayload, ToolRegistry
from app.repositories.agents import ToolExecutionRepository
from app.schemas.agent import AgentSpecification, ToolDefinition
from app.schemas.tenant import TenantContext
from app.utils.exceptions import AppError, ConfigurationError, ConflictError, ToolError, ServiceUnavailableError
from app.utils.redaction import redact, scrub_strings, secret_values

logger = logging.getLogger(__name__)
_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=16, thread_name_prefix="tool")


class OutcomeUncertain(AppError):
    """A side-effecting call may have completed; it is NOT retried automatically."""

    status_code, code = 409, "outcome_uncertain"


class ApprovalMissing(AppError):
    status_code, code = 403, "approval_required"


@dataclass
class ToolRequest:
    tenant: TenantContext
    spec: AgentSpecification
    run_id: str
    node_id: str
    tool_id: str
    args: dict[str, Any]
    action_hash: str
    approval_id: str | None = None  # only set after ApprovalManager verified it
    sandbox: bool = False
    permitted: list[str] | None = None  # subgraph restriction


@dataclass
class ToolResponse:
    output: dict[str, Any]
    replayed: bool = False
    dry_run: bool = False
    attempts: int = 1


class ToolExecutor:
    def __init__(
        self,
        db: Database,
        registry: ToolRegistry,
        adapters: dict[str, ToolAdapter],
        secrets: SecretResolver,
        *,
        allow_real_side_effects: bool = False,
        mock_adapters: dict[str, ToolAdapter] | None = None,
        max_abandoned_threads: int = 8,
        max_processes: int = 4,
    ) -> None:
        self.max_abandoned, self.max_processes = max_abandoned_threads, max_processes
        self.db, self.registry, self.adapters, self.secrets = db, registry, adapters, secrets
        self.allow_real = allow_real_side_effects
        self.mock_adapters = mock_adapters or {}

    # -- authorization (also called by the approval flow before and after approval) --------
    def authorize(self, req: ToolRequest) -> ToolDefinition:
        assert_tool_allowed(req.spec, req.tool_id, req.permitted)
        tool = self.registry.get(req.tenant.workspace_id, req.tool_id)
        if not tool.enabled:
            raise ServiceUnavailableError(f"Tool '{tool.toolId}' is disabled")
        assert_scopes(tool, req.spec.policies.grantedScopes)
        self.registry.validate_args(tool, req.args)
        return tool

    def needs_approval(self, tool: ToolDefinition, spec: AgentSpecification, node_id: str) -> bool:
        gated = any(g.forNode == node_id for g in spec.workflow.approvalGates)
        return tool.requiresApproval or gated

    def _adapter_for(self, tool: ToolDefinition, sandbox: bool) -> tuple[ToolAdapter | None, bool]:
        """Returns (adapter, is_dry_run). Sandbox/draft never reaches a real system."""
        mock = self.mock_adapters.get(tool.adapterType)
        want_mock = bool(tool.config.get("mock") or tool.config.get("mockHandler"))
        real = self.adapters.get(tool.adapterType)
        if sandbox:
            return (mock or real, True) if (mock or tool.sandboxResponse is not None) else (real, True)
        if want_mock:
            if mock is None:
                raise ConfigurationError(f"Tool '{tool.toolId}' requests a mock adapter but none is registered")
            return mock, False
        if real is None:
            raise ConfigurationError(f"No adapter registered for '{tool.adapterType}'")
        if tool.sideEffects and not self.allow_real and not real.is_mock:
            raise ConfigurationError("Real external side effects are disabled (AGENT_ALLOW_REAL_SIDE_EFFECTS=false)")
        return real, False

    def execute(self, req: ToolRequest) -> ToolResponse:
        tool = self.authorize(req)
        if self.needs_approval(tool, req.spec, req.node_id) and not req.sandbox and not req.approval_id:
            raise ApprovalMissing("This action requires a verified approval")
        adapter, dry = self._adapter_for(tool, req.sandbox)
        secret = None
        if tool.credentialRef and not (dry and (adapter is None or adapter.is_mock)) and not tool.config.get("mock") and not tool.config.get("mockHandler"):
            secret = self.secrets.resolve(req.tenant.workspace_id, tool.credentialRef)
            if secret is None:
                raise ConfigurationError(f"Integration credentials for '{tool.toolId}' are not available")

        repo = ToolExecutionRepository(self.db, req.tenant)
        key = idempotency_key(req.run_id, req.node_id, req.action_hash)
        record: dict[str, Any] | None = None
        side_effecting = tool.sideEffects and not dry
        if side_effecting or tool.requiresApproval:
            record_doc = {
                "idempotencyKey": key, "agentRunId": req.run_id, "nodeId": req.node_id, "toolId": tool.toolId,
                "actionHash": req.action_hash, "sandbox": req.sandbox, "args": redact(req.args),
            }
            if req.approval_id:
                record_doc["approvalId"] = req.approval_id
            record, created = repo.begin(record_doc)
            if not created:
                if record["status"] == "COMPLETED":
                    return ToolResponse(record.get("result") or {}, replayed=True, attempts=record.get("attempts", 1))
                if record["status"] in ("STARTED", "UNCERTAIN"):
                    if not tool.supportsIdempotencyKey:
                        repo.complete(key, "UNCERTAIN")
                        raise OutcomeUncertain("A previous attempt may have completed; manual reconciliation required (not retried)")
                    repo.bump_attempt(key)  # provider dedupes on the idempotency key: safe to resend
                if record["status"] == "FAILED":
                    repo.bump_attempt(key)

        ctx = AdapterContext(req.tenant.workspace_id, req.run_id, secret, idempotency_key=key if side_effecting else None, sandbox=dry)
        retry = tool.retryPolicy
        attempts = 0
        last_exc: Exception | None = None
        outcome: ToolOutcome | None = None
        uncertain = False  # the remote system may have acted and we cannot confirm it
        can_resend = (not side_effecting) or tool.supportsIdempotencyKey  # a provider that dedupes on our key makes resending safe
        max_attempts = retry.maxAttempts if can_resend else 1
        while attempts < max_attempts:
            attempts += 1
            try:
                outcome = self._call(adapter, tool, req.args, ctx, dry)
                break
            except _NotExecuted as exc:  # provably never started (queued/saturated): always safe to retry
                last_exc = ToolError(str(exc), retryable=True)
                if attempts >= max_attempts:
                    break
            except (concurrent.futures.TimeoutError, AdapterTimeout, ProcessTimeout) as exc:
                last_exc = exc
                sent = getattr(exc, "request_sent", True)  # a thread/process timeout cannot tell whether the request got out
                if side_effecting and sent:
                    uncertain = True
                    if record:
                        repo.complete(key, "UNCERTAIN", error="timeout")
                if (side_effecting and sent and not can_resend) or attempts >= max_attempts:
                    break
            except ToolError as exc:
                last_exc = exc
                if side_effecting and exc.retryable and not tool.supportsIdempotencyKey:
                    uncertain = True  # "retryable" means the outcome is ambiguous (5xx, reset); a blind retry could duplicate the effect
                    break
                if not exc.retryable or attempts >= max_attempts:
                    break
            except AppError as exc:
                last_exc = exc
                break
            except Exception as exc:  # adapter bug / provider error: no leak of internals
                logger.error("tool_adapter_failed", extra={"tool": tool.toolId, "error_type": type(exc).__name__})  # no traceback/message: vendor errors can echo credentials or customer data
                last_exc = exc
                uncertain = side_effecting and not (adapter is not None and adapter.is_mock)  # unknown whether it ran
                break
            if attempts < max_attempts:
                time.sleep(min(retry.backoffSeconds * attempts, 5))
                if record:
                    repo.bump_attempt(key)
        if outcome is None:
            if uncertain:
                if record:
                    repo.complete(key, "UNCERTAIN", error=type(last_exc).__name__)
                raise OutcomeUncertain("The action may have been performed but its result could not be confirmed; it was not retried automatically. "
                                       "Reconcile with the external system before re-running.") from last_exc
            if record:
                repo.complete(key, "FAILED", error=type(last_exc).__name__)
            if isinstance(last_exc, (concurrent.futures.TimeoutError, AdapterTimeout, ProcessTimeout)):
                raise ToolError(f"Tool '{tool.toolId}' timed out", retryable=True) from last_exc
            if isinstance(last_exc, AppError):
                raise last_exc
            raise ToolError(f"Tool '{tool.toolId}' failed") from last_exc
        outcome.output = scrub_strings(outcome.output, secret_values(secret))  # integrations must not be able to smuggle credentials into prompts/traces
        try:
            self.registry.validate_output(tool, outcome.output)
        except InvalidToolPayload:
            if record:  # the action ran but its response is unusable: must not auto-retry
                repo.complete(key, "UNCERTAIN" if outcome.side_effect_performed else "FAILED")
            raise
        if record:
            repo.complete(key, "COMPLETED", result=outcome.output)
        return ToolResponse(outcome.output, dry_run=dry, attempts=attempts)

    def _call(self, adapter, tool: ToolDefinition, args, ctx: AdapterContext, dry: bool) -> ToolOutcome:
        if adapter is None:
            if dry and tool.sandboxResponse is not None:
                return ToolOutcome(dict(tool.sandboxResponse), False, {"dryRun": True})
            raise ConfigurationError(f"No adapter for '{tool.adapterType}'")
        fn = adapter.dry_run if (dry and not adapter.is_mock) else adapter.execute
        mode = "thread" if dry else getattr(adapter, "execution_mode", "thread")
        if mode == "process":  # killable child; raises ProcessTimeout after terminating it
            return run_in_process(_process_entry, (adapter, dry, tool, args, ctx), tool.timeoutSeconds, max_children=self.max_processes)
        if mode == "deadline":  # the adapter enforces its own socket-level deadline (httpx); run it inline-in-pool but it returns by itself
            fut = self._submit(fn, tool, args, ctx)
            try:
                return fut.result(timeout=tool.timeoutSeconds + 5)  # grace: the adapter's own deadline fires first
            except concurrent.futures.TimeoutError:
                self._abandon(fut)
                raise
        fut = self._submit(fn, tool, args, ctx)
        try:
            return fut.result(timeout=tool.timeoutSeconds)
        except concurrent.futures.TimeoutError:
            self._abandon(fut)  # NOTE: the thread keeps running; we only stop waiting for it
            raise

    def _submit(self, fn, *a) -> concurrent.futures.Future:
        with _ABANDON_LOCK:
            _ABANDONED[:] = [f for f in _ABANDONED if not f.done()]
            if len(_ABANDONED) >= self.max_abandoned:
                raise _NotExecuted("Tool worker capacity is exhausted by earlier timed-out calls; try again later")
        return _POOL.submit(fn, *a)

    @staticmethod
    def _abandon(fut: concurrent.futures.Future) -> None:
        if fut.cancel():  # still queued: it will never run
            raise _NotExecuted("Tool call was queued and never started")
        with _ABANDON_LOCK:
            _ABANDONED.append(fut)  # counted against the capacity bound until it actually finishes


class _NotExecuted(Exception):
    """The adapter was provably not invoked."""


_ABANDONED: list[concurrent.futures.Future] = []
_ABANDON_LOCK = threading.Lock()


def _process_entry(adapter, dry, tool, args, ctx):  # runs in the child process
    return (adapter.dry_run if (dry and not adapter.is_mock) else adapter.execute)(tool, args, ctx)
