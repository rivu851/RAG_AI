"""AgentPipeline: orchestration layer for AGENTIC_RAG (factory + runtime). Independent of RAG_ONLY routes;
shares the knowledge stack through RagTool -> RagPipeline.

Safety properties enforced here (not by the LLM): tenant + entitlement checks, spec ownership and integrity,
version pinning (agent spec + knowledge version) for the whole run including approval resumption, bounded
execution, atomic state transitions for resume/cancel, redacted traces."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

from pydantic import BaseModel, Field
from pymongo.database import Database

from app.agentic.factory import agent_builder, clarification, requirement_analyzer, spec_generator, tool_selector, workflow_generator
from app.agentic.factory.agent_validator import validate_spec
from app.agentic.graphs.graph_builder import compile_workflow
from app.agentic.graphs.graph_executor import ExecutionOutcome, GraphExecutor
from app.agentic.guardrails.permission_guard import assert_entitled, assert_spec_ownership
from app.agentic.memory.checkpoint_store import CheckpointStore
from app.agentic.memory.conversation_memory import ConversationMemory
from app.agentic.runtime.approval_manager import ApprovalManager
from app.agentic.runtime.context import RunCancelled, RuntimeContext
from app.agentic.runtime.deployment_manager import IsolatedWorkerPlanner, LocalDevRuntime
from app.agentic.runtime.execution_limits import ExecutionLimits, effective_policy
from app.agentic.tools.rag_tool import RagTool
from app.agentic.tools.secrets import SecretResolver
from app.agentic.tools.tool_executor import ToolExecutor
from app.agentic.tools.tool_registry import ToolRegistry
from app.config.llm_config import LLMProvider
from app.config.settings import Settings
from app.rag.rag_pipeline import RagPipeline
from app.agentic.runtime.concurrency import Lease, RunLeaseManager
from app.repositories.agents import AgentRunRepository, SpecReader
from app.schemas.agent import (
    AgentRequirements, AgentSpecification, AgentStatus, AgentTestCase, ClarificationAnswer, ClarificationRequest, FactoryStatus,
    RunStatus, TestCaseResult, ValidationReport,
)
from app.schemas.tenant import TenantContext
from app.services.backend_client import BackendClient
from app.services.knowledge_version import KnowledgeVersionResolver
from app.utils.exceptions import (
    AppError, BadRequestError, ConfigurationError, ConflictError, LimitExceededError, NotFoundError, ServiceUnavailableError,
)

logger = logging.getLogger(__name__)
TERMINAL = {RunStatus.COMPLETED.value, RunStatus.FAILED.value, RunStatus.CANCELLED.value}


# ------------------------------------------------------------------ result models
class AnalysisResult(BaseModel):
    status: str
    requirements: AgentRequirements
    clarification: ClarificationRequest | None = None
    usage: dict[str, int] = Field(default_factory=dict)


class GenerateResult(BaseModel):
    status: str
    spec: AgentSpecification | None = None
    validation: ValidationReport | None = None
    clarification: ClarificationRequest | None = None
    knowledge: dict[str, Any] | None = None
    tools: list[dict[str, Any]] = Field(default_factory=list)
    missingCapabilities: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    runId: str
    status: RunStatus
    response: str | None = None
    citations: list[dict] = Field(default_factory=list)
    needsInput: bool = False
    escalated: bool = False
    intent: str | None = None
    pendingApproval: dict[str, Any] | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    stepCount: int = 0
    toolCallCount: int = 0
    knowledgeVersion: int = 0
    agentVersion: int = 0
    errorCode: str | None = None
    sandbox: bool = False
    events: list[dict[str, Any]] = Field(default_factory=list)


class TestReport(BaseModel):
    __test__ = False  # not a pytest class
    passed: bool
    status: AgentStatus
    results: list[TestCaseResult]
    specHash: str | None = None
    spec: AgentSpecification | None = None
    notes: list[str] = Field(default_factory=list)


class _EventRecorder:
    def __init__(self, runs: AgentRunRepository, run_id: str, sink) -> None:
        self.runs, self.run_id, self.sink = runs, run_id, sink

    def __call__(self, type_: str, data: dict, persist: bool = True) -> None:
        seq = None
        if persist:
            try:
                seq = self.runs.append_event(self.run_id, {"type": type_, **data})
            except Exception:  # tracing must never break execution
                logger.warning("event_persist_failed")
        if self.sink:
            self.sink({"seq": seq, "type": type_, "runId": self.run_id, **data})


@dataclass
class AgentPipeline:
    settings: Settings
    db: Database
    registry: ToolRegistry
    llm: LLMProvider | None
    rag: RagPipeline
    backend: BackendClient | None
    checkpoints: CheckpointStore
    executor: ToolExecutor
    approvals: ApprovalManager
    versions: KnowledgeVersionResolver
    secrets: SecretResolver

    # ================================================================== helpers
    def _runs(self, tenant: TenantContext) -> AgentRunRepository:
        return AgentRunRepository(self.db, tenant)

    def _require_llm(self) -> LLMProvider:
        if self.llm is None:
            raise ConfigurationError("An LLM provider is required (set GEMINI_API_KEY and LLM_MODEL)")
        return self.llm

    def require_entitlement(self, tenant: TenantContext) -> None:
        if self.settings.agent_entitlement_source == "allow_all":
            return  # development only (rejected by Settings in staging/production)
        if self.backend is None:
            raise ServiceUnavailableError("Entitlement service is not configured")
        try:
            ent = self.backend.get_entitlements(tenant)
        except Exception as exc:
            raise ServiceUnavailableError("Could not verify AGENTIC_RAG entitlement") from exc  # fail closed
        assert_entitled(ent)

    # ================================================================== factory
    def analyze_requirements(self, tenant: TenantContext, description: str, *, prior: AgentRequirements | None = None,
                             answers: list[ClarificationAnswer] | None = None, round_no: int = 1) -> AnalysisResult:
        self.require_entitlement(tenant)
        usage: dict[str, int] = {}
        llm = self._require_llm()
        if prior is not None and answers:
            req = requirement_analyzer.merge_answers(llm, prior, answers, usage=usage)
        elif prior is not None:
            req = prior
        else:
            req = requirement_analyzer.analyze(llm, description, usage=usage)
        cl = clarification.request_clarification(req, round_no=round_no, max_rounds=self.settings.agent_max_clarification_rounds)
        return AnalysisResult(status="CLARIFICATION_REQUIRED" if cl else "READY", requirements=req, clarification=cl, usage=usage)

    def generate_agent(self, tenant: TenantContext, requirements: AgentRequirements, *, version: int = 1, workflow=None,
                       use_llm_workflow: bool = False, clarification_round: int = 1) -> GenerateResult:
        self.require_entitlement(tenant)
        cl = clarification.request_clarification(requirements, round_no=clarification_round, max_rounds=self.settings.agent_max_clarification_rounds)
        if cl:
            return GenerateResult(status="CLARIFICATION_REQUIRED", clarification=cl)
        needs_knowledge = any(i.kind == "knowledge" for i in requirements.intents) or bool(requirements.knowledgeSources)
        kres = tool_selector.resolve_knowledge_base(self.db, tenant, self.versions, required=needs_knowledge)
        if kres.status != FactoryStatus.READY:
            return GenerateResult(status=FactoryStatus.DEPENDENCY_NOT_READY.value, knowledge=kres.to_dict(), warnings=[kres.message])
        sel = tool_selector.select_tools(self.registry, tenant, requirements, self.secrets, self.settings, needs_knowledge=needs_knowledge)
        if sel.missing_capabilities:
            return GenerateResult(
                status=FactoryStatus.DEPENDENCY_NOT_READY.value, knowledge=kres.to_dict(), missingCapabilities=sel.missing_capabilities,
                warnings=[f"No authorized tool exists for capability '{c}'. Register it in the workspace tool registry." for c in sel.missing_capabilities],
            )
        requirements = workflow_generator.align_slots(requirements, sel)
        notes: list[str] = []
        wf = workflow
        if wf is None and use_llm_workflow and self.llm is not None:
            proposed = workflow_generator.generate_with_llm(self.llm, requirements, sel)
            if proposed is not None:
                trial = spec_generator.generate_spec(tenant, requirements, proposed, sel, self.settings, version=version, needs_knowledge=needs_knowledge)
                if validate_spec(trial, self.registry, tenant, self.settings).valid:
                    wf = proposed
                    notes.append("workflow proposed by the model and accepted by the validator")
                else:
                    notes.append("model-proposed workflow rejected by the validator; used the deterministic composer")
        if wf is None:
            wf, compose_notes = workflow_generator.compose_workflow(requirements, sel, needs_knowledge=needs_knowledge)
            notes += compose_notes
        spec = spec_generator.generate_spec(tenant, requirements, wf, sel, self.settings, version=version, needs_knowledge=needs_knowledge,
                                            model=getattr(self.llm, "model", None))
        report = validate_spec(spec, self.registry, tenant, self.settings)
        if report.valid:
            spec.status = AgentStatus.VALIDATED
        return GenerateResult(
            status=FactoryStatus.READY.value if report.valid else FactoryStatus.VALIDATION_FAILED.value, spec=spec, validation=report, knowledge=kres.to_dict(),
            tools=[{"toolId": t.toolId, "name": t.name, "adapterType": t.adapterType, "riskLevel": t.riskLevel.value, "requiresApproval": t.requiresApproval} for t in sel.tools],
            warnings=sel.warnings, notes=notes,
        )

    def validate_agent(self, tenant: TenantContext, spec: AgentSpecification) -> tuple[AgentSpecification, ValidationReport]:
        self.require_entitlement(tenant)
        report = validate_spec(spec, self.registry, tenant, self.settings)
        if report.valid and spec.status == AgentStatus.DRAFT:
            spec = spec.model_copy(update={"status": AgentStatus.VALIDATED})
        return spec, report

    def build_agent(self, tenant: TenantContext, spec: AgentSpecification) -> tuple[AgentSpecification, agent_builder.BuildResult]:
        self.require_entitlement(tenant)
        res = agent_builder.build_agent(spec, self.registry, tenant, self.settings)
        if spec.status in (AgentStatus.DRAFT, AgentStatus.VALIDATED):
            spec = spec.model_copy(update={"status": AgentStatus.BUILT})
        return spec, res

    def test_agent(self, tenant: TenantContext, spec: AgentSpecification, cases: list[AgentTestCase]) -> TestReport:
        """Sandbox execution: tools are mocks/dry-runs, approvals are decided by the test case, gaps are not recorded."""
        spec, _ = self.build_agent(tenant, spec)
        results: list[TestCaseResult] = []
        for case in cases:
            cid = f"test-{case.name}".replace(" ", "_")[:100]
            res = self.run_agent(tenant, conversation_id=cid, messages=[m.model_dump() for m in case.messages], spec=spec, sandbox=True)
            if res.status == RunStatus.APPROVAL_REQUIRED and case.approveWith and res.pendingApproval:
                res = self.resume_agent(tenant, res.runId, {"approvalId": res.pendingApproval["approvalId"], "decision": case.approveWith})
            run = self._runs(tenant).get(res.runId)
            tools_called = [e["toolId"] for e in run.get("events", []) if e.get("type") == "tool_completed"]
            failures: list[str] = []
            if case.expectStatus and res.status != case.expectStatus:
                failures.append(f"status {res.status.value} != expected {case.expectStatus.value}")
            if case.expectIntent and res.intent != case.expectIntent:
                failures.append(f"intent {res.intent} != expected {case.expectIntent}")
            for frag in case.expectResponseContains:
                if frag.lower() not in (res.response or "").lower():
                    failures.append(f"response missing '{frag}'")
            for tid in case.expectToolIds:
                if tid not in tools_called:
                    failures.append(f"tool '{tid}' was not called")
            results.append(TestCaseResult(name=case.name, passed=not failures, status=res.status.value, response=res.response, failures=failures,
                                          toolsCalled=tools_called, intent=res.intent, steps=res.stepCount))
        ok = bool(results) and all(r.passed for r in results)
        out_spec = spec
        if ok:
            out_spec = spec.model_copy(update={"status": AgentStatus.TESTED})
            out_spec.specHash = out_spec.canonical_hash()
        return TestReport(passed=ok, status=out_spec.status, results=results, specHash=out_spec.specHash, spec=out_spec,
                          notes=["Sandbox run: external side effects were mocked/dry-run; real integrations are untested by this report."])

    def prepare_deployment(self, tenant: TenantContext, spec: AgentSpecification) -> dict[str, Any]:
        if spec.status not in (AgentStatus.TESTED, AgentStatus.PUBLISHED):
            raise BadRequestError("Only TESTED specifications can be prepared for deployment")
        if spec.specHash and spec.specHash != spec.canonical_hash():
            raise ConflictError("Specification changed after testing; re-run validation and tests")
        if spec.deployment.runtimeClass == "local":
            plan = LocalDevRuntime(self.db, self.settings).prepare(spec)
        else:
            plan = IsolatedWorkerPlanner(self.settings).prepare(spec)
        return {"specHash": spec.canonical_hash(), "plan": plan,
                "note": "Publication and deployment authorization are owned by the backend; this is configuration only."}

    # ================================================================== runtime
    def _resolve_spec(self, tenant: TenantContext, spec: AgentSpecification | None, sandbox: bool, version: int | None) -> tuple[AgentSpecification, dict]:
        if sandbox:
            if spec is None:
                raise BadRequestError("Sandbox runs need an inline specification")
            assert_spec_ownership(spec, tenant)
            return spec, {"agentSpecId": "sandbox", "deploymentId": None}
        ref, resolved = SpecReader(self.db, tenant).resolve_published(version)
        assert_spec_ownership(resolved, tenant)
        return resolved, ref

    def _make_ctx(self, tenant, spec, run_id, conversation_id, knowledge_version, *, sandbox, requested_by, consumed, sink) -> RuntimeContext:
        runs = self._runs(tenant)
        rec = _EventRecorder(runs, run_id, sink)

        def cancelled() -> bool:
            try:
                return bool(runs.get(run_id).get("cancelRequested"))
            except NotFoundError:
                return True

        return RuntimeContext(
            tenant=tenant, spec=spec, run_id=run_id, conversation_id=conversation_id, knowledge_version=knowledge_version, settings=self.settings,
            llm=self.llm, rag=RagTool(self.rag), executor=self.executor, approvals=self.approvals,
            limits=ExecutionLimits.from_policy(spec.policies, self.settings, consumed), memory=ConversationMemory(spec.memoryConfig, self.llm),
            backend=self.backend, sandbox=sandbox, requested_by=requested_by, recorder=lambda t, d, persist=True: rec(t, d, persist), cancelled=cancelled,
        )

    def run_agent(self, tenant: TenantContext, *, conversation_id: str, messages: list[dict], spec: AgentSpecification | None = None,
                  sandbox: bool = False, version: int | None = None, requested_by: str | None = None, sink=None) -> RunResult:
        self.require_entitlement(tenant)
        spec, ref = self._resolve_spec(tenant, spec, sandbox, version)
        if not messages or messages[-1].get("role") != "user":
            raise BadRequestError("The last message must be from the user")
        lease = self._acquire_lease(tenant, spec)  # atomic reservation; released in _drive (or below on early failure)
        try:
            return self._start(tenant, spec, ref, lease, conversation_id, messages, sandbox, requested_by, sink)
        except BaseException:
            lease.release()
            raise

    def _lease_mgr(self) -> RunLeaseManager:
        ttl = max(self.settings.agent_lease_seconds, self.settings.agent_timeout_ceiling_seconds + 60)
        return RunLeaseManager(self.db, ttl)

    def _acquire_lease(self, tenant: TenantContext, spec: AgentSpecification, run_id: str | None = None) -> Lease:
        limit = min(spec.policies.maxConcurrentRuns, self.settings.agent_max_concurrent_runs_per_workspace)
        return self._lease_mgr().acquire(tenant.workspace_id, limit, run_id)

    def _start(self, tenant, spec, ref, lease, conversation_id, messages, sandbox, requested_by, sink) -> RunResult:
        kv = self.versions.resolve(tenant) if spec.knowledge else 0  # pinned for the life of the run (incl. approval resumption)
        runs = self._runs(tenant)
        run_oid = runs.create({
            "conversationId": conversation_id, "agentSpecId": ref["agentSpecId"], "deploymentId": ref.get("deploymentId"), "agentVersion": spec.version,
            "specHash": spec.canonical_hash(), "specSnapshot": spec.model_dump(mode="json"), "knowledgeVersion": kv, "status": RunStatus.RUNNING.value,
            "sandbox": sandbox, "requestedBy": requested_by, "stepCount": 0, "toolCallCount": 0, "usage": {}, "activeSeconds": 0.0,
            "cancelRequested": False, "startedAt": datetime.now(timezone.utc),
        })
        run_id = str(run_oid)
        lease.bind(run_id)
        window = ConversationMemory(spec.memoryConfig, self.llm).window(messages)
        init = {
            "workspaceId": tenant.workspace_id, "assistantId": tenant.assistant_id, "knowledgeBaseId": tenant.knowledge_base_id, "conversationId": conversation_id,
            "agentRunId": run_id, "agentSpecId": ref["agentSpecId"], "agentVersion": spec.version, "knowledgeVersion": kv, "messages": window.messages,
            "currentIntent": None, "currentNode": None, "retrievedContext": [], "toolResults": {}, "slots": {}, "slotsMissing": [],
            "vars": {"memory_summary": window.summary or ""}, "executionStatus": "RUNNING", "stepCount": 0, "toolCallCount": 0, "usage": {},
            "errors": [], "nodeVisits": {}, "citations": [], "needsInput": False, "escalated": False,
        }
        ctx = self._make_ctx(tenant, spec, run_id, conversation_id, kv, sandbox=sandbox, requested_by=requested_by, consumed=0.0, sink=sink)
        ctx.lease = lease
        ctx.emit("run_started", agentVersion=spec.version, knowledgeVersion=kv, sandbox=sandbox)
        return self._drive(tenant, ctx, spec, run_id, "start", init)

    def _drive(self, tenant: TenantContext, ctx: RuntimeContext, spec: AgentSpecification, run_id: str, mode: str, payload: Any = None) -> RunResult:
        try:
            return self._drive_inner(tenant, ctx, spec, run_id, mode, payload)
        finally:
            if ctx.lease is not None:
                ctx.lease.release()  # holder-matched: a lost/expired lease can never free another run's slot

    def _drive_inner(self, tenant: TenantContext, ctx: RuntimeContext, spec: AgentSpecification, run_id: str, mode: str, payload: Any = None) -> RunResult:
        runs = self._runs(tenant)
        started = time.monotonic()
        graph = compile_workflow(ctx, self.checkpoints.saver)
        policy = effective_policy(spec.policies, self.settings)
        ex = GraphExecutor(graph, self.checkpoints.config(tenant, ctx.conversation_id, run_id), recursion_limit=policy.maxSteps * 3 + 20)
        outcome: ExecutionOutcome | None = None
        error_code: str | None = None
        try:
            outcome = ex.start(payload) if mode == "start" else ex.resume(payload) if mode == "resume" else ex.recover()
        except RunCancelled:
            runs.set(run_id, status=RunStatus.CANCELLED.value, finishedAt=datetime.now(timezone.utc))
            ctx.emit("run_cancelled")
            self._add_active(runs, run_id, started)
            return self.get_run_status(tenant, run_id)
        except LimitExceededError as exc:
            error_code = "limit_exceeded"
            ctx.emit("run_failed", code=error_code, limit=(exc.details or {}).get("limit"), message=exc.message)
        except AppError as exc:
            error_code = exc.code
            ctx.emit("run_failed", code=exc.code, message=exc.message)
        except Exception:
            logger.exception("agent_run_crashed", extra={"run_id": run_id})
            error_code = "internal_error"
            ctx.emit("run_failed", code=error_code, message="Unexpected runtime error")
        self._add_active(runs, run_id, started)
        snap = self._snapshot(ex)
        if error_code:
            runs.set(run_id, status=RunStatus.FAILED.value, error={"code": error_code}, finishedAt=datetime.now(timezone.utc), **self._counters(snap))
            self._notify(tenant, run_id, RunStatus.FAILED, ctx.sandbox)
            return self.get_run_status(tenant, run_id)
        assert outcome is not None
        st = outcome.state
        counters = self._counters(st)
        if outcome.status == RunStatus.APPROVAL_REQUIRED:
            runs.set(run_id, status=RunStatus.APPROVAL_REQUIRED.value, intent=st.get("currentIntent"), **counters)
            self._notify(tenant, run_id, RunStatus.APPROVAL_REQUIRED, ctx.sandbox)
            return self.get_run_status(tenant, run_id)
        last = (st.get("errors") or [{}])[-1] if outcome.status == RunStatus.FAILED else None
        fields: dict[str, Any] = {
            "status": outcome.status.value, "response": st.get("response"), "citations": st.get("citations") or [], "needsInput": bool(st.get("needsInput")),
            "escalated": bool(st.get("escalated")), "intent": st.get("currentIntent"), "finishedAt": datetime.now(timezone.utc), **counters,
        }
        if last:
            fields["error"] = {"code": last.get("code"), "node": last.get("node")}
        runs.set(run_id, **fields)
        if outcome.status == RunStatus.COMPLETED and st.get("response"):
            text = st["response"]
            for i in range(0, min(len(text), 2400), 120):  # deltas are chunks of the already-validated final response
                ctx.recorder("response_delta", {"text": text[i : i + 120]}, False)  # type: ignore[call-arg]
            ctx.emit("run_completed", needsInput=bool(st.get("needsInput")), escalated=bool(st.get("escalated")))
        elif outcome.status == RunStatus.FAILED:
            ctx.emit("run_failed", code=(last or {}).get("code", "workflow_failed"), node=(last or {}).get("node"))
        self._notify(tenant, run_id, outcome.status, ctx.sandbox)
        return self.get_run_status(tenant, run_id)

    @staticmethod
    def _add_active(runs: AgentRunRepository, run_id: str, started: float) -> None:
        prev = float(runs.get(run_id).get("activeSeconds", 0.0))
        runs.set(run_id, activeSeconds=prev + (time.monotonic() - started))

    @staticmethod
    def _snapshot(ex: GraphExecutor) -> dict:
        try:
            return ex.snapshot()
        except Exception:
            return {}

    @staticmethod
    def _counters(st: dict) -> dict[str, Any]:
        return {"stepCount": st.get("stepCount", 0), "toolCallCount": st.get("toolCallCount", 0), "usage": st.get("usage") or {}}

    def _notify(self, tenant: TenantContext, run_id: str, status: RunStatus, sandbox: bool) -> None:
        if sandbox or self.backend is None:
            return
        try:
            self.backend.post_agent_run_status(tenant, run_id, {"status": status.value})
        except Exception:
            logger.warning("run_status_notify_failed")  # best effort; the backend can poll GET /runs/{id}

    # ------------------------------------------------------------------ status
    def get_run_status(self, tenant: TenantContext, run_id: str, after_seq: int = 0) -> RunResult:
        doc = self._runs(tenant).get(run_id)
        pending = doc.get("pendingApproval")
        pa = None
        if doc["status"] == RunStatus.APPROVAL_REQUIRED.value and pending:
            pa = {k: pending.get(k) for k in ("approvalId", "nodeId", "toolId", "expiresAt", "summary", "reason")}
        return RunResult(
            runId=run_id, status=RunStatus(doc["status"]), response=doc.get("response"), citations=doc.get("citations") or [], needsInput=bool(doc.get("needsInput")),
            escalated=bool(doc.get("escalated")), intent=doc.get("intent"), pendingApproval=pa, usage=doc.get("usage") or {}, stepCount=doc.get("stepCount", 0),
            toolCallCount=doc.get("toolCallCount", 0), knowledgeVersion=doc.get("knowledgeVersion", 0), agentVersion=doc.get("agentVersion", 0),
            errorCode=(doc.get("error") or {}).get("code"), sandbox=bool(doc.get("sandbox")),
            events=[e for e in doc.get("events", []) if e.get("seq", 0) > after_seq],
        )

    # ------------------------------------------------------------------ resume / recover
    def resume_agent(self, tenant: TenantContext, run_id: str, decision: dict[str, Any] | None = None, *, recover: bool = False, sink=None) -> RunResult:
        self.require_entitlement(tenant)
        runs = self._runs(tenant)
        doc = runs.get(run_id)
        spec = AgentSpecification.model_validate(doc["specSnapshot"])  # pinned: never re-read from the backend
        if spec.canonical_hash() != doc["specHash"]:
            raise ConflictError("Pinned specification failed its integrity check")
        assert_spec_ownership(spec, tenant)
        sandbox = bool(doc.get("sandbox"))
        lease = self._acquire_lease(tenant, spec, run_id)  # 429 here leaves a paused run paused
        try:
            return self._resume_locked(tenant, runs, doc, spec, run_id, decision, recover, sandbox, lease, sink)
        except BaseException:
            lease.release()
            raise

    def _resume_locked(self, tenant, runs, doc, spec, run_id, decision, recover, sandbox, lease, sink) -> RunResult:
        if recover:
            cutoff = datetime.now(timezone.utc) - timedelta(seconds=self.settings.agent_stale_run_seconds)
            claimed = runs.find_one_and_update({"_id": doc["_id"], "status": "RUNNING", "updatedAt": {"$lt": cutoff}}, {"$set": {"updatedAt": datetime.now(timezone.utc)}})
            if not claimed:
                raise ConflictError("Run is not stale or is not running; nothing to recover")
            mode, payload = "recover", None
        else:
            if doc["status"] != RunStatus.APPROVAL_REQUIRED.value:
                raise ConflictError(f"Run is {doc['status']}; only runs awaiting approval can be resumed")
            pending = doc.get("pendingApproval") or {}
            decision = decision or {}
            if not pending or decision.get("approvalId") != pending.get("approvalId"):
                raise BadRequestError("approvalId does not match the pending approval for this run")
            if not sandbox:
                try:
                    rec = self.backend.get_approval(tenant, pending["approvalId"])  # type: ignore[union-attr]
                except Exception as exc:
                    raise ServiceUnavailableError("Could not verify the approval with the backend") from exc
                if str(rec.get("status", "")).upper() == "PENDING":
                    raise ConflictError("The approval has not been decided yet")
            runs.transition(run_id, [RunStatus.APPROVAL_REQUIRED.value], RunStatus.RUNNING.value)  # atomic: a duplicate resume gets a conflict
            mode, payload = "resume", {"approvalId": decision["approvalId"], "decision": decision.get("decision"), "reviewedBy": decision.get("reviewedBy")}
        ctx = self._make_ctx(tenant, spec, run_id, doc["conversationId"], doc["knowledgeVersion"], sandbox=sandbox, requested_by=doc.get("requestedBy"),
                             consumed=float(doc.get("activeSeconds", 0.0)), sink=sink)
        ctx.lease = lease
        ctx.emit("run_resumed", mode=mode)
        return self._drive(tenant, ctx, spec, run_id, mode, payload)

    # ------------------------------------------------------------------ cancel
    def cancel_agent(self, tenant: TenantContext, run_id: str) -> RunResult:
        runs = self._runs(tenant)
        doc = runs.get(run_id)
        status = doc["status"]
        if status == RunStatus.CANCELLED.value:
            return self.get_run_status(tenant, run_id)
        if status in TERMINAL:
            raise ConflictError(f"Run already {status}")
        if status == RunStatus.APPROVAL_REQUIRED.value:
            runs.transition(run_id, [RunStatus.APPROVAL_REQUIRED.value], RunStatus.CANCELLED.value, finishedAt=datetime.now(timezone.utc))
            pending = doc.get("pendingApproval") or {}
            ctx = self._make_ctx(tenant, AgentSpecification.model_validate(doc["specSnapshot"]), run_id, doc["conversationId"], doc["knowledgeVersion"],
                                 sandbox=bool(doc.get("sandbox")), requested_by=doc.get("requestedBy"), consumed=0.0, sink=None)
            if pending.get("approvalId"):
                self.approvals.revoke(ctx, pending["approvalId"])  # a pending approval can no longer lead to execution
            runs.set(run_id, pendingApproval=None)
            try:
                self.checkpoints.delete(tenant, doc["conversationId"], run_id)
            except Exception:
                logger.warning("checkpoint_delete_failed")
            ctx.emit("run_cancelled")
        else:
            runs.set(run_id, cancelRequested=True)  # honoured by the worker before its next node
        return self.get_run_status(tenant, run_id)

    # ------------------------------------------------------------------ streaming
    def _stream(self, work) -> Iterator[dict[str, Any]]:
        q: queue.Queue = queue.Queue()
        done = object()

        def target() -> None:
            try:
                work(q.put)
            except AppError as exc:
                q.put({"type": "run_failed", "code": exc.code, "message": exc.message})
            except Exception:
                logger.exception("stream_run_crashed")
                q.put({"type": "run_failed", "code": "internal_error", "message": "Unexpected runtime error"})
            finally:
                q.put(done)

        threading.Thread(target=target, daemon=True, name="agent-stream").start()
        while True:
            item = q.get()
            if item is done:
                return
            yield item

    def stream_agent(self, tenant: TenantContext, *, conversation_id: str, messages: list[dict], spec: AgentSpecification | None = None,
                     sandbox: bool = False, version: int | None = None, requested_by: str | None = None) -> Iterator[dict[str, Any]]:
        return self._stream(lambda sink: self.run_agent(tenant, conversation_id=conversation_id, messages=messages, spec=spec, sandbox=sandbox,
                                                        version=version, requested_by=requested_by, sink=sink))

    def stream_resume(self, tenant: TenantContext, run_id: str, decision: dict[str, Any]) -> Iterator[dict[str, Any]]:
        return self._stream(lambda sink: self.resume_agent(tenant, run_id, decision, sink=sink))
