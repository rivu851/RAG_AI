"""Hardening-pass tests: atomic concurrency leases, timeout/uncertain-outcome semantics, durable idempotency, re-authorization
before sensitive actions, tenant isolation and version pinning. MOCKED infrastructure (mongomock, mock backend, fake adapters);
real MongoDB atomicity of the lease upsert and unique indexes is UNVERIFIED (tests/integration/test_agent_real_services.py)."""

import threading
import time
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.agentic.runtime.concurrency import LeaseLost, RunLeaseManager
from app.agentic.tools.api_tool import RestApiAdapter
from app.agentic.tools.base import AdapterContext, ToolAdapter, ToolOutcome
from app.agentic.tools.process_runner import ProcessTimeout, run_in_process
from app.agentic.tools.secrets import StaticSecretResolver
from app.agentic.tools import tool_executor as te
from app.agentic.tools.tool_executor import OutcomeUncertain, ToolExecutor, ToolRequest
from app.repositories.agents import ensure_agent_indexes
from app.schemas.agent import RetryPolicy, ToolDefinition
from app.utils.exceptions import ConflictError, LimitExceededError, NotFoundError, ToolError
from tests.fixtures.agent_support import build_agent_env, gen, publish, say
from tests.fixtures.support import PUBLIC_IP, SHIPPING_Q

MSGS = say("I'd like a demo. I'm Dana Lee, dana@example.com", "May we store your details?", "yes")


@pytest.fixture
def ae():
    return build_agent_env()


# ===================================================================== 1. atomic concurrency leases
def test_lease_slots_are_exclusive_under_a_thread_race(ae):
    mgr = RunLeaseManager(ae.db, 60)
    got, errs, barrier = [], [], threading.Barrier(24)

    def worker():
        barrier.wait()
        try:
            got.append(mgr.acquire("ws_1", 5))
        except LimitExceededError:
            errs.append(1)

    ts = [threading.Thread(target=worker) for _ in range(24)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(got) == 5 and len(errs) == 19 and len({l.slot for l in got}) == 5 and mgr.active("ws_1") == 5


def test_leases_are_per_workspace(ae):
    mgr = RunLeaseManager(ae.db, 60)
    [mgr.acquire("ws_1", 2) for _ in range(2)]
    with pytest.raises(LimitExceededError):
        mgr.acquire("ws_1", 2)
    assert mgr.acquire("ws_2", 2)  # another tenant is unaffected


def test_release_frees_the_slot_and_is_idempotent(ae):
    mgr = RunLeaseManager(ae.db, 60)
    a = mgr.acquire("ws_1", 1)
    with pytest.raises(LimitExceededError):
        mgr.acquire("ws_1", 1)
    a.release(); a.release()
    assert mgr.acquire("ws_1", 1)


def test_expired_lease_is_reclaimed_after_a_worker_crash_and_old_holder_cannot_release_or_renew(ae):
    mgr = RunLeaseManager(ae.db, 60)
    crashed = mgr.acquire("ws_1", 1)  # the worker dies here: it never renews or releases
    ae.db["agent_concurrency_leases"].update_one({"workspaceId": "ws_1", "slot": 0}, {"$set": {"leaseExpiresAt": datetime.now(timezone.utc) - timedelta(seconds=1)}})
    fresh = mgr.acquire("ws_1", 1)
    assert fresh.holder != crashed.holder
    assert crashed.renew() is False  # the zombie learns it lost the slot
    crashed.release()  # must NOT free the new holder's slot
    with pytest.raises(LimitExceededError):
        mgr.acquire("ws_1", 1)
    assert fresh.renew() is True


def test_renew_extends_the_lease(ae):
    mgr = RunLeaseManager(ae.db, 60)
    l = mgr.acquire("ws_1", 1)
    ae.db["agent_concurrency_leases"].update_one({"workspaceId": "ws_1"}, {"$set": {"leaseExpiresAt": datetime.now(timezone.utc) + timedelta(seconds=1)}})
    assert l.renew()
    exp = ae.db["agent_concurrency_leases"].find_one({"workspaceId": "ws_1"})["leaseExpiresAt"]
    assert (exp.replace(tzinfo=timezone.utc) - datetime.now(timezone.utc)).total_seconds() > 30


def test_lease_unique_index_exists(ae):
    ensure_agent_indexes(ae.db)
    idx = ae.db["agent_concurrency_leases"].index_information()
    assert any(v.get("unique") and [k for k, _ in v["key"]] == ["workspaceId", "slot"] for v in idx.values())


def _leases(ae):
    return ae.db["agent_concurrency_leases"].count_documents({"holder": {"$ne": None}})


def test_runs_release_their_lease_on_every_exit_path(ae):
    publish(ae, gen(ae, "support"))
    ae.pipeline.run_agent(ae.tenant, conversation_id="c1", messages=say(SHIPPING_Q))
    assert _leases(ae) == 0  # completed
    ae.llm.fail = ConnectionError("down")
    r = ae.pipeline.run_agent(ae.tenant, conversation_id="c2", messages=say(SHIPPING_Q))
    assert _leases(ae) == 0  # failed/errored
    ae.llm.fail = None
    publish(ae, gen(ae, "lead"))
    p = ae.pipeline.run_agent(ae.tenant, conversation_id="c3", messages=MSGS)
    assert p.status.value == "APPROVAL_REQUIRED" and _leases(ae) == 0  # a paused run holds no slot
    ae.pipeline.cancel_agent(ae.tenant, p.runId)
    assert _leases(ae) == 0


def test_saturated_workspace_gets_429_and_leaves_no_run_behind(ae):
    publish(ae, gen(ae, "support"))
    mgr = ae.pipeline._lease_mgr()
    [mgr.acquire("ws_1", 5) for _ in range(5)]
    before = ae.db["agent_runs"].count_documents({})
    with pytest.raises(LimitExceededError) as e:
        ae.pipeline.run_agent(ae.tenant, conversation_id="x", messages=say(SHIPPING_Q))
    assert e.value.status_code == 429 and ae.db["agent_runs"].count_documents({}) == before


def test_resume_needs_a_slot_and_stays_paused_when_saturated(ae):
    publish(ae, gen(ae, "lead"))
    p = ae.pipeline.run_agent(ae.tenant, conversation_id="r1", messages=MSGS)
    aid = p.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    held = [ae.pipeline._lease_mgr().acquire("ws_1", 5) for _ in range(5)]
    with pytest.raises(LimitExceededError):
        ae.pipeline.resume_agent(ae.tenant, p.runId, {"approvalId": aid, "decision": "approved"})
    assert ae.pipeline.get_run_status(ae.tenant, p.runId).status.value == "APPROVAL_REQUIRED"
    held[0].release()
    assert ae.pipeline.resume_agent(ae.tenant, p.runId, {"approvalId": aid, "decision": "approved"}).status.value == "COMPLETED"


def test_a_run_that_lost_its_lease_stops_with_lease_lost(ae):
    publish(ae, gen(ae, "order"))

    def steal(args, ws):  # simulates: lease expired mid-run and another worker was granted the slot
        ae.db["agent_concurrency_leases"].update_many({}, {"$set": {"holder": "someone-else"}})
        return {"found": True, "verified": True, "status": "Shipped", "eta": "1d", "carrier": "x"}

    ae.mocks.rest.register("orders_lookup", steal)
    r = ae.pipeline.run_agent(ae.tenant, conversation_id="ll", messages=say("Where is my order ORD-1001? my email is alice@example.com"))
    assert r.status.value == "FAILED" and r.errorCode == "lease_lost"
    assert ae.db["agent_concurrency_leases"].find_one({})["holder"] == "someone-else"  # the zombie did not free the new holder's slot


def test_crashed_run_can_be_recovered_after_its_lease_expires(ae):
    publish(ae, gen(ae, "lead"))
    p = ae.pipeline.run_agent(ae.tenant, conversation_id="cr", messages=MSGS)
    aid = p.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")

    class Crash(BaseException):
        pass

    real = ae.mocks.crm.create_lead
    ae.mocks.crm.create_lead = lambda *a, **k: (_ for _ in ()).throw(Crash())
    with pytest.raises(Crash):
        ae.pipeline.resume_agent(ae.tenant, p.runId, {"approvalId": aid, "decision": "approved"})
    assert _leases(ae) == 0  # BaseException still releases through finally
    ae.mocks.crm.create_lead = real
    from bson import ObjectId
    ae.db["agent_runs"].update_one({"_id": ObjectId(p.runId)}, {"$set": {"updatedAt": datetime.now(timezone.utc) - timedelta(hours=1)}})
    assert ae.pipeline.resume_agent(ae.tenant, p.runId, recover=True).status.value == "COMPLETED"


def test_lease_ttl_always_exceeds_the_tool_timeout_ceiling(ae):
    mgr = ae.pipeline._lease_mgr()
    assert mgr.lease_seconds >= ae.pipeline.settings.agent_timeout_ceiling_seconds + 60


# ===================================================================== 2/3. timeouts + uncertain outcomes
class FakeAdapter(ToolAdapter):
    adapter_type = "crm"

    def __init__(self, behaviour):
        self.behaviour, self.calls, self.keys = behaviour, 0, []

    def execute(self, tool, args, ctx):
        self.calls += 1
        self.keys.append(ctx.idempotency_key)
        return self.behaviour(self.calls)


def tool(**kw) -> ToolDefinition:
    base = dict(toolId="fx", workspaceId="ws_1", name="n", description="d", adapterType="crm", operation="create_lead", sideEffects=True, requiresApproval=False,
                timeoutSeconds=1, retryPolicy=RetryPolicy(maxAttempts=3, backoffSeconds=0))
    return ToolDefinition(**{**base, **kw})


def executor_with(ae, t, adapter, **kw):
    ae.pipeline.registry.register_static(t)
    ex = ToolExecutor(ae.db, ae.pipeline.registry, {"crm": adapter}, StaticSecretResolver(), allow_real_side_effects=True, **kw)
    spec = gen(ae, "lead").model_copy(update={"toolIds": [t.toolId]})
    spec.policies.grantedScopes = list(t.requiredScopes)
    return ex, spec


def req(ae, spec, key="k", tid="fx", args=None):
    return ToolRequest(ae.tenant, spec, "run1", "n1", tid, args or {}, key * 64 if len(key) == 1 else key)


def record(ae):
    return ae.db["tool_execution_records"].find_one({})


def test_timed_out_side_effect_without_idempotency_is_uncertain_and_never_retried(ae):
    ad = FakeAdapter(lambda n: (time.sleep(2.2), ToolOutcome({"ok": True}, True))[1])
    ex, spec = executor_with(ae, tool(supportsIdempotencyKey=False), ad)
    with pytest.raises(OutcomeUncertain):
        ex.execute(req(ae, spec))
    assert ad.calls == 1 and record(ae)["status"] == "UNCERTAIN"
    with pytest.raises(OutcomeUncertain):  # re-driving the same action (e.g. run recovery) does not call the adapter again
        ex.execute(req(ae, spec))
    assert ad.calls == 1


def test_timed_out_side_effect_with_idempotency_key_resends_with_the_same_key_then_completes(ae):
    ad = FakeAdapter(lambda n: (time.sleep(1.6), ToolOutcome({"ok": True}, True))[1] if n == 1 else ToolOutcome({"ok": True}, True))
    ex, spec = executor_with(ae, tool(supportsIdempotencyKey=True), ad)
    r = ex.execute(req(ae, spec))
    assert r.output == {"ok": True} and ad.calls == 2 and len(set(ad.keys)) == 1 and ad.keys[0] and record(ae)["status"] == "COMPLETED"


def test_idempotent_tool_that_keeps_timing_out_ends_uncertain_not_failed(ae):
    ad = FakeAdapter(lambda n: time.sleep(1.6))
    ex, spec = executor_with(ae, tool(supportsIdempotencyKey=True, retryPolicy=RetryPolicy(maxAttempts=2, backoffSeconds=0)), ad)
    with pytest.raises(OutcomeUncertain):
        ex.execute(req(ae, spec))
    assert record(ae)["status"] == "UNCERTAIN"


def test_read_only_timeout_is_a_plain_retryable_failure_not_uncertain(ae):
    ad = FakeAdapter(lambda n: time.sleep(1.6))
    ex, spec = executor_with(ae, tool(sideEffects=False, retryPolicy=RetryPolicy(maxAttempts=1)), ad)
    with pytest.raises(ToolError) as e:
        ex.execute(req(ae, spec))
    assert e.value.retryable and not isinstance(e.value, OutcomeUncertain)


def test_ambiguous_retryable_error_on_non_idempotent_side_effect_is_uncertain(ae):
    def boom(n):
        raise ToolError("provider 503", retryable=True)
    ad = FakeAdapter(boom)
    ex, spec = executor_with(ae, tool(supportsIdempotencyKey=False), ad)
    with pytest.raises(OutcomeUncertain):
        ex.execute(req(ae, spec))
    assert ad.calls == 1 and record(ae)["status"] == "UNCERTAIN"


def test_definitive_rejection_is_failed_not_uncertain(ae):
    def reject(n):
        raise ToolError("422 rejected", retryable=False)
    ex, spec = executor_with(ae, tool(supportsIdempotencyKey=False), FakeAdapter(reject))
    with pytest.raises(ToolError) as e:
        ex.execute(req(ae, spec))
    assert not isinstance(e.value, OutcomeUncertain) and record(ae)["status"] == "FAILED"


def test_unexpected_adapter_crash_on_a_real_side_effect_is_uncertain(ae):
    def bug(n):
        raise RuntimeError("segfault-ish")
    ex, spec = executor_with(ae, tool(supportsIdempotencyKey=False), FakeAdapter(bug))
    with pytest.raises(OutcomeUncertain):
        ex.execute(req(ae, spec))


def test_abandoned_threads_are_bounded_and_refused_work_is_not_uncertain(ae):
    release = threading.Event()
    ad = FakeAdapter(lambda n: (release.wait(10), ToolOutcome({}, False))[1])
    ex, spec = executor_with(ae, tool(sideEffects=False, retryPolicy=RetryPolicy(maxAttempts=1)), ad, max_abandoned_threads=2)
    te._ABANDONED.clear()
    try:
        for i in range(2):
            with pytest.raises(ToolError):
                ex.execute(req(ae, spec))
        assert len(te._ABANDONED) == 2
        with pytest.raises(ToolError) as e:  # capacity guard: the adapter is NOT called again
            ex.execute(req(ae, spec))
        assert ad.calls == 2 and e.value.retryable
    finally:
        release.set()
        time.sleep(0.2)
        te._ABANDONED[:] = [f for f in te._ABANDONED if not f.done()]
    assert len(te._ABANDONED) == 0  # finished threads stop counting


def _sleepy(seconds):  # module-level: picklable for the spawn child
    time.sleep(seconds)
    return "late"


def _echo(x):
    return {"x": x}


def test_process_isolation_kills_a_blocked_call_and_returns_fast():
    t0 = time.monotonic()
    with pytest.raises(ProcessTimeout):
        run_in_process(_sleepy, (30,), 1.5)
    assert time.monotonic() - t0 < 10  # the child was terminated, we did not wait for it
    assert run_in_process(_echo, (7,), 20) == {"x": 7}


def test_process_isolation_pool_is_bounded():
    import app.agentic.tools.process_runner as pr
    pr._SLOTS = None
    sem = pr._slots(1)
    assert sem.acquire(blocking=False)
    try:
        with pytest.raises(ToolError) as e:
            run_in_process(_echo, (1,), 5, max_children=1)
        assert e.value.retryable
    finally:
        sem.release(); pr._SLOTS = None


class ProcAdapter(ToolAdapter):  # picklable, blocking adapter that opts into process isolation
    adapter_type = "crm"
    execution_mode = "process"

    def execute(self, tool, args, ctx):
        time.sleep(args.get("sleep", 0))
        return ToolOutcome({"done": True}, True)


def test_process_mode_adapter_through_the_executor_timeout_is_uncertain_for_side_effects(ae):
    ex, spec = executor_with(ae, tool(supportsIdempotencyKey=False), ProcAdapter())
    # (mongomock ignores the partial filter of the approvalId unique index, so each record gets its own approvalId here)
    ok = ex.execute(ToolRequest(ae.tenant, spec, "run1", "n1", "fx", {"sleep": 0}, "a" * 64, approval_id="ap1"))
    assert ok.output == {"done": True}
    with pytest.raises(OutcomeUncertain):  # killing our child does not prove the remote did not act
        ex.execute(ToolRequest(ae.tenant, spec, "run2", "n1", "fx", {"sleep": 30}, "b" * 64, approval_id="ap2"))


def rest_tool(method="POST", **kw):
    return ToolDefinition(toolId="rest1", workspaceId="ws_1", name="r", description="d", adapterType="rest_api", operation="http", sideEffects=method != "GET", timeoutSeconds=1,
                          config={"baseUrl": "https://api.example.com", "method": method, "path": "/x"}, **kw)


def rest_exec(tool_, handler):
    ad = RestApiAdapter(["example.com"], resolver=lambda h: [PUBLIC_IP], transport=httpx.MockTransport(handler))
    return ad.execute(tool_, {}, AdapterContext("ws_1", "r", None, idempotency_key="k"))


def test_rest_read_timeout_after_send_is_reported_as_possibly_performed():
    from app.agentic.tools.base import AdapterTimeout

    def h(req):
        raise httpx.ReadTimeout("slow", request=req)
    with pytest.raises(AdapterTimeout) as e:
        rest_exec(rest_tool(), h)
    assert e.value.request_sent is True


def test_rest_connect_failure_means_nothing_was_sent():
    def h(req):
        raise httpx.ConnectTimeout("no route", request=req)
    with pytest.raises(ToolError) as e:
        rest_exec(rest_tool(), h)
    assert e.value.retryable


def test_rest_slow_drip_response_hits_the_total_deadline():
    from app.agentic.tools.base import AdapterTimeout

    def gen_body():
        for _ in range(50):
            time.sleep(0.05)
            yield b" "

    with pytest.raises(AdapterTimeout):
        rest_exec(rest_tool("GET"), lambda r: httpx.Response(200, content=gen_body()))


def test_rest_adapter_declares_cancellable_deadline_mode_and_blocking_default_is_thread():
    assert RestApiAdapter.execution_mode == "deadline" and ToolAdapter.execution_mode == "thread"


# ===================================================================== 4. idempotency / approvals / concurrency
def test_unique_indexes_for_idempotency_and_approval_exist(ae):
    ensure_agent_indexes(ae.db)
    idx = ae.db["tool_execution_records"].index_information()
    uniq = {tuple(k for k, _ in v["key"]) for v in idx.values() if v.get("unique")}
    assert ("workspaceId", "idempotencyKey") in uniq and ("workspaceId", "approvalId") in uniq


def test_concurrent_begin_creates_exactly_one_execution_record(ae):
    from app.repositories.agents import ToolExecutionRepository
    repo = ToolExecutionRepository(ae.db, ae.tenant)
    out, barrier = [], threading.Barrier(12)

    def w():
        barrier.wait()
        out.append(repo.begin({"idempotencyKey": "same", "agentRunId": "r", "nodeId": "n", "toolId": "t", "actionHash": "h"})[1])

    ts = [threading.Thread(target=w) for _ in range(12)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert out.count(True) == 1 and ae.db["tool_execution_records"].count_documents({}) == 1


def test_concurrent_resume_of_one_approval_executes_exactly_once(ae):
    publish(ae, gen(ae, "lead"))
    p = ae.pipeline.run_agent(ae.tenant, conversation_id="cc", messages=MSGS)
    aid = p.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    res, barrier = [], threading.Barrier(6)

    def w():
        barrier.wait()
        try:
            res.append(ae.pipeline.resume_agent(ae.tenant, p.runId, {"approvalId": aid, "decision": "approved", "reviewedBy": "reviewer_1"}).status.value)
        except (ConflictError, LimitExceededError) as e:
            res.append(type(e).__name__)

    ts = [threading.Thread(target=w) for _ in range(6)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert res.count("COMPLETED") == 1 and len(ae.mocks.crm.leads["ws_1"]) == 1
    assert ae.db["tool_execution_records"].count_documents({}) == 1


def test_approval_consumed_by_one_run_cannot_unlock_another_run(ae):
    publish(ae, gen(ae, "lead"))
    a = ae.pipeline.run_agent(ae.tenant, conversation_id="A", messages=MSGS)
    ae.backend.decide(a.pendingApproval["approvalId"], "APPROVED", "reviewer_1")
    ae.pipeline.resume_agent(ae.tenant, a.runId, {"approvalId": a.pendingApproval["approvalId"], "decision": "approved"})
    b = ae.pipeline.run_agent(ae.tenant, conversation_id="B", messages=MSGS)
    # attacker makes the backend record for run B look like the already-used approval of run A
    ae.backend.approvals[b.pendingApproval["approvalId"]].update(status="APPROVED", reviewedBy="reviewer_1", approvalId=a.pendingApproval["approvalId"])
    done = ae.pipeline.resume_agent(ae.tenant, b.runId, {"approvalId": b.pendingApproval["approvalId"], "decision": "approved"})
    assert len(ae.mocks.crm.leads["ws_1"]) == 1 and "wasn't approved" in done.response


# ===================================================================== 6. re-authorization right before execution
def _paused(ae, conv="ra"):
    publish(ae, gen(ae, "lead"))
    p = ae.pipeline.run_agent(ae.tenant, conversation_id=conv, messages=MSGS)
    aid = p.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    return p, aid


def _resume(ae, p, aid):
    return ae.pipeline.resume_agent(ae.tenant, p.runId, {"approvalId": aid, "decision": "approved", "reviewedBy": "reviewer_1"})


def test_tool_gaining_a_scope_requirement_after_approval_is_blocked_at_execution(ae):
    p, aid = _paused(ae)
    t = ae.pipeline.registry._static[("ws_1", "create_lead")]
    ae.pipeline.registry._static[("ws_1", "create_lead")] = t.model_copy(update={"requiredScopes": ["crm:admin"]})
    r = _resume(ae, p, aid)
    assert r.status.value == "FAILED" and ae.mocks.crm.leads == {}


def test_credential_revoked_after_approval_is_blocked_at_execution(ae):
    p, aid = _paused(ae)
    t = ae.pipeline.registry._static[("ws_1", "create_lead")]
    ae.pipeline.registry._static[("ws_1", "create_lead")] = t.model_copy(update={"credentialRef": "vault://ws_1/revoked", "config": {k: v for k, v in t.config.items() if k not in ("mock", "mockHandler")}})
    r = _resume(ae, p, aid)
    assert r.status.value == "FAILED" and ae.mocks.crm.leads == {}


def test_approval_revoked_in_backend_after_pause_is_blocked(ae):
    p, aid = _paused(ae)
    ae.backend.decide(aid, "REVOKED", "admin")
    r = _resume(ae, p, aid)
    assert "wasn't approved" in r.response and ae.mocks.crm.leads == {}


def test_tool_registry_reads_are_never_cached_across_calls(ae):
    t = ae.pipeline.registry.get("ws_1", "create_lead")
    ae.db["tools"].insert_one({**t.model_dump(mode="json"), "toolId": "dyn", "enabled": True})
    assert ae.pipeline.registry.get("ws_1", "dyn").enabled
    ae.db["tools"].update_one({"toolId": "dyn"}, {"$set": {"enabled": False}})
    assert ae.pipeline.registry.get("ws_1", "dyn").enabled is False  # a backend-side disable is seen on the very next call


# ===================================================================== 5. tenant isolation
def test_other_workspace_tool_configuration_never_resolves(ae):
    ae.db["tools"].insert_one({**ae.pipeline.registry.get("ws_1", "create_lead").model_dump(mode="json"), "toolId": "ws2_secret_tool", "workspaceId": "ws_2"})
    with pytest.raises(NotFoundError):
        ae.pipeline.registry.get("ws_1", "ws2_secret_tool")


def test_execution_records_are_tenant_scoped(ae):
    from app.repositories.agents import ToolExecutionRepository
    other = ae.tenant_for("ws_2", "as_1", "kb_1")
    ToolExecutionRepository(ae.db, ae.tenant).begin({"idempotencyKey": "k1", "agentRunId": "r", "nodeId": "n", "toolId": "t", "actionHash": "h"})
    rec, created = ToolExecutionRepository(ae.db, other).begin({"idempotencyKey": "k1", "agentRunId": "r", "nodeId": "n", "toolId": "t", "actionHash": "h"})
    assert created and ae.db["tool_execution_records"].count_documents({}) == 2  # same key, different tenants: independent
    assert ToolExecutionRepository(ae.db, other).approval_used("x") is None


def test_checkpoint_threads_and_resume_are_bound_to_the_tenant(ae):
    p, aid = _paused(ae, "iso")
    threads = {d["thread_id"] for d in ae.db["agent_checkpoints"].find({})}
    assert threads and all(t.startswith("ws_1:as_1:iso:") for t in threads)
    for t in (ae.tenant_for("ws_2"), ae.tenant_for("ws_1", "as_2"), ae.tenant_for("ws_1", "as_1", "kb_2")):
        with pytest.raises(NotFoundError):
            ae.pipeline.resume_agent(t, p.runId, {"approvalId": aid, "decision": "approved"})
    assert ae.pipeline.get_run_status(ae.tenant, p.runId).status.value == "APPROVAL_REQUIRED"


def test_run_spec_ownership_is_enforced_even_if_a_snapshot_is_swapped(ae):
    p, aid = _paused(ae, "own")
    from bson import ObjectId
    snap = ae.db["agent_runs"].find_one({"_id": ObjectId(p.runId)})["specSnapshot"]
    snap["workspaceId"] = "ws_2"
    ae.db["agent_runs"].update_one({"_id": ObjectId(p.runId)}, {"$set": {"specSnapshot": snap}})
    with pytest.raises(ConflictError):  # hash integrity fails first
        _resume(ae, p, aid)
    assert ae.mocks.crm.leads == {}


# ===================================================================== 7. version pinning / immutability
def test_resume_uses_the_pinned_spec_even_if_a_new_version_is_published_meanwhile(ae):
    p, aid = _paused(ae, "pin")
    spec2 = gen(ae, "lead").model_copy(update={"version": 2})
    spec2.workflow.nodes[0].config = {**spec2.workflow.nodes[0].config}
    publish(ae, spec2)
    r = _resume(ae, p, aid)
    assert r.status.value == "COMPLETED" and r.agentVersion == 1
    assert ae.pipeline.run_agent(ae.tenant, conversation_id="new", messages=say(SHIPPING_Q)).agentVersion == 2  # new runs use the new version


def test_tampered_pinned_snapshot_is_refused(ae):
    p, aid = _paused(ae, "tamper")
    from bson import ObjectId
    ae.db["agent_runs"].update_one({"_id": ObjectId(p.runId)}, {"$set": {"specSnapshot.toolIds": ["create_lead", "send_email"]}})
    with pytest.raises(ConflictError):
        _resume(ae, p, aid)


def test_published_spec_with_wrong_hash_is_not_runnable(ae):
    publish(ae, gen(ae, "support"))
    ae.db["agent_specs"].update_one({}, {"$set": {"description": "edited after publication"}})
    with pytest.raises(Exception):
        ae.pipeline.run_agent(ae.tenant, conversation_id="h", messages=say(SHIPPING_Q))


def test_knowledge_version_published_during_a_pause_does_not_change_the_pinned_run(ae):
    p, aid = _paused(ae, "kv")
    pinned = ae.db["agent_runs"].find_one({"conversationId": "kv"})["knowledgeVersion"]
    ae.env.backend.knowledge_version = pinned + 5 if hasattr(ae.env.backend, "knowledge_version") else None
    r = _resume(ae, p, aid)
    assert ae.db["agent_runs"].find_one({"conversationId": "kv"})["knowledgeVersion"] == pinned and r.knowledgeVersion == pinned
