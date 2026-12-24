"""Human-in-the-loop approvals, durable idempotency and crash recovery (MOCKED backend/CRM; mongomock checkpoints)."""

from datetime import datetime, timedelta, timezone

import pytest

from app.agentic.tools.tool_executor import OutcomeUncertain, ToolRequest
from app.agentic.guardrails.tool_guard import action_hash
from app.schemas.agent import WorkflowEdge
from app.utils.exceptions import BadRequestError, ConflictError, NotFoundError, ServiceUnavailableError
from tests.fixtures.agent_support import build_agent_env, gen, publish, say, types

MSGS = say("I'd like a demo. I'm Dana Lee, dana@example.com", "May we store your details?", "yes")


class Crash(BaseException):
    """Simulates a worker process dying mid-node (not an Exception, so nothing in the runtime can catch it)."""


@pytest.fixture
def ae():
    a = build_agent_env()
    publish(a, gen(a, "lead"))
    return a


def start(ae, conv="lead1", requested_by=None, msgs=MSGS):
    return ae.pipeline.run_agent(ae.tenant, conversation_id=conv, messages=msgs, requested_by=requested_by)


def decide_and_resume(ae, res, status="APPROVED", by="reviewer_1", decision="approved"):
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, status, by)
    return ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": decision, "reviewedBy": by})


def leads(ae):
    return ae.mocks.crm.leads.get("ws_1", [])


# ---------------------------------------------------------------- interruption
def test_sensitive_action_pauses_with_approval_required_and_persists_checkpoint(ae):
    res = start(ae)
    assert res.status.value == "APPROVAL_REQUIRED" and res.response is None
    assert leads(ae) == [] and "tool_completed" not in types(res)
    pa = res.pendingApproval
    assert pa["toolId"] == "create_lead" and pa["summary"]["arguments"]["email"] == "dana@example.com" and "approval_required" in types(res)
    appr = ae.backend.approvals[pa["approvalId"]]
    assert appr["status"] == "PENDING" and len(appr["actionHash"]) == 64 and appr["agentRunId"] == res.runId and appr["toolId"] == "create_lead"
    assert ae.db["agent_checkpoints"].count_documents({}) > 0
    assert ae.backend.run_status[-1] == {"runId": res.runId, "status": "APPROVAL_REQUIRED"}


def test_only_one_backend_approval_is_created_per_gate(ae):
    res = start(ae)
    decide_and_resume(ae, res)
    assert len(ae.backend.approvals) == 1


def test_no_approval_without_consent_and_required_details(ae):
    r = ae.pipeline.run_agent(ae.tenant, conversation_id="n1", messages=say("I'd like a demo. I'm Dana Lee, dana@example.com"))
    assert r.status.value == "COMPLETED" and r.needsInput and "consent" in r.response.lower() or "store your name" in r.response
    assert ae.backend.approvals == {} and leads(ae) == []


# ---------------------------------------------------------------- approved
def test_approved_action_executes_once_and_run_completes(ae):
    res = start(ae)
    done = decide_and_resume(ae, res)
    assert done.status.value == "COMPLETED" and "Reference: lead_1" in done.response and done.toolCallCount == 1
    assert [l["email"] for l in leads(ae)] == ["dana@example.com"] and leads(ae)[0]["consent"] is True
    rec = ae.db["tool_execution_records"].find_one({})
    assert rec["status"] == "COMPLETED" and rec["approvalId"] == res.pendingApproval["approvalId"] and rec["workspaceId"] == "ws_1" and rec["agentRunId"] == res.runId
    assert "approval_resolved" in types(done) and ae.pipeline.get_run_status(ae.tenant, res.runId).pendingApproval is None


def test_resume_survives_a_fresh_pipeline_instance_after_restart(ae):
    res = start(ae)
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    from app.services.agent_factory import build_agent_pipeline
    from app.agentic.memory.checkpoint_store import CheckpointStore
    from app.agentic.tools.secrets import StaticSecretResolver
    from app.agentic.tools.demo_tools import demo_tools
    fresh = build_agent_pipeline(ae.pipeline.settings, ae.env.pipeline, backend=ae.pipeline.backend, checkpoints=CheckpointStore.from_settings(ae.pipeline.settings, ae.db),
                                 secrets=StaticSecretResolver(), mock_stack=ae.mocks, extra_tools=demo_tools("ws_1"))
    done = fresh.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved"})
    assert done.status.value == "COMPLETED" and len(leads(ae)) == 1


def test_resume_before_a_decision_is_rejected_and_run_stays_paused(ae):
    res = start(ae)
    with pytest.raises(ConflictError):
        ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": res.pendingApproval["approvalId"], "decision": "approved"})
    assert ae.pipeline.get_run_status(ae.tenant, res.runId).status.value == "APPROVAL_REQUIRED" and leads(ae) == []


def test_resume_with_wrong_approval_id_is_rejected(ae):
    res = start(ae)
    with pytest.raises(BadRequestError):
        ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": "appr_999", "decision": "approved"})


# ---------------------------------------------------------------- denied / expired / revoked
@pytest.mark.parametrize("status", ["DENIED", "REVOKED", "EXPIRED"])
def test_denied_revoked_or_expired_decisions_never_execute(ae, status):
    res = start(ae)
    done = decide_and_resume(ae, res, status=status, decision="denied")
    assert done.status.value == "COMPLETED" and "wasn't approved" in done.response and leads(ae) == []
    assert ae.db["tool_execution_records"].count_documents({}) == 0
    assert ae.backend.gaps == []  # a denied approval is not a knowledge gap


def test_approval_expiry_is_enforced_even_if_backend_says_approved(ae):
    res = start(ae)
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    ae.backend.approvals[aid]["expiresAt"] = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    done = ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved"})
    assert "wasn't approved" in done.response and leads(ae) == []


def test_approval_without_a_reviewer_identity_is_refused(ae):
    res = start(ae)
    done = decide_and_resume(ae, res, by=None)
    assert "wasn't approved" in done.response and leads(ae) == []


def test_self_approval_is_forbidden(ae):
    res = start(ae, requested_by="user_42")
    done = decide_and_resume(ae, res, by="user_42")
    assert "wasn't approved" in done.response and leads(ae) == []


def test_caller_claimed_approved_cannot_override_backend_denial(ae):
    res = start(ae)
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, "DENIED", "reviewer_1")
    done = ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved", "reviewedBy": "reviewer_1"})
    assert leads(ae) == [] and "wasn't approved" in done.response


# ---------------------------------------------------------------- hash / run / tool binding
@pytest.mark.parametrize("field,value", [("actionHash", "0" * 64), ("agentRunId", "someone-elses-run"), ("toolId", "send_email")])
def test_approval_bound_to_exact_action_run_and_tool(ae, field, value):
    res = start(ae)
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    ae.backend.approvals[aid][field] = value
    done = ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved"})
    assert leads(ae) == [] and "wasn't approved" in done.response


def test_action_hash_changes_with_any_argument_or_context():
    from app.agentic.tools.demo_tools import demo_tools
    t = demo_tools("ws_1")[1]
    base = action_hash("ws_1", "r1", "n1", t, {"name": "A", "email": "a@x.co", "consent": True})
    assert base == action_hash("ws_1", "r1", "n1", t, {"consent": True, "email": "a@x.co", "name": "A"})  # canonical
    for variant in (("ws_2", "r1", "n1", {"name": "A", "email": "a@x.co", "consent": True}), ("ws_1", "r2", "n1", {"name": "A", "email": "a@x.co", "consent": True}),
                    ("ws_1", "r1", "n2", {"name": "A", "email": "a@x.co", "consent": True}), ("ws_1", "r1", "n1", {"name": "A", "email": "evil@x.co", "consent": True})):
        assert action_hash(variant[0], variant[1], variant[2], t, variant[3]) != base


def test_approval_id_from_another_run_cannot_be_used(ae):
    a = start(ae, conv="A")
    b = start(ae, conv="B")
    ae.backend.decide(a.pendingApproval["approvalId"], "APPROVED", "reviewer_1")
    with pytest.raises(BadRequestError):
        ae.pipeline.resume_agent(ae.tenant, b.runId, {"approvalId": a.pendingApproval["approvalId"], "decision": "approved"})
    assert leads(ae) == []


# ---------------------------------------------------------------- replay / duplicates
def test_resume_replay_after_completion_is_rejected(ae):
    res = start(ae)
    done = decide_and_resume(ae, res)
    assert done.status.value == "COMPLETED"
    with pytest.raises(ConflictError):
        ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": res.pendingApproval["approvalId"], "decision": "approved"})
    assert len(leads(ae)) == 1


def test_concurrent_duplicate_resume_gets_conflict_and_one_execution(ae):
    res = start(ae)
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    ae.pipeline._runs(ae.tenant).transition(res.runId, ["APPROVAL_REQUIRED"], "RUNNING")  # first resume already claimed the run
    with pytest.raises(ConflictError):
        ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved"})
    assert leads(ae) == []


def test_same_action_twice_is_executed_once_via_idempotency_record(ae):
    spec = gen(ae, "lead")
    req = ToolRequest(ae.tenant, spec, "run-x", "call_create_lead", "create_lead", {"name": "A B", "email": "a@x.co", "consent": True}, "h" * 64, approval_id="appr_x")
    r1 = ae.pipeline.executor.execute(req)
    r2 = ae.pipeline.executor.execute(req)
    assert not r1.replayed and r2.replayed and r1.output == r2.output and len(leads(ae)) == 1
    assert ae.db["tool_execution_records"].count_documents({}) == 1


def test_one_approval_cannot_authorize_a_second_different_action(ae):
    spec = gen(ae, "lead")
    ae.pipeline.executor.execute(ToolRequest(ae.tenant, spec, "run-x", "n1", "create_lead", {"name": "A B", "email": "a@x.co", "consent": True}, "h1" * 32, approval_id="appr_x"))
    with pytest.raises(ConflictError):
        ae.pipeline.executor.execute(ToolRequest(ae.tenant, spec, "run-x", "n2", "create_lead", {"name": "C D", "email": "c@x.co", "consent": True}, "h2" * 32, approval_id="appr_x"))
    assert len(leads(ae)) == 1


def test_executor_refuses_approval_required_tools_without_a_verified_approval(ae):
    spec = gen(ae, "lead")
    from app.agentic.tools.tool_executor import ApprovalMissing
    with pytest.raises(ApprovalMissing):
        ae.pipeline.executor.execute(ToolRequest(ae.tenant, spec, "run-y", "call_create_lead", "create_lead", {"name": "A B", "email": "a@x.co", "consent": True}, "h" * 64))
    assert leads(ae) == []


def test_runtime_gates_by_tool_flag_even_if_workflow_has_no_gate(ae):
    spec = gen(ae, "lead").model_copy(deep=True)
    spec.workflow.approvalGates = []  # bypasses the validator
    res = ae.pipeline.run_agent(ae.tenant, conversation_id="nogate", messages=MSGS, spec=spec, sandbox=True)
    assert res.status.value == "APPROVAL_REQUIRED"  # tool.requiresApproval is enforced at runtime, independently of the graph


# ---------------------------------------------------------------- permissions rechecked on resume
def test_tool_disabled_between_approval_and_resume_is_not_executed(ae):
    res = start(ae)
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    t = ae.pipeline.registry._static[("ws_1", "create_lead")]
    ae.pipeline.registry._static[("ws_1", "create_lead")] = t.model_copy(update={"enabled": False})
    done = ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved"})
    assert done.status.value == "FAILED" and leads(ae) == [] and done.errorCode


def test_entitlement_revoked_between_approval_and_resume_blocks_resume(ae):
    res = start(ae)
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    ae.backend.enable("ws_1", mode="RAG_ONLY")
    from app.utils.exceptions import EntitlementError
    with pytest.raises(EntitlementError):
        ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved"})
    assert leads(ae) == []


def test_backend_outage_during_approval_verification_fails_closed(ae):
    res = start(ae)
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    ae.backend.down = True
    with pytest.raises(ServiceUnavailableError):
        ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved"})
    assert leads(ae) == []


# ---------------------------------------------------------------- cancellation
def test_cancelling_a_paused_run_revokes_the_approval_and_blocks_resume(ae):
    res = start(ae)
    aid = res.pendingApproval["approvalId"]
    out = ae.pipeline.cancel_agent(ae.tenant, res.runId)
    assert out.status.value == "CANCELLED" and ae.backend.approvals[aid]["status"] == "REVOKED" and out.pendingApproval is None
    assert ae.db["agent_checkpoints"].count_documents({"thread_id": {"$regex": res.runId}}) == 0
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    with pytest.raises(ConflictError):
        ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved"})
    assert leads(ae) == [] and ae.pipeline.cancel_agent(ae.tenant, res.runId).status.value == "CANCELLED"  # idempotent


def test_completed_run_cannot_be_cancelled(ae):
    res = start(ae)
    decide_and_resume(ae, res)
    with pytest.raises(ConflictError):
        ae.pipeline.cancel_agent(ae.tenant, res.runId)


# ---------------------------------------------------------------- worker failure recovery
def _stale(ae, run_id):
    ae.db["agent_runs"].update_one({"_id": __import__("bson").ObjectId(run_id)}, {"$set": {"updatedAt": datetime.now(timezone.utc) - timedelta(hours=1)}})


def _crash_after_side_effect(ae):
    real = ae.mocks.crm.create_lead
    state = {"crashed": False}

    def create(ws, lead, key):
        rec = real(ws, lead, key)
        if not state["crashed"]:
            state["crashed"] = True
            raise Crash()  # the lead exists in the CRM, but we never recorded completion
        return rec

    ae.mocks.crm.create_lead = create


def test_crash_after_external_side_effect_recovers_without_duplicating_when_provider_supports_idempotency(ae):
    res = start(ae)
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    _crash_after_side_effect(ae)
    with pytest.raises(Crash):
        ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved"})
    assert ae.pipeline.get_run_status(ae.tenant, res.runId).status.value == "RUNNING" and len(leads(ae)) == 1
    with pytest.raises(ConflictError):  # not stale yet: another worker may still own it
        ae.pipeline.resume_agent(ae.tenant, res.runId, recover=True)
    _stale(ae, res.runId)
    done = ae.pipeline.resume_agent(ae.tenant, res.runId, recover=True)
    assert done.status.value == "COMPLETED" and len(leads(ae)) == 1 and "Reference: lead_1" in done.response
    assert ae.db["tool_execution_records"].find_one({})["attempts"] >= 2


def test_uncertain_outcome_without_idempotency_support_is_never_retried(ae):
    t = ae.pipeline.registry._static[("ws_1", "create_lead")]
    ae.pipeline.registry._static[("ws_1", "create_lead")] = t.model_copy(update={"supportsIdempotencyKey": False, "retryPolicy": __import__("app.schemas.agent", fromlist=["RetryPolicy"]).RetryPolicy(maxAttempts=1)})
    spec = gen(ae, "lead")
    publish(ae, spec)  # re-publish with the stricter tool
    res = start(ae, conv="u1")
    aid = res.pendingApproval["approvalId"]
    ae.backend.decide(aid, "APPROVED", "reviewer_1")
    _crash_after_side_effect(ae)
    with pytest.raises(Crash):
        ae.pipeline.resume_agent(ae.tenant, res.runId, {"approvalId": aid, "decision": "approved"})
    _stale(ae, res.runId)
    done = ae.pipeline.resume_agent(ae.tenant, res.runId, recover=True)
    assert done.status.value == "FAILED" and done.errorCode == "outcome_uncertain" and len(leads(ae)) == 1  # exactly one, no blind retry
    assert ae.db["tool_execution_records"].find_one({})["status"] == "UNCERTAIN"


def test_recover_only_applies_to_stale_running_runs(ae):
    res = start(ae)
    with pytest.raises(ConflictError):
        ae.pipeline.resume_agent(ae.tenant, res.runId, recover=True)  # paused, not running


# ---------------------------------------------------------------- sandbox
def test_sandbox_approvals_are_local_and_decided_by_the_test_case(ae):
    from app.schemas.agent import AgentTestCase, RunMessage
    spec = gen(ae, "lead")
    case = lambda name, d: AgentTestCase(name=name, messages=[RunMessage(**m) for m in MSGS], approveWith=d, expectStatus="COMPLETED", expectToolIds=["create_lead"] if d == "approved" else [])
    rep = ae.pipeline.test_agent(ae.tenant, spec, [case("approved flow", "approved"), case("denied flow", "denied")])
    assert rep.passed and rep.status.value == "TESTED" and rep.specHash == rep.spec.canonical_hash()
    assert ae.backend.approvals == {} and ae.backend.gaps == []  # sandbox never touches backend approvals or gaps
