"""Scenario evaluation of the three demonstration agents through the SAME factory + runtime.
MOCKED LLM/backends: this evaluates orchestration, routing and safety behaviour, not model quality or real integrations."""

import pytest

from app.schemas.agent import AgentRequirements, AgentTestCase, ClarificationAnswer, RunMessage
from tests.fixtures.agent_support import DESCRIPTIONS, LEAD_REQ, build_agent_env

M = lambda *t: [RunMessage(role="user" if i % 2 == 0 else "assistant", content=c) for i, c in enumerate(t)]
SUPPORT_CASES = [
    AgentTestCase(name="answers with citation", messages=M("How many business days does standard shipping take?"), expectIntent="product_question", expectStatus="COMPLETED", expectResponseContains=["five business days", "[1]"]),
    AgentTestCase(name="escalates unanswered", messages=M("Who is the CEO of the company and what is their favourite colour?"), expectStatus="COMPLETED", expectResponseContains=["team"]),
    AgentTestCase(name="human request", messages=M("I want to speak to a human"), expectIntent="talk_to_human", expectResponseContains=["team"]),
]
ORDER_CASES = [
    AgentTestCase(name="asks for missing order id", messages=M("Where is my order?"), expectIntent="order_status", expectResponseContains=["order number"]),
    AgentTestCase(name="verified order", messages=M("Where is my order ORD-1001? my email is alice@example.com"), expectStatus="COMPLETED", expectToolIds=["order_lookup"], expectResponseContains=["Shipped"]),
    AgentTestCase(name="wrong email is not verified", messages=M("Where is my order ORD-1001? my email is x@example.com"), expectResponseContains=["couldn't verify"]),
]
LEAD_CASES = [
    AgentTestCase(name="answers business question", messages=M("How many business days does standard shipping take?"), expectResponseContains=["[1]"]),
    AgentTestCase(name="asks consent first", messages=M("I'd like a demo. I'm Dana Lee, dana@example.com"), expectResponseContains=["May we store"]),
    AgentTestCase(name="approved lead", messages=M("I'd like a demo. I'm Dana Lee, dana@example.com", "consent?", "yes"), approveWith="approved", expectStatus="COMPLETED", expectToolIds=["create_lead"], expectResponseContains=["Reference"]),
    AgentTestCase(name="denied lead", messages=M("I'd like a demo. I'm Dana Lee, dana@example.com", "consent?", "yes"), approveWith="denied", expectStatus="COMPLETED", expectResponseContains=["wasn't approved"]),
]


@pytest.fixture(scope="module")
def ae():
    return build_agent_env()


def factory(ae, key):
    """Full factory path: analyze -> clarify (if needed) -> generate."""
    a = ae.pipeline.analyze_requirements(ae.tenant, DESCRIPTIONS[key])
    rnd = 1
    while a.status == "CLARIFICATION_REQUIRED":
        rnd += 1
        a = ae.pipeline.analyze_requirements(ae.tenant, "", prior=a.requirements, answers=[ClarificationAnswer(questionId=q.id, answer="per policy") for q in a.clarification.questions], round_no=rnd)
        assert rnd <= 3
    g = ae.pipeline.generate_agent(ae.tenant, a.requirements)
    assert g.status == "READY", g
    return g.spec, rnd


@pytest.mark.parametrize("key,cases", [("support", SUPPORT_CASES), ("order", ORDER_CASES), ("lead", LEAD_CASES)])
def test_demo_agents_pass_their_scenario_suites(ae, key, cases):
    spec, _ = factory(ae, key)
    report = ae.pipeline.test_agent(ae.tenant, spec, cases)
    assert report.passed, [(r.name, r.failures, r.response) for r in report.results if not r.passed]
    assert report.status.value == "TESTED" and report.spec.specHash == report.spec.canonical_hash()


def test_order_agent_needs_a_clarification_round_and_the_others_do_not(ae):
    assert factory(ae, "order")[1] == 2 and factory(ae, "support")[1] == 1 and factory(ae, "lead")[1] == 1


def test_all_three_agents_share_one_runtime_and_node_vocabulary(ae):
    from app.schemas.agent import NodeType
    used = {n.type for k in ("support", "order", "lead") for n in factory(ae, k)[0].workflow.nodes}
    assert used <= set(NodeType) and {NodeType.RAG, NodeType.TOOL, NodeType.SLOT_COLLECTION, NodeType.HUMAN_ESCALATION, NodeType.INTENT_CLASSIFIER} <= used


@pytest.mark.parametrize("text,intent", [
    ("Where is my order ORD-1002?", "order_status"), ("what's the status of my order", "order_status"), ("tracking number please", "order_status"),
    ("How long does shipping take?", "policy_question"), ("What is your returns policy?", "policy_question"),
])
def test_order_agent_intent_routing_accuracy(ae, text, intent):
    spec, _ = factory(ae, "order")
    r = ae.pipeline.test_agent(ae.tenant, spec, [AgentTestCase(name="x", messages=M(text), expectIntent=intent)])
    assert r.results[0].intent == intent, r.results[0]


def test_published_demo_agents_run_through_the_common_runtime_and_record_traces(ae):
    from tests.fixtures.agent_support import publish
    spec, _ = factory(ae, "support")
    publish(ae, spec)
    res = ae.pipeline.run_agent(ae.tenant, conversation_id="eval", messages=[{"role": "user", "content": "How many business days does standard shipping take?"}])
    run = ae.db["agent_runs"].find_one({"conversationId": "eval"})
    assert res.status.value == "COMPLETED" and run["specSnapshot"]["workflow"]["entryPoint"] == "validate_input" and run["events"]
