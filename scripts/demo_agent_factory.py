"""MOCKED DEMONSTRATION of the Agent Factory: requirements -> clarification -> tools -> workflow -> spec -> validation
-> build (LangGraph compile) -> test -> deployment plan, for the Customer Support, Order Tracking and Lead Generation agents.

    python scripts/demo_agent_factory.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _demo_agent_common import banner, refuse_real, step  # noqa: E402

from app.schemas.agent import AgentTestCase, ClarificationAnswer, RunMessage  # noqa: E402
from tests.fixtures.agent_support import DESCRIPTIONS, build_agent_env  # noqa: E402

refuse_real(sys.argv)
banner()
ae = build_agent_env()
ok = True
for key, title in (("support", "Customer Support"), ("order", "Order Tracking"), ("lead", "Lead Generation")):
    print("\n" + "#" * 78 + f"\n# {title} agent\n" + "#" * 78)
    step(1, "analyze requirements")
    a = ae.pipeline.analyze_requirements(ae.tenant, DESCRIPTIONS[key])
    print(f"      status={a.status} objective={a.requirements.businessObjective!r}")
    rnd = 1
    while a.status == "CLARIFICATION_REQUIRED":
        rnd += 1
        step(2, f"clarification round {rnd - 1}: " + "; ".join(q.question for q in a.clarification.questions))
        a = ae.pipeline.analyze_requirements(ae.tenant, "", prior=a.requirements, answers=[ClarificationAnswer(questionId=q.id, answer="email must match the order") for q in a.clarification.questions], round_no=rnd)
        print(f"      status={a.status}")
    step(3, "resolve knowledge base + select tools + generate workflow + spec + validate")
    g = ae.pipeline.generate_agent(ae.tenant, a.requirements)
    spec = g.spec
    print(f"      status={g.status} kb={spec.knowledge.knowledgeBaseId} pinVersion={spec.knowledge.pinKnowledgeVersion} tools={spec.toolIds} hash={spec.canonical_hash()[:12]}")
    print("      workflow nodes: " + ", ".join(f"{n.id}[{n.type.value}]" for n in spec.workflow.nodes))
    print(f"      validation: valid={g.validation.valid} errors={len(g.validation.errors)} warnings={len(g.validation.warnings)}")
    step(4, "build (compile typed JSON graph to LangGraph StateGraph, trusted nodes only)")
    built, _ = ae.pipeline.build_agent(ae.tenant, spec)
    print(f"      status={built.status.value} (compiled to a LangGraph StateGraph without eval/exec)")
    step(5, "test in sandbox (mock tools, local approvals)")
    cases = {"support": [AgentTestCase(name="cited answer", messages=[RunMessage(role="user", content="How many business days does standard shipping take?")], expectResponseContains=["[1]"])],
             "order": [AgentTestCase(name="verified order", messages=[RunMessage(role="user", content="Where is my order ORD-1001? my email is alice@example.com")], expectToolIds=["order_lookup"], expectResponseContains=["Shipped"])],
             "lead": [AgentTestCase(name="approved lead", messages=[RunMessage(role="user", content=m) for m in ("I'd like a demo. I'm Dana Lee, dana@example.com", "?", "yes")][:1] + [RunMessage(role="assistant", content="May we store your details?"), RunMessage(role="user", content="yes")], approveWith="approved", expectToolIds=["create_lead"])]}[key]
    rep = ae.pipeline.test_agent(ae.tenant, spec, cases)
    print(f"      passed={rep.passed} status={rep.status.value} " + "; ".join(f"{r.name}={'ok' if r.passed else r.failures}" for r in rep.results))
    ok &= rep.passed
    step(6, "prepare deployment (the BACKEND owns publication; nothing is published here)")
    plan = ae.pipeline.prepare_deployment(ae.tenant, rep.spec)
    print(f"      specHash={plan['specHash'][:12]} plan={plan['plan']}\n      {plan['note']}")
print("\nRESULT:", "all three agents generated through the common factory" if ok else "FAILURES")
raise SystemExit(0 if ok else 1)
