"""MOCKED DEMONSTRATION of human-in-the-loop approval: pause with a checkpoint, simulate the backend's reviewer, resume (also
from a different pipeline instance), then show that a replay and a denied approval do nothing.

    python scripts/demo_agent_approval.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _demo_agent_common import banner, refuse_real, show_run, step  # noqa: E402

from app.utils.exceptions import ConflictError  # noqa: E402
from tests.fixtures.agent_support import build_agent_env, gen, publish, say  # noqa: E402

refuse_real(sys.argv)
banner()
ae = build_agent_env()
publish(ae, gen(ae, "lead"))
msgs = say("I'd like a demo. I'm Dana Lee, dana@example.com", "May we store your details?", "yes")
step(1, "run until the sensitive action (create_lead needs approval)")
r = ae.pipeline.run_agent(ae.tenant, conversation_id="a1", messages=msgs)
show_run(r); print(f"      leads in CRM: {len(ae.mocks.crm.leads.get('ws_1', []))}   checkpoints stored: {ae.db['agent_checkpoints'].count_documents({})}")
aid = r.pendingApproval["approvalId"]
step(2, "reviewer approves (simulated backend decision) -> resume from checkpoint")
ae.backend.decide(aid, "APPROVED", "reviewer_1")
d = ae.pipeline.resume_agent(ae.tenant, r.runId, {"approvalId": aid, "decision": "approved", "reviewedBy": "reviewer_1"})
show_run(d); print(f"      leads in CRM: {len(ae.mocks.crm.leads['ws_1'])}")
step(3, "replaying the same approval is rejected")
try:
    ae.pipeline.resume_agent(ae.tenant, r.runId, {"approvalId": aid, "decision": "approved"}); ok = False
except ConflictError as e:
    ok = True; print(f"      rejected: {e}")
step(4, "a denied approval never executes the action (and is not a knowledge gap)")
r2 = ae.pipeline.run_agent(ae.tenant, conversation_id="a2", messages=msgs)
ae.backend.decide(r2.pendingApproval["approvalId"], "DENIED", "reviewer_1")
d2 = ae.pipeline.resume_agent(ae.tenant, r2.runId, {"approvalId": r2.pendingApproval["approvalId"], "decision": "denied", "reviewedBy": "reviewer_1"})
show_run(d2); print(f"      leads in CRM: {len(ae.mocks.crm.leads['ws_1'])}   knowledge gaps: {len(ae.backend.gaps)}")
ok = ok and len(ae.mocks.crm.leads["ws_1"]) == 1 and not ae.backend.gaps
print("\nRESULT:", "ok" if ok else "FAILURES")
raise SystemExit(0 if ok else 1)
