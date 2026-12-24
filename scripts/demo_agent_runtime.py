"""MOCKED DEMONSTRATION of the common agent runtime: RAG retrieval with citations, mock tool call, escalation, SSE-style events.

    python scripts/demo_agent_runtime.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _demo_agent_common import banner, refuse_real, show_run, step  # noqa: E402

from tests.fixtures.agent_support import build_agent_env, gen, publish, say  # noqa: E402

refuse_real(sys.argv)
banner()
ae = build_agent_env()
for k in ("support", "order"):
    publish(ae, gen(ae, k))  # stands in for the backend publishing; both run on the SAME runtime
ok = True
step(1, "RAG tool inside the agent: grounded answer with citation")
r = ae.pipeline.run_agent(ae.tenant, conversation_id="d1", messages=say("How many business days does standard shipping take?"))
show_run(r); ok &= "[1]" in (r.response or "")
step(2, "question outside the knowledge base: escalation, recorded as a knowledge gap")
r = ae.pipeline.run_agent(ae.tenant, conversation_id="d2", messages=say("Who is the CEO of the company and what is their favourite colour?"))
show_run(r); print(f"      knowledge gaps reported to backend: {len(ae.backend.gaps)}")
step(3, "stream the same agent (event names as sent over SSE)")
print("      " + " ".join(e["type"] for e in ae.pipeline.stream_agent(ae.tenant, conversation_id="d3", messages=say("How many business days does standard shipping take?"))))
print("\nRESULT:", "ok" if ok else "FAILURES")
raise SystemExit(0 if ok else 1)
