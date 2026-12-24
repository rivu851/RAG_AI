"""The ten-step demonstration flow, shared by the real and the mocked demo."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag.rag_pipeline import RagPipeline  # noqa: E402
from app.schemas.knowledge import ApprovedQAInput, IngestionSpec  # noqa: E402
from app.schemas.tenant import TenantContext  # noqa: E402

KNOWN_Q = "How many business days does standard shipping take?"
UNKNOWN_Q = "Who is the CEO of Acme and what is their favourite colour?"
APPROVED = "The CEO of Acme is Jane Doe, and her favourite colour is green."


def step(n: int, title: str) -> None:
    print(f"\n[{n}/7] {title}")


def show(r) -> None:
    print(f"      status      : {r.status}   (knowledge v{r.knowledgeVersion}, {r.latencyMs:.0f} ms)")
    print(f"      answer      : {r.answer}")
    for c in r.citations:
        where = c.sourceUrl or c.title
        print(f"      citation [{c.index}]: {where} | {' > '.join(c.headings) or '-'} | p.{c.pageNumber} | \"{c.snippet[:70]}...\"")
    print(f"      evidence    : best={r.evidence.bestScore and round(r.evidence.bestScore, 3)} threshold={r.evidence.threshold} reason={r.evidence.reason}")
    if r.confidence:
        print(f"      confidence  : {r.confidence.level} ({r.confidence.score}) {r.confidence.components}")
    print(f"      knowledgeGap: {r.knowledgeGap.model_dump()}")
    if r.tokenUsage:
        print(f"      tokens      : {r.tokenUsage.model_dump()}")


def run_flow(pipeline: RagPipeline, tenant: TenantContext, spec: IngestionSpec, backend_events=None) -> bool:
    step(1, "Register a knowledge source")
    sid = pipeline.register_source(tenant, spec)
    print(f"      sourceId={sid} status=REGISTERED")

    step(2, "Ingest: parse -> clean -> chunk -> embed -> store in MongoDB -> verify -> publish")
    res = pipeline.ingest_source(tenant, sid, spec, progress=lambda stage, pct: print(f"      .. {stage:<10} {pct:>3}%"))
    print(f"      documents={res.documents} chunks={res.chunks} knowledgeVersion={res.knowledge_version}")

    step(3, "Query the knowledge base (answer + citations)")
    r1 = pipeline.query(tenant, KNOWN_Q)
    show(r1)

    ok = r1.status == "answered" and bool(r1.citations)

    step(4, "Ask a question the knowledge base cannot answer (fallback + knowledge-gap event)")
    r2 = pipeline.query(tenant, UNKNOWN_Q)
    show(r2)
    ok &= r2.status == "insufficient_evidence" and r2.knowledgeGap.detected
    if backend_events is not None:
        print(f"      gap events received by (mock) backend: {len(backend_events.gaps)}")

    step(5, "Simulated administrator approves an answer -> embed, index, verify, publish")
    out = pipeline.index_approved_qa(tenant, ApprovedQAInput(
        approvalId="demo-approval-1", question="Who is the CEO of Acme?", answer=APPROVED, gapId=r2.knowledgeGap.gapId, approvedBy="demo-admin"))
    print(f"      action={out.action} knowledgeVersion={out.result.knowledge_version} gapResolved={out.gap_resolved}")

    step(6, "Repeat the earlier unanswered question against the newly published knowledge")
    r3 = pipeline.query(tenant, UNKNOWN_Q)
    show(r3)
    ok &= r3.status == "answered" and r3.knowledgeVersion > r2.knowledgeVersion
    step(7, "Result")
    print("RESULT:", "PASS" if ok else "FAIL")
    return ok
