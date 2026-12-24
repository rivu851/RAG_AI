"""MOCKED DEMONSTRATION — no MongoDB Atlas, no Gemini, no network.

Uses mongomock, an in-memory cosine searcher, a deterministic hashing embedder and a scripted LLM.
It shows the pipeline logic end to end but proves NOTHING about Atlas, Gemini or real embeddings.
For the real thing use scripts/demo_rag_real.py.

    python scripts/demo_rag_mock.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from _demo_flow import run_flow  # noqa: E402
from app.schemas.knowledge import IngestionSpec  # noqa: E402
from tests.fixtures.support import TENANT, ScriptedLLM, build_env, first_passage_answer  # noqa: E402

print("=" * 78)
print("MOCKED DEMONSTRATION: mongomock + in-memory vector search + scripted LLM + hashing embedder")
print("NOT evidence that Atlas Vector Search, Gemini or MiniLM work. See demo_rag_real.py.")
print("=" * 78)

env = build_env(llm=ScriptedLLM(first_passage_answer))
text = (ROOT / "scripts" / "sample_docs" / "acme_faq.md").read_text(encoding="utf-8")
spec = IngestionSpec(sourceType="file", file={"filename": "acme_faq.md", "contentBase64": __import__("base64").b64encode(text.encode()).decode()})
raise SystemExit(0 if run_flow(env.pipeline, TENANT, spec, env.backend) else 1)
