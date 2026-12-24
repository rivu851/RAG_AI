"""REAL-SERVICE DEMONSTRATION — requires configured infrastructure, otherwise it refuses to run.

Needs in .env (or the environment):
  MONGODB_URI            Atlas cluster, with the vector index created:  python scripts/create_atlas_indexes.py --wait 180
  GEMINI_API_KEY, LLM_MODEL
  (embeddings run locally: sentence-transformers/all-MiniLM-L6-v2, 384-d, downloaded on first use)
The RAGBOT_BE contract is the *mocked* backend transport (the Express backend does not exist yet).

    python scripts/demo_rag_real.py                      # ingests scripts/sample_docs/acme_faq.md
    python scripts/demo_rag_real.py --url https://example.com/faq   # ingest a website page instead
    python scripts/demo_rag_real.py --keep               # do not delete the demo tenant's data afterwards
"""

import argparse
import base64
import sys
import uuid
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from _demo_flow import run_flow  # noqa: E402
from app.config.database import MongoManager  # noqa: E402
from app.config.settings import Settings  # noqa: E402
from app.schemas.knowledge import IngestionSpec  # noqa: E402
from app.schemas.tenant import TenantContext  # noqa: E402
from app.services.backend_client import BackendClient  # noqa: E402
from app.services.pipeline_factory import build_pipeline  # noqa: E402
from tests.fixtures.support import MockBackend  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    s = Settings()
    missing = [n for n, v in {"MONGODB_URI": s.mongodb_uri, "GEMINI_API_KEY": s.gemini_api_key, "LLM_MODEL": s.llm_model}.items() if not v]
    if missing:
        print(f"REFUSING TO RUN: real infrastructure not configured, missing {missing}.\nUse scripts/demo_rag_mock.py for the mocked demonstration.")
        return 2
    if s.app_env not in ("development", "test"):
        print("REFUSING TO RUN: the demo writes test data and uses the local knowledge-version source; use APP_ENV=development.")
        return 2
    s = s.model_copy(update={"knowledge_version_source": "local", "dev_sync_ingestion": True})

    mongo = MongoManager(s)
    mongo.ping()
    print(f"connected to MongoDB ({s.mongodb_db_name}); embedding={s.embedding_model_name} ({s.embedding_dim}d); llm={s.llm_model}")
    backend = MockBackend(token=(s.internal_service_token.get_secret_value() if s.internal_service_token else "x"))
    pipeline = build_pipeline(s, mongo=mongo, backend=BackendClient(s, transport=backend.transport()))
    tenant = TenantContext(workspaceId=f"demo-{uuid.uuid4().hex[:8]}", assistantId="demo-assistant", knowledgeBaseId="demo-kb")
    print("demo tenant:", tenant.as_filter())

    if args.url:
        host = urlsplit(args.url).hostname
        spec = IngestionSpec(sourceType="website_url", url=args.url, allowedDomains=[host])
    else:
        data = (ROOT / "scripts" / "sample_docs" / "acme_faq.md").read_bytes()
        spec = IngestionSpec(sourceType="file", file={"filename": "acme_faq.md", "contentBase64": base64.b64encode(data).decode()})
    try:
        return 0 if run_flow(pipeline, tenant, spec, backend) else 1
    finally:
        if not args.keep:
            for coll in ("chunks", "documents", "sources", "knowledge_state", "knowledge_gaps", "ingestion_jobs"):
                mongo.db[coll].delete_many({"workspaceId": tenant.workspace_id})
            print("demo data deleted")
        mongo.close()


if __name__ == "__main__":
    raise SystemExit(main())
