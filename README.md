# RAGBOT_AI

Private Python AI microservice for the RAGBOT multi-tenant SaaS. It is called only by `RAGBOT_BE` (Express) using an internal service token; it is never exposed to browsers.

Planned service modes: `RAG_ONLY` and `AGENTIC_RAG`, sharing one ingestion/retrieval stack. **Phase 1** is the foundation; **Phase 2** (below) adds the standalone RAG system. The agentic runtime, user auth, billing and widgets are intentionally not implemented.

## Quick start (local)

Requires Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then fill INTERNAL_SERVICE_TOKEN etc.
python scripts/check_config.py
uvicorn app.main:app --reload --port 8000
```

Swagger: <http://localhost:8000/docs> (only when `APP_ENV` is `development` or `test`).

Celery worker (needs Redis):

```powershell
celery -A app.workers.celery_app.celery_app worker --loglevel=INFO --pool=solo   # --pool=solo on Windows
```

Docker (API + worker + Redis; MongoDB Atlas is external):

```powershell
docker compose up --build
```

Tests:

```powershell
pytest
```

## Phase 2 — standalone RAG (RAG_ONLY) and shared knowledge infrastructure

```
sources (website / sitemap / PDF / DOCX / TXT / raw text / approved Q&A)
  -> safe fetch (SSRF, robots, allowlist) -> parse -> clean -> tokenizer-aware chunk
  -> embed (all-MiniLM-L6-v2, 384-d) -> MongoDB `documents` + `chunks`
  -> verify -> publish knowledgeVersion
query -> embed -> Atlas $vectorSearch (+ optional Atlas Search) -> RRF -> dedupe -> (rerank)
      -> evidence check -> Gemini (grounded prompt) -> citation validation -> confidence
```

* **Versioning.** Every KB has a `knowledgeVersion`. New chunks are written with a version *higher* than the published one, so queries (`knowledgeVersion <= active`) cannot see them. After the chunks are counted and found through the vector index, the published pointer moves and only then are the replaced source's old rows deleted. A failure at any point leaves the previous version serving. The active version is `min(backend active-version, locally published)`.
* **Tenancy.** Retrieval builds its own filter *inside* `$vectorSearch` / `$search` (`workspaceId`, `knowledgeBaseId`, `embeddingModel`, `knowledgeVersion`), because the generic repository cannot wrap an aggregation stage. Knowledge is shared by the assistants of a knowledge base, so knowledge collections are scoped by workspace + knowledge base.
* **Evidence, not vibes.** An answer is only generated if at least one passage reaches `MIN_RELEVANCE_SCORE` cosine similarity. Otherwise (or if the model declines, or its answer carries no verifiable citation) the transparent fallback is returned and a knowledge-gap event is created. Provider/database/backend outages are errors (502/503), never gaps.
* **Confidence** is a deterministic weighted mean of retrieval similarity, citation coverage and groundedness (`heuristic_v1`, components returned). It is `null` for fallbacks. Citations are only passages that were retrieved *and* referenced; unknown `[n]` markers are stripped.
* **Learning loop.** gap event -> backend -> admin approves -> `POST /internal/knowledge/index-approved` -> embed + index + verify + publish. Only `APPROVED` is indexed; `REVOKED` removes; same `approvalId` replaces. The LLM is never trained.

### Configuration

Copy `.env.example` to `.env`. Minimum for the full real pipeline:

| Variable | Purpose |
|---|---|
| `MONGODB_URI`, `MONGODB_DB_NAME`, `MONGODB_VECTOR_INDEX` | Atlas cluster / db / vector index name |
| `GEMINI_API_KEY`, `LLM_MODEL` | answer generation |
| `INTERNAL_SERVICE_TOKEN` | shared secret with RAGBOT_BE (>= 32 chars in staging/prod) |
| `REDIS_URL`, `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` | queue |
| `S3_*` | uploaded files referenced by `storageKey` |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | blank = `sentence-transformers/all-MiniLM-L6-v2` / `384` |

Local development without the Express backend: `APP_ENV=development`, `KNOWLEDGE_VERSION_SOURCE=local`, and (only if Redis is not running) `DEV_SYNC_INGESTION=true`. Both options are **rejected at startup in staging/production**, and the service never falls back to inline ingestion by itself — if the broker is down, job submission returns `503`.

### Atlas Vector Search index

```powershell
python scripts/create_atlas_indexes.py --print-only      # JSON to paste into the Atlas UI (Search -> JSON editor, collection `chunks`)
python scripts/create_atlas_indexes.py --wait 180        # create regular indexes + vector index, wait until queryable
python scripts/create_atlas_indexes.py --lexical         # also the optional keyword index; then set LEXICAL_SEARCH_INDEX=ragbot_text_index
```

The vector index covers `chunks.embedding` (384 dims, cosine) with filter fields `workspaceId`, `knowledgeBaseId`, `knowledgeVersion`, `embeddingModel`. Changing the embedding model/dimension requires a new index and a re-index of every source.

### Running everything

```powershell
# 1. API (Swagger at /docs in development)
uvicorn app.main:app --reload --port 8000
# 2. Worker (needs Redis; --pool=solo on Windows)
celery -A app.workers.celery_app.celery_app worker --loglevel=INFO --pool=solo
# 3. or both + Redis
docker compose up --build
```

### Demonstrations

```powershell
python scripts/demo_rag_mock.py      # MOCKED: mongomock + scripted LLM. Proves logic, not Atlas/Gemini.
python scripts/demo_rag_real.py      # REAL: refuses to run without MONGODB_URI + GEMINI_API_KEY + LLM_MODEL
```

### Endpoints

All `/internal/*` routes need `X-Internal-Service-Token` plus `X-Workspace-Id`, `X-Assistant-Id`, `X-Knowledge-Base-Id`. Tenant ids may also appear in bodies but must equal the headers (else `400 tenant_scope_violation`).

| Route | Purpose |
|---|---|
| `GET /health`, `/health/live`, `/health/ready` | public probes |
| `POST /internal/ingestion/jobs` | submit ingestion (202; `200` on idempotent replay) |
| `GET /internal/ingestion/jobs/{jobId}` | status, progress, result |
| `POST /internal/rag/query` | grounded answer + citations (JSON) |
| `POST /internal/rag/retrieve` | evidence passages only |
| `POST /internal/rag/query/stream` | SSE: `meta`, `token`*, `final` (authoritative) or `error` |
| `POST /internal/knowledge/index-approved` | index / replace / revoke an approved answer |
| `POST /internal/knowledge/reindex` | re-embed (default) or re-fetch (`refetch: true`) a source |
| `DELETE /internal/knowledge/sources/{sourceId}` | delete a source and its chunks |

```powershell
$h = @{ "X-Internal-Service-Token"=$env:INTERNAL_SERVICE_TOKEN; "X-Workspace-Id"="ws_1"; "X-Assistant-Id"="as_1"; "X-Knowledge-Base-Id"="kb_1" }
# ingest a website page
Invoke-RestMethod -Method Post http://localhost:8000/internal/ingestion/jobs -Headers $h -ContentType application/json -Body (@{
  idempotencyKey="faq-2026-01"; spec=@{ sourceType="website_url"; url="https://example.com/faq"; allowedDomains=@("example.com") } } | ConvertTo-Json -Depth 5)
# ask
Invoke-RestMethod -Method Post http://localhost:8000/internal/rag/query -Headers $h -ContentType application/json -Body '{"question":"How long does shipping take?"}'
```

Source types: `website_url`, `website_crawl` (`maxPages`, `maxDepth`), `sitemap`, `file` (`storageKey` in S3 or inline `contentBase64`; pdf/docx/txt/md), `raw_text`, `approved_qa`.

Crawler safety: http(s) only, ports 80/443/8080/8443, no URL credentials, domain allowlist (`allowedDomains`, default = the start host, further limited by `CRAWL_ALLOWED_DOMAINS`), every DNS answer must be public, redirects followed manually and re-validated, response size/type caps, robots.txt (5xx = disallow) and crawl-delay honoured. *Residual risk:* DNS is resolved by the validator and again by the HTTP client (rebinding window) — also block private ranges at the network layer for crawler workers.

### Testing

```powershell
pytest                                   # everything; real-service tests skip with an explicit "UNVERIFIED" reason
pytest -rs tests/integration/test_real_services.py   # see which real checks were skipped and why
```

* `tests/unit`, `tests/integration/test_pipeline_flow.py|test_jobs.py|test_api.py` — **mocked** infrastructure (mongomock, in-memory cosine search, scripted LLM, MockTransport backend). They verify our logic and query *construction*; they do **not** prove Atlas Vector Search or Gemini behave.
* `tests/integration/test_real_services.py` — real MiniLM (runs if the model can load), Atlas (`MONGODB_URI` + `RAGBOT_TEST_ATLAS=1`), Redis, Gemini. Skipped when unavailable.

## Endpoints (foundation)

| Route | Auth | Purpose |
|---|---|---|
| `GET /health` | none | service info |
| `GET /health/live` | none | liveness |
| `GET /health/ready` | none | MongoDB / Redis / S3 readiness (503 if a configured dependency fails) |
| `/agent/status` (and legacy `/rag`, `/ingestion`, `/knowledge` `/status`) | internal token | Phase 1 scaffolds, `501` (hidden from Swagger) |

## Security model

* **Internal auth** — every non-health route requires `X-Internal-Service-Token` (constant-time compare). If `INTERNAL_SERVICE_TOKEN` is unset the service answers `503`; there is no "auth off" mode.
* **Fail closed** — `APP_ENV=staging|production` refuses to start unless Mongo, token (≥32 chars), LLM key/model, embedding model/dimension and S3 credentials are set. Production also pings Mongo and Redis at startup and disables Swagger.
* **Tenancy** — tenant ids (`workspaceId`, `assistantId`, `knowledgeBaseId`) arrive as `X-Workspace-Id`, `X-Assistant-Id`, `X-Knowledge-Base-Id` *after* auth. `TenantRepository` cannot be built without them, ANDs the tenant filter onto every query, stamps inserts, and forbids updating tenant fields. Object-storage keys are tenant-prefixed.
* Secrets are `SecretStr`, redacted from logs and never in `repr`.

## Layout

```
app/
  main.py                 app factory, lifespan, request-id middleware
  api/                    health (live) + rag/agent/ingestion/knowledge (scaffold)
  config/                 settings, database (Mongo), redis, llm_config (provider interface)
  dependencies/auth.py    internal service auth + tenant context
  repositories/base.py    TenantRepository
  schemas/                tenant context, common responses
  services/               object storage (S3), backend client
  utils/                  JSON logging, exception handlers
  workers/celery_app.py   Celery
  rag/ agentic/ learning/ scaffolding for later phases
tests/                    unit, integration (mock backend), security, evaluation (empty)
```
