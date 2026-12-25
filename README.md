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

* **Versioning.** Every KB has a `knowledgeVersion`. New chunks are written with a version *higher* than the published one, so queries (`knowledgeVersion <= active`) cannot see them. After the chunks are counted and found through the vector index, the published pointer moves A failure at any point leaves the previous version serving. Replaced rows are kept (marked `retiredVersion`) while the backend's active version or a pinned agent run may still need them, and purged by a later indexing job after `SUPERSEDED_RETENTION_SECONDS` (default 1 day). One job at a time publishes per knowledge base. Deleting a source or revoking an answer removes it immediately. The active version is `min(backend active-version, locally published)`.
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

The vector index covers `chunks.embedding` (384 dims, cosine) with filter fields `workspaceId`, `knowledgeBaseId`, `knowledgeVersion`, `retiredVersion`, `embeddingModel`. Changing the embedding model/dimension requires a new index and a re-index of every source.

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

Source types: `website_url`, `website_crawl` (`maxPages`, `maxDepth`), `sitemap`, `file` (`storageKey` in S3 or inline `contentBase64`; pdf/docx/txt/md; a `storageKey` of the backend form `tenants/<workspaceId>/knowledge/...` is read as given when the workspace is the caller's, any other name is relative to the tenant prefix), `raw_text`, `approved_qa`.

Crawler safety: http(s) only, ports 80/443/8080/8443, no URL credentials, domain allowlist (`allowedDomains`, default = the start host, further limited by `CRAWL_ALLOWED_DOMAINS`), every DNS answer must be public, redirects followed manually and re-validated, response size/type caps, robots.txt (5xx = disallow) and crawl-delay honoured. Connections are pinned to the validated IP (`PinnedIPTransport`); still block private ranges at the network layer for crawler workers.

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

---

## Phase 3 — Agentic AI (`AGENTIC_RAG`) on the shared knowledge infrastructure

`RAG_ONLY` is unchanged (the original 225 tests still pass). `AGENTIC_RAG` adds an **Agent Factory** that turns a business description into a validated, typed **workflow spec**, and one **common LangGraph runtime** that executes any such spec. There is no per-customer or generated code.

> **Verification status.** Everything below is verified with **mocks only** (mongomock, scripted LLM, mock backend, mock CRM/email/REST). Real Gemini, Atlas Vector Search, a real MongoDB checkpointer, Redis/Celery and real business integrations are **UNVERIFIED** (the live tests skip with an explicit reason). Container/Kubernetes isolation is **not implemented or verified**; `IsolatedWorkerPlanner` only produces a plan.

### Architecture

```
app/agentic/
  factory/     requirement_analyzer -> clarification -> tool_selector (+resolve_knowledge_base) -> workflow_generator
               -> spec_generator -> agent_validator -> agent_builder           (deterministic composer; LLM proposals must pass the validator)
  graphs/      state.py (typed AgentState) · conditions.py (restricted predicates) · graph_builder.py (JSON -> StateGraph)
               graph_executor.py (run/resume/stream) · nodes/{catalog,impl}.py (16 trusted node implementations)
  tools/       tool_registry · tool_executor · crm/email/api adapters · rag_tool (read-only, reuses RagPipeline) · demo_tools
  memory/      checkpoint_store (MongoDB checkpointer) · conversation_memory · summarizer
  runtime/     execution_limits · approval_manager · deployment_manager · context
  guardrails/  input_guard · output_guard · permission_guard · tool_guard
  agent_pipeline.py   the facade used by the API
```

**Factory sequence:** analyze_requirements → request_clarification → resolve_knowledge_base → select_tools → generate_agent_workflow → generate_agent_spec → validate_agent → build_agent → test_agent → prepare_deployment. Lifecycle `DRAFT → VALIDATED → BUILT → TESTED → PUBLISHED`; **the backend owns publication** (`deployments`). The AI service only runs specs reachable through an ACTIVE deployment pointing at a `PUBLISHED` spec whose hash matches.

### Workflow schema (typed JSON, never code)

`AgentSpecification.workflow` is a `WorkflowDefinition`: `entryPoint`, `nodes[]` (`id`, `type`, whitelisted `config`), `edges[]` (`source`, `target`, optional `condition`), `intents`, `slots`, `approvalGates`, `policy`, optional `subgraphs`. Node types: input_validation, intent_classifier, slot_collection, rag, tool, approval, human_escalation, response, output_validation, error_handler, terminal, subgraph, …

Conditions are `{all|any: [{field, op, value}]}`. `field` must match a whitelist of state paths (`intent`, `rag.sufficient`, `tool.<node>.<field>`, `approval.status`, `slots.<name>`, `guard.blocked`, …); `op` is one of `eq, neq, in, not_in, gt, gte, lt, lte, exists, not_exists, contains, truthy, falsy`. Unknown fields, extra keys (`code`, `eval`, …) and unknown tools are rejected by validation (HTTP 422 / `valid:false`). The builder compiles to a LangGraph `StateGraph` using only trusted node factories — no `eval`/`exec`.

### Runtime guarantees

* **Typed state + persistent checkpoints** (`agent_checkpoints`, thread id `workspace:assistant:conversation:run`; TTL retention).
* **Pinning:** the run stores `specSnapshot`, `specHash` and `knowledgeVersion`; resume uses the snapshot (hash verified), and RAG calls use `min(pinned, published)` version.
* **Bounded:** steps, tool calls, active wall-clock time, retries, tokens, per-workspace concurrency; Settings ceilings clamp spec values.
* **Tool execution order:** allowlist → registry (workspace-scoped) → enabled → scopes → input JSON-schema → approval proof → credentials → durable idempotency record → adapter (timeout, bounded retry) → output schema + secret scrubbing. Non-idempotent side effects are never blindly retried (`outcome_uncertain`).
* **Approvals (LangGraph `interrupt`/resume):** the run pauses with `APPROVAL_REQUIRED`; the backend owns the decision. On resume the authoritative record is re-fetched and must match approvalId, run, tool, **action hash** (binds the exact arguments), status, expiry, a reviewer, no self-approval, and no replay. Cancelling a paused run revokes the approval and deletes the checkpoint.
* **Learning loop:** a RAG miss inside an agent reports a knowledge gap (reused event). Tool/API failures, missing permissions, denied approvals and provider outages are **not** gaps. Agent answers are never auto-approved or indexed.
* No hidden reasoning is returned: only response text, citations and structured trace events.

### Tool registration

Tools live in the backend-owned `tools` collection (and platform tools such as `rag_search`). Fields: `toolId, workspaceId, name, description, adapterType (crm|email|rest_api|rag), inputSchema, outputSchema, requiredScopes, credentialRef, riskLevel, requiresApproval, timeoutSeconds, retryPolicy, enabled`. Credentials are *references* resolved at call time and never enter prompts, events or traces. Validate with `POST /internal/tools/validate`. Mock adapters exist for CRM, email and REST and are only installable in development/test. Real CRM/email fail closed without a provider; real side effects need `AGENT_ALLOW_REAL_SIDE_EFFECTS=true`. REST tools: https only, host allowlist, no redirects, 256 KB cap, DNS-pinned connections.

### Creating an agent (mocked demo)

```powershell
.venv\Scripts\python.exe scripts\demo_agent_factory.py     # Support, Order Tracking, Lead Generation via the factory
.venv\Scripts\python.exe scripts\demo_agent_runtime.py     # RAG + escalation + event stream on the common runtime
.venv\Scripts\python.exe scripts\demo_agent_approval.py    # pause -> approve -> resume; replay and denial do nothing
```

Over HTTP: `POST /internal/agents/analyze` → (`/clarify` while `CLARIFICATION_REQUIRED`) → `/generate` → `/validate` → `/test` → hand the TESTED spec to the backend to publish → `/run`.

### Internal API (`docs/openapi-internal.json`, regenerate with `python scripts/export_openapi.py`)

Same headers as RAG (`X-Internal-Service-Token`, `X-Workspace-Id`, `X-Assistant-Id`, `X-Knowledge-Base-Id`); body tenant ids must match (`400 tenant_scope_violation`); AGENTIC_RAG entitlement is checked with the backend (`403`).

| Endpoint | Purpose |
|---|---|
| `POST /internal/agents/analyze` · `/clarify` · `/generate` · `/validate` · `/build` · `/test` · `/prepare-deployment` | Agent Factory |
| `POST /internal/agents/run` · `/run/stream` (SSE) | run the published agent |
| `GET /internal/agents/runs/{runId}` · `POST .../resume` · `POST .../cancel` | status, approval resume (or `recover:true` for a stale RUNNING run), cancel |
| `GET /internal/tools` · `POST /internal/tools/validate` | tool registry |

SSE events: `run_started, node_started, retrieval_completed, tool_started, tool_completed, approval_required, response_delta, run_completed, run_failed, run_cancelled` (plus `approval_resolved`, `run_resumed`, `escalated`).

### Backend contracts (RAGBOT_BE must provide)

`GET /internal/ai/workspaces/{ws}/entitlements` · `POST /internal/ai/approvals` · `GET /internal/ai/approvals/{id}` · `POST /internal/ai/approvals/{id}/revoke` · `POST /internal/ai/escalations` · `POST /internal/ai/agent-runs/{runId}/status` (plus the Phase 2 knowledge-version and gap endpoints). Backend-owned collections: `agent_specs`, `tools`, `deployments`, `action_approvals`. AI-owned: `agent_runs`, `agent_checkpoints`, `tool_execution_records`. Run `python scripts/create_agent_indexes.py` once per environment (the unique indexes on `tool_execution_records` are what make side-effect de-duplication durable; the service also ensures them on startup).

### Deployment requirements and security limitations

* **Network egress must be restricted at the network level** (security groups / firewall / Kubernetes NetworkPolicy): allow only MongoDB, Redis, S3, the Gemini API, the backend, and explicitly approved business API hosts; deny link-local/metadata (169.254.0.0/16), RFC1918 and loopback ranges. Application-level checks (URL validation, allowlists, `PinnedIPTransport` which connects to the validated IP to close the DNS-rebinding window) are defence in depth, **not a substitute**, and are unverified against real networks.
* Tool timeouts: REST adapters enforce socket-level deadlines (cancellable); blocking adapters may opt into killable child processes; any other in-process call **cannot be cancelled** (the thread is abandoned, bounded, and a timed-out side effect is recorded `UNCERTAIN`, never auto-retried). Per-workspace concurrency uses atomic leases. The SMTP provider and real CRM adapter are not implemented/verified. Worker isolation is plan-only. The mongomock-based checkpoint tests do not prove behaviour on real MongoDB (live test provided, UNVERIFIED).
* Production refuses: `AGENT_CHECKPOINTER=memory`, `AGENT_ENTITLEMENT_SOURCE=allow_all`, `AGENT_LOCAL_DEPLOYMENT_RUNTIME=true`.

### Tests

```powershell
.venv\Scripts\python.exe -m pytest -q                                   # everything (live tests skip as UNVERIFIED)
.venv\Scripts\python.exe -m pytest tests/unit tests/integration/test_agent_runtime.py tests/integration/test_agent_approvals.py tests/integration/test_agent_api.py tests/security/test_agent_security.py tests/evaluation -q
.venv\Scripts\python.exe -m pytest -rs tests/integration/test_agent_real_services.py   # shows what is UNVERIFIED and why
```


### Hardening pass

Integration contract for the Express backend: [`docs/BACKEND_INTEGRATION.md`](docs/BACKEND_INTEGRATION.md). Verification status per feature (implemented / mock-tested / live-tested / unverified): [`docs/PRODUCTION_READINESS.md`](docs/PRODUCTION_READINESS.md). `docs/openapi-internal.json` is checked against the live app by `tests/unit/test_openapi_contract.py`.
