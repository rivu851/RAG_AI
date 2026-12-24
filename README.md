# RAGBOT_AI

Private Python AI microservice for the RAGBOT multi-tenant SaaS. It is called only by `RAGBOT_BE` (Express) using an internal service token; it is never exposed to browsers.

Planned service modes: `RAG_ONLY` and `AGENTIC_RAG`, sharing one ingestion/retrieval stack. **This repository is the foundation only** — the RAG pipeline, agentic runtime, auth, billing and widget features are intentionally not implemented. Routers other than `/health*` return `501` behind internal auth.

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

## Endpoints

| Route | Auth | Purpose |
|---|---|---|
| `GET /health` | none | service info |
| `GET /health/live` | none | liveness |
| `GET /health/ready` | none | MongoDB / Redis / S3 readiness (503 if a configured dependency fails) |
| `/rag`, `/agent`, `/ingestion`, `/knowledge` `/status` | internal token | scaffolds, `501` |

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
