# RAGBOT_AI ⇄ RAGBOT_BE integration contract

Audience: the team building the Express backend (RAGBOT_BE). This document describes what the AI service **exposes**, what it **calls on the backend**, and which MongoDB collections each side owns.

> **Status of this contract.** The AI side is implemented and tested against a **mock backend** (`tests/fixtures/agent_support.py::AgentBackend`). The Express side does not exist yet, so every "Required Express callback" below is a *specification the AI service already calls*, not something verified against a real backend. Machine-readable schemas for the AI-side endpoints: [`openapi-internal.json`](openapi-internal.json) (checked against the live app by `tests/unit/test_openapi_contract.py`; regenerate with `python scripts/export_openapi.py`). Verification levels per feature: [`PRODUCTION_READINESS.md`](PRODUCTION_READINESS.md).

---

## 1. Authentication and tenant headers (every `/internal/**` call, both directions)

| Header | Meaning |
|---|---|
| `X-Internal-Service-Token` | Shared secret (`INTERNAL_SERVICE_TOKEN`, ≥ 32 chars in staging/production). Constant-time compared. Missing/wrong → `401 unauthenticated`. Unset on the AI side → `503` (there is no "auth off" mode). |
| `X-Workspace-Id` | Tenant workspace. |
| `X-Assistant-Id` | Assistant within the workspace. |
| `X-Knowledge-Base-Id` | Knowledge base of the assistant. |

* Missing tenant headers → `422`.
* Request bodies **may** repeat `workspaceId` / `assistantId` / `knowledgeBaseId`; any mismatch with the headers → `400 tenant_scope_violation`. The headers are authoritative; the backend must derive them from its own authenticated session, never from client input.
* `/health`, `/health/live`, `/health/ready` need no token.
* The AI service trusts the backend to have authenticated the end user and authorised the workspace; it re-checks only what the contracts below say (entitlement, approvals).

### Error envelope

```json
{"error": {"code": "limit_exceeded", "message": "Too many concurrent agent runs for this workspace", "requestId": "c4add55c…", "details": {"limit": "maxConcurrentRuns"}}}
```
`X-Request-Id` is echoed on every response; log it on your side.

---

## 2. AI service endpoints

All paths below are under the AI base URL. Bodies are JSON (`Content-Type: application/json`).

### 2.1 RAG (`RAG_ONLY` and the shared knowledge layer)

| Endpoint | Request → Response | Notes |
|---|---|---|
| `POST /internal/rag/query` | `RagQueryRequest {question, history[], topK?, mode?, minScore?}` → `RagQueryResponse {answer, status, citations[], confidence, evidence, knowledgeGap, knowledgeVersion, latencyMs, tokenUsage}` | `status` ∈ `answered`, `insufficient_evidence` (the latter carries the fallback message and may raise a knowledge gap). |
| `POST /internal/rag/query/stream` | same request → `text/event-stream` | events: `meta` (knowledgeVersion, evidence), `token` (`text`), `final` (full `RagQueryResponse`), `error` (`code`, `message`). Same frame format as §3. |
| `POST /internal/rag/retrieve` | `RetrieveRequest {query, topK?, mode?, minScore?}` → passages + scores | no generation. |
| `POST /internal/ingestion/jobs` | `IngestionJobRequest {spec, sourceId?, idempotencyKey?, force?}` → `202 IngestionJobResponse` | `idempotencyKey` makes retries safe (`idempotentReplay: true`). |
| `GET /internal/ingestion/jobs/{jobId}` | → `IngestionJobResponse {status: QUEUED\|RUNNING\|RETRYING\|SUCCEEDED\|FAILED, progress, error}` | poll, or wait for the job-status callback (§4). |
| `POST /internal/knowledge/index-approved` | `{qa: ApprovedQAInput}` → `{action, sourceId, knowledgeVersion, gapResolved}` | human-approved answers only. |
| `POST /internal/knowledge/reindex` | `{sourceId, refetch?, idempotencyKey?}` → `202 IngestionJobResponse` | |
| `DELETE /internal/knowledge/sources/{sourceId}` | → `{…}` | removes chunks, bumps version. |

### 2.2 Agent Factory (`AGENTIC_RAG`)

| Endpoint | Request → Response |
|---|---|
| `POST /internal/agents/analyze` | `{description}` → `AnalysisResult {status: READY\|CLARIFICATION_REQUIRED, requirements, clarification?{questions[]}}` |
| `POST /internal/agents/clarify` | `{requirements, answers[{questionId, answer}], round}` → `AnalysisResult` |
| `POST /internal/agents/generate` | `{requirements, round?, version?, useLlmWorkflow?, workflow?}` → `GenerateResult {status: READY\|CLARIFICATION_REQUIRED\|DEPENDENCY_NOT_READY\|VALIDATION_FAILED, spec?, validation?, tools[], knowledge?, warnings[]}` (spec status `VALIDATED`) |
| `POST /internal/agents/validate` | `{spec}` → `{spec, validation:{valid, errors[{code,message,path}], warnings[]}}` |
| `POST /internal/agents/build` | `{spec}` → `{status: "BUILT", spec, …}` (compiles to LangGraph in-memory; nothing persisted) |
| `POST /internal/agents/test` | `{spec, cases[AgentTestCase]}` → `TestReport {passed, status: TESTED\|BUILT, results[], spec, specHash}` (sandbox: mock/dry-run tools, local approvals, no gaps/escalations/backend approvals) |
| `POST /internal/agents/prepare-deployment` | `{spec}` (must be `TESTED`, hash unchanged) → `{specHash, plan, note}` — **configuration only; nothing is deployed** |

### 2.3 Agent runtime

| Endpoint | Request → Response |
|---|---|
| `POST /internal/agents/run` | `RunRequest {conversationId, messages[{role: user\|assistant, content}], requestedBy?, version?}` → `RunResult` |
| `POST /internal/agents/run/stream` | same → `text/event-stream` (§3) |
| `GET /internal/agents/runs/{runId}?afterSeq=n` | → `RunResult` (events after `seq`) |
| `POST /internal/agents/runs/{runId}/resume` | `ResumeRequest {approvalId, decision, reviewedBy?, stream?}` or `{recover: true}` → `RunResult` (or SSE if `stream: true`) |
| `POST /internal/agents/runs/{runId}/cancel` | → `RunResult` |

`RunResult`: `{runId, status: RUNNING\|APPROVAL_REQUIRED\|COMPLETED\|FAILED\|CANCELLED, response?, citations[], needsInput, escalated, intent?, pendingApproval?{approvalId,nodeId,toolId,expiresAt,summary,reason}, usage, stepCount, toolCallCount, knowledgeVersion, agentVersion, errorCode?, sandbox, events[]}`.

* `needsInput: true` means the agent asked the user a question (slot collection); the next user message is a **new** `/run` call with the full message history (the runtime is stateless between turns except for approvals).
* `runId` is a 24-hex string; anything else → `404/422`. Runs of other tenants → `404` (never `403`, to avoid confirming existence).
* Runs execute only the **active published** version (`version` may be given as an assertion; a mismatch → `404`). There is no way to run a DRAFT/VALIDATED/TESTED spec through `/run`; use `/test` (sandbox).

### 2.4 Tools

| Endpoint | Purpose |
|---|---|
| `GET /internal/tools` | tools visible to the workspace (platform tools + the workspace's `tools` documents). Returns `credentialRef` (a reference), never secret material. |
| `POST /internal/tools/validate` | `{tool, sampleArguments?}` → `{valid, problems[]}` (https-only REST, no embedded credentials, approval required for side-effecting high-risk tools, workspace match, argument schema check). |

---

## 3. SSE format

`Content-Type: text/event-stream`; each frame:

```
event: <type>
data: {"seq": 7, "type": "<type>", "runId": "…", …fields}

```
`seq` is the persisted event sequence (`null` for `response_delta`, which is not persisted). Streams end after a terminal event or `approval_required`.

| Event | Fields |
|---|---|
| `run_started` | `agentVersion, knowledgeVersion, sandbox` |
| `run_resumed` | `mode: resume\|recover` |
| `node_started` | `nodeId, nodeType` |
| `node_failed` | `nodeId, code` |
| `retrieval_completed` | `nodeId, status, sufficient, citations, knowledgeVersion, gapDetected` |
| `tool_started` | `nodeId, toolId, operation` |
| `tool_completed` | `nodeId, toolId, replayed, dryRun, attempts, resultFields[]` — **field names only, never values** |
| `approval_required` | `nodeId, approvalId, toolId, expiresAt, summary{tool, operation, arguments(redacted)}` |
| `approval_resolved` | `nodeId, status, reason?, reviewedBy?` |
| `escalated` | `reason, notified` |
| `response_delta` | `text` (chunks of the already validated final response) |
| `run_completed` | `needsInput, escalated` |
| `run_failed` | `code, message?, node?, limit?` |
| `run_cancelled` | – |

Errors **before** the stream starts (auth, entitlement, validation, `429`) are normal HTTP errors; errors after it starts arrive as `run_failed`.

---

## 4. Callbacks the AI service makes to Express (**required**)

All carry `X-Internal-Service-Token` + the three tenant headers (except job status, which carries only the token). Base URL: `BACKEND_BASE_URL`.

| Endpoint | Body | Response | AI behaviour on failure |
|---|---|---|---|
| `GET /internal/ai/workspaces/{ws}/entitlements` | – | `{"serviceMode": "RAG_ONLY"\|"AGENTIC_RAG", "enabled": true}` | **Fail closed**: `503` to the caller; AGENTIC_RAG needs `serviceMode == AGENTIC_RAG` and `enabled` → else `403 entitlement_required`. Checked on **every** factory/run/resume call (not cached). |
| `GET /internal/ai/knowledge-bases/{kbId}/active-version` | – | `{"activeVersion": int}` | RAG/agent calls fail with 503 (no silent fallback). |
| `POST /internal/ai/approvals` | `{agentRunId, toolId, nodeId, actionHash, summary, reason, requestedBy, expiresAt}` | `{"approvalId": str, "expiresAt": iso8601}` | run fails `503` (no approval ⇒ no action). |
| `GET /internal/ai/approvals/{approvalId}` | – | `{approvalId, status: PENDING\|APPROVED\|DENIED\|EXPIRED\|REVOKED, actionHash, agentRunId, toolId, reviewedBy, requestedBy, expiresAt}` | resume fails `503`; **no execution**. |
| `POST /internal/ai/approvals/{approvalId}/revoke` | `{}` | `{"ok": true}` | best effort (a cancelled run can no longer execute regardless). |
| `POST /internal/ai/escalations` | `{agentRunId, conversationId, reason, intent, question}` | `{"ok": true}` | logged, run continues (user still gets the hand-off message). |
| `POST /internal/ai/agent-runs/{runId}/status` | `{"status": "APPROVAL_REQUIRED"\|"COMPLETED"\|"FAILED"\|"CANCELLED"}` | `{"ok": true}` | logged, **not retried**; poll `GET /runs/{id}`. |
| `POST /internal/ai/knowledge-gaps` | `{eventType: "KNOWLEDGE_GAP_DETECTED", gapId, workspaceId, assistantId, knowledgeBaseId, question, occurrences, reason, evidence{bestScore,threshold,retrieved}, knowledgeVersion}` | `{"ok": true}` | logged, not retried. Sent at occurrence milestones; **never** for tool/API failures, missing permissions, denied approvals or provider outages, and agent answers are never auto-approved or indexed. |
| `POST /internal/ai/knowledge-published` | `{event, sourceId, knowledgeVersion}` | `{"ok": true}` | logged; the backend can re-poll its own state. |
| `POST /internal/ai/jobs/{jobId}/status` | `{status, detail}` | `{"ok": true}` | logged, not retried; poll the job endpoint. |

Callbacks are **at-most-once, best-effort** except entitlements/approvals (fail-closed). The backend must be idempotent on `(agentRunId, status)` and `gapId`.

---

## 5. Contracts

### 5.1 Tenant authorization

1. The backend authenticates the end user, resolves workspace/assistant/KB, and sends the three headers. It must never forward client-supplied tenant ids.
2. The AI service scopes **every** Mongo query by workspace + assistant + KB (`TenantRepository`); runs, checkpoints (`thread_id = workspace:assistant:conversation:run`), execution records, leases and tool lookups cannot cross tenants. Wrong-tenant access answers `404`.
3. AGENTIC_RAG access is decided by the backend entitlement endpoint on every call.

### 5.2 Agent publication (backend owns it)

1. Factory: `analyze → clarify* → generate → validate → test` produce a `TESTED` `AgentSpecification` (with `specHash = sha256(canonical JSON excluding status/specHash)`).
2. The backend stores that exact JSON in `agent_specs` with `status: "PUBLISHED"`, `specHash` preserved, `workspaceId`/`assistantId` as strings, `version` unique per assistant (unique index `workspaceId+assistantId+version`). **Any edit after testing changes the hash and the AI service refuses to run it** (`409`).
3. The backend then creates the deployment: `deployments {workspaceId, assistantId, agentSpecId (ObjectId of the spec), version, runtimeId, status: "ACTIVE", createdAt}` and sets the previous ACTIVE deployment of that assistant to `SUPERSEDED`. Rollback = a new ACTIVE deployment pointing at an older PUBLISHED spec; disable = `status: "DISABLED"`.
4. `/run` resolves: ACTIVE deployment (workspace+assistant) → its `agentSpecId` → spec must be `PUBLISHED` and hash-valid. Nothing else can run. In-flight runs keep their **pinned snapshot** (`specSnapshot` + `specHash` in `agent_runs`) across approval resume, regardless of later publications.
5. `POST /prepare-deployment` returns configuration for the chosen runtime; production isolation (`isolated_worker`) is **plan-only** and not applied by this repository.

### 5.3 Knowledge version publication

* The backend owns the *active knowledge version* per KB and serves it at `GET …/active-version`.
* Ingestion/indexing in the AI service writes chunks tagged with a version; retrieval only returns chunks with `version ≤ effective`. After indexing, the AI posts `knowledge-published` and the backend decides when to advance `activeVersion`.
* Each agent run reads the active version **once at start** and stores it (`knowledgeVersion`); resume reuses it, so a run (including one that waited days for approval) never sees knowledge newer than its pin (effective = `min(pinned, active)`).

### 5.4 Human approval and resume

1. Runtime reaches a gated/`requiresApproval` tool → computes `actionHash = sha256(workspace, run, node, tool+operation, canonical args)` → `POST /internal/ai/approvals` → run status `APPROVAL_REQUIRED`, checkpoint saved, `approval_required` event.
2. The backend shows `summary` to a reviewer, records the decision **in `action_approvals`** (`status`, `reviewedBy`, `reviewedAt`) and keeps `actionHash`, `agentRunId`, `toolId`, `requestedBy`, `expiresAt` unchanged.
3. The backend calls `POST /internal/agents/runs/{runId}/resume` with `{approvalId, decision, reviewedBy}`. These body fields are **hints**: the AI service re-fetches the authoritative record via `GET /internal/ai/approvals/{id}` and executes only if **all** hold: `status == APPROVED`, not expired, `agentRunId`/`toolId`/`actionHash` match the action about to run, `reviewedBy` present and (when the spec forbids self-approval, the default) different from the `requestedBy` the backend passed on the original `/run` call, approval not already consumed. Otherwise the action is skipped and the run completes with a "not approved" response (never a knowledge gap).
4. Resume is atomic (`APPROVAL_REQUIRED → RUNNING`): duplicate/concurrent resumes get `409`; a replay after completion gets `409`. It re-checks entitlement, acquires a concurrency slot (`429` leaves the run paused), and re-authorizes the tool (enabled, scopes, credentials) immediately before execution.
5. `POST …/cancel` on a paused run revokes the approval (callback) and deletes its checkpoints.
6. Stale `RUNNING` runs (worker crash): `POST …/resume {"recover": true}` after `AGENT_STALE_RUN_SECONDS`; execution continues from the last checkpoint; side effects are deduplicated by the durable idempotency record.

### 5.5 Concurrency, timeouts, uncertain outcomes (behavioural contract)

* Per-workspace concurrency is enforced with atomic **leases** (`agent_concurrency_leases`): `429 limit_exceeded` when all slots are held. Leases expire (TTL ≥ tool-timeout ceiling + 60 s) and are renewed at every node; a run whose lease was taken over fails with `lease_lost`.
* A side-effecting tool call that times out or ends ambiguously, and cannot be confirmed, is recorded **`UNCERTAIN`** in `tool_execution_records`, is **never retried automatically**, and the run fails with `errorCode: "outcome_uncertain"`. The backend/operator must reconcile with the external system. Only tools whose provider honours our `Idempotency-Key` (`supportsIdempotencyKey: true`) are resent, with the same key.

---

## 6. MongoDB collections

Same database (`MONGODB_DB_NAME`). Every document has `workspaceId` (+ `assistantId`, `knowledgeBaseId` where applicable) and all AI reads/writes are filtered by them.

### Backend-owned (AI service **reads only**, except local-dev runtime flag)

| Collection | Content / required fields | AI access |
|---|---|---|
| `agent_specs` | full `AgentSpecification` + `status`, `specHash`, `version`, `workspaceId`, `assistantId`, `createdAt` | read via ACTIVE deployment only |
| `deployments` | `workspaceId, assistantId, agentSpecId, version, runtimeId, status (ACTIVE\|SUPERSEDED\|DISABLED), createdAt` | read |
| `tools` | `ToolDefinition` documents: `toolId, workspaceId, name, description, adapterType (rag\|crm\|email\|rest_api), operation, inputSchema, outputSchema, requiredScopes, credentialRef, riskLevel, requiresApproval, sideEffects, supportsIdempotencyKey, timeoutSeconds, retryPolicy, enabled, config` | read on **every** call (no cache) |
| `action_approvals` | `approvalId, agentRunId, toolId, actionHash, status, reviewedBy, requestedBy, expiresAt, summary` | the AI only talks to it through the callbacks of §4 |

(Local development only: `AGENT_LOCAL_DEPLOYMENT_RUNTIME=true` lets the AI service write `agent_specs`/`deployments` for demos. Rejected in staging/production.)

### AI-owned (the backend may read for support/monitoring, must not write)

| Collection | Content | Notes |
|---|---|---|
| `agent_runs` | run state, `specSnapshot`, `specHash`, `knowledgeVersion`, counters, `events` (last 300), `pendingApproval` | TTL index 90 d on `updatedAt` |
| `agent_checkpoints` / checkpoint writes | LangGraph state per `thread_id` | contains **customer messages/slot values** (no credentials); TTL `AGENT_CHECKPOINT_RETENTION_DAYS` |
| `tool_execution_records` | `idempotencyKey, agentRunId, nodeId, toolId, actionHash, approvalId?, status (STARTED\|COMPLETED\|FAILED\|UNCERTAIN), attempts, args (redacted), result` | unique `(workspaceId, idempotencyKey)` and partial-unique `(workspaceId, approvalId)` |
| `agent_concurrency_leases` | `workspaceId, slot, holder, runId, leaseExpiresAt` | unique `(workspaceId, slot)` |
| RAG collections | sources, chunks, jobs, gaps, … (Phase 2) | |

Create indexes once per environment: `python scripts/create_agent_indexes.py` (the service also ensures its own at start-up; add `--include-backend-owned` for the suggested backend indexes).

---

## 7. Error codes and retry behaviour (backend → AI)

| HTTP | `code` | Meaning | Retry? |
|---|---|---|---|
| 400 | `tenant_scope_violation`, `bad_request`, `unsafe_url` | body/header mismatch, invalid request | no |
| 401 | `unauthenticated` | bad token | no |
| 403 | `forbidden`, `entitlement_required`, tenant-scope on tools | not allowed | no |
| 404 | `not_found` | unknown / other tenant's run, no active deployment, tool unknown | no |
| 409 | `conflict`, `run_cancelled`, `lease_lost`, `outcome_uncertain` | state conflict (duplicate resume, wrong status, hash mismatch) | **no blind retry**: `GET /runs/{id}` first |
| 422 | validation | malformed body (also unknown fields: schemas are strict) | no |
| 429 | `limit_exceeded` | workspace concurrency / limits | yes, exponential backoff + jitter |
| 502 | `provider_error`, `tool_error` | LLM/tool provider failure | yes for read-only calls |
| 503 | `service_unavailable` | AI dependency or backend callback unavailable (fail-closed) | yes, backoff |
| 501 | `not_implemented` | legacy scaffold routes | no |

**Idempotency of AI calls:** `GET`s are safe. `POST /run` is **not** idempotent (each call creates a run): after a network timeout do not blindly resend; read the conversation's runs or accept a possible duplicate. `/resume`, `/cancel` are safe to retry (atomic transitions; later duplicates get `409`/the final state). Ingestion jobs accept `idempotencyKey`.

**Run-level `errorCode` values** (in `RunResult.errorCode` / `run_failed.code`): `limit_exceeded` (`details.limit`: `timeoutSeconds`, `maxSteps`, `maxNodeVisits`, `maxTokens`, `maxToolCalls`, `maxConcurrentRuns`), `outcome_uncertain`, `lease_lost`, `service_unavailable`, `entitlement_required`, `tool_error`, `internal_error`, `workflow_failed`.

---

## 8. Environment configuration (AI service)

Required in staging/production (service refuses to start otherwise): `MONGODB_URI`, `INTERNAL_SERVICE_TOKEN` (≥32), `BACKEND_BASE_URL`, `GEMINI_API_KEY` + `LLM_MODEL`, embedding settings, S3 settings, `REDIS_URL`/Celery URLs for ingestion.

Agent settings (see `.env.example`): `AGENT_CHECKPOINTER=mongo`, `AGENT_CHECKPOINT_RETENTION_DAYS`, `AGENT_ENTITLEMENT_SOURCE=backend`, `AGENT_ALLOW_REAL_SIDE_EFFECTS=false`, `AGENT_API_ALLOWED_HOSTS`, `AGENT_MAX_STEPS_CEILING`, `AGENT_MAX_TOOL_CALLS_CEILING`, `AGENT_TIMEOUT_CEILING_SECONDS`, `AGENT_MAX_TOKENS_CEILING`, `AGENT_MAX_CONCURRENT_RUNS_PER_WORKSPACE`, `AGENT_MAX_CLARIFICATION_ROUNDS`, `AGENT_APPROVAL_TTL_SECONDS`, `AGENT_STALE_RUN_SECONDS`, `AGENT_LEASE_SECONDS`, `AGENT_MAX_ABANDONED_TOOL_THREADS`.
Rejected in staging/production: `AGENT_CHECKPOINTER=memory`, `AGENT_ENTITLEMENT_SOURCE=allow_all`, `AGENT_LOCAL_DEPLOYMENT_RUNTIME=true`, `KNOWLEDGE_VERSION_SOURCE=local`.

Credentials for tools are **references** (`credentialRef`) resolved by a `SecretResolver`. Implemented resolvers: an **environment-variable placeholder** (`RAGBOT_SECRET__<WORKSPACE>__<REF>` = JSON; not suitable for multi-tenant production) and a static one for tests. **No Vault / cloud secret-manager resolver exists yet**, so real credentialed integrations are blocked until one is added (see PRODUCTION_READINESS.md).

Network: egress must be restricted at the network layer (allow only MongoDB, Redis, S3, Gemini, the backend and approved tool hosts; block loopback, RFC1918, link-local/metadata).

---

## 9. Example integration requests

Headers used below:
```bash
H=(-H "X-Internal-Service-Token: $INTERNAL_SERVICE_TOKEN" -H "X-Workspace-Id: ws_1" -H "X-Assistant-Id: as_1" -H "X-Knowledge-Base-Id: kb_1" -H "Content-Type: application/json")
```

Create an agent:
```bash
curl -s "${H[@]}" $AI/internal/agents/analyze -d '{"description":"Answer shipping questions from our help centre and hand unanswered ones to a human."}'
curl -s "${H[@]}" $AI/internal/agents/generate -d '{"requirements": <requirements from analyze>}'
curl -s "${H[@]}" $AI/internal/agents/test -d '{"spec": <spec>, "cases":[{"name":"cited answer","messages":[{"role":"user","content":"How long does shipping take?"}],"expectResponseContains":["[1]"]}]}'
# → persist the TESTED spec into agent_specs (status PUBLISHED, specHash unchanged) + create the ACTIVE deployment
```

Run (blocking):
```bash
curl -s "${H[@]}" $AI/internal/agents/run -d '{"conversationId":"conv_42","requestedBy":"user_9","messages":[{"role":"user","content":"I would like a demo. I am Dana Lee, dana@example.com"},{"role":"assistant","content":"May we store your details?"},{"role":"user","content":"yes"}]}'
```
```json
{"runId":"6650f1c2a1b2c3d4e5f60718","status":"APPROVAL_REQUIRED","pendingApproval":{"approvalId":"appr_1","toolId":"create_lead","expiresAt":"2026-12-24T12:00:00+00:00","summary":{"tool":"Create lead","operation":"create_lead","arguments":{"name":"Dana Lee","email":"dana@example.com","consent":true}},"reason":"Sensitive action requires approval","nodeId":"…"},"…":"…"}
```

Reviewer approves in Express (writes `action_approvals`), then:
```bash
curl -s "${H[@]}" $AI/internal/agents/runs/6650f1c2a1b2c3d4e5f60718/resume -d '{"approvalId":"appr_1","decision":"approved","reviewedBy":"reviewer_1"}'
```

Stream:
```bash
curl -N "${H[@]}" $AI/internal/agents/run/stream -d '{"conversationId":"conv_43","messages":[{"role":"user","content":"How long does shipping take?"}]}'
```

Recover a crashed run / cancel:
```bash
curl -s "${H[@]}" -X POST $AI/internal/agents/runs/<runId>/resume -d '{"recover":true}'
curl -s "${H[@]}" -X POST $AI/internal/agents/runs/<runId>/cancel
```

Express callback skeleton (what the AI will call):
```js
router.get('/internal/ai/workspaces/:ws/entitlements', requireInternalToken, async (req, res) =>
  res.json({ serviceMode: (await plan(req.params.ws)).agentic ? 'AGENTIC_RAG' : 'RAG_ONLY', enabled: true }));
router.post('/internal/ai/approvals', requireInternalToken, async (req, res) => {
  const a = await ActionApproval.create({ ...req.body, workspaceId: req.get('X-Workspace-Id'), status: 'PENDING' });
  res.json({ approvalId: String(a._id), expiresAt: a.expiresAt });
});
router.get('/internal/ai/approvals/:id', requireInternalToken, async (req, res) =>
  res.json(await ActionApproval.findOne({ _id: req.params.id, workspaceId: req.get('X-Workspace-Id') }).lean()));
```
(Illustrative only; not part of this repository and not tested.)
