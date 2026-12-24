# Production-readiness checklist

Legend — **Implemented**: code exists. **Mock-tested**: covered by automated tests that use mongomock, a scripted LLM, a mock backend and mock/fake adapters. **Live-tested**: exercised against the real service. **Unverified**: not exercised against the real thing.

> **No feature in this repository is live-tested.** No real Gemini, Atlas Vector Search, MongoDB checkpointer, Redis/Celery, S3, SMTP/CRM provider or Express backend was available. The 7 live tests skip with an `UNVERIFIED:` reason (`pytest -rs`). mongomock is not evidence about MongoDB/Atlas behaviour (notably: partial unique indexes, atomic upserts under real contention, transactions/TTL, `$vectorSearch`).

## A. Runtime safety

| Capability | Implemented | Mock-tested | Live-tested | Remaining gap |
|---|:-:|:-:|:-:|---|
| Atomic per-workspace concurrency leases (slots, TTL, heartbeat, holder-safe release, crash expiry) | ✅ | ✅ (24-thread race, expiry, zombie holder, lease-lost) | ❌ | Relies on MongoDB unique index + upsert semantics; verify on a real replica set. Limit *decreases* apply as slots free up. |
| Execution limits (steps, tool calls, active time, tokens, node visits) | ✅ | ✅ | ❌ | – |
| Tool timeouts: cancellable deadline mode (REST/httpx) | ✅ | ✅ | ❌ | Real network behaviour unverified. |
| Tool timeouts: killable child process for blocking adapters | ✅ (runner + executor wiring) | ✅ (kill, bound, executor path) | ❌ | No shipped adapter uses `execution_mode="process"` yet; spawn start-up cost ≤ 20 s grace; adapters must be picklable. |
| Tool timeouts: thread mode (in-process mocks, any adapter without a deadline) | ✅ | ✅ | ❌ | **A thread cannot be cancelled.** A timed-out call may still finish in the background; abandoned threads are counted and new calls are refused at `AGENT_MAX_ABANDONED_TOOL_THREADS`. |
| Explicit `UNCERTAIN` outcome, no unsafe auto-retry | ✅ | ✅ | ❌ | Reconciliation with the external system is a manual/operator process (no tooling provided). |
| Durable idempotency records + unique indexes | ✅ | ✅ (12-thread race) | ❌ | `(workspaceId, approvalId)` is a *partial* unique index; mongomock ignores the filter, real MongoDB behaviour untested. |
| Approval flow (interrupt/resume, hash-bound, replay/expiry/self-approval, atomic resume) | ✅ | ✅ | ❌ | Backend approval service does not exist yet. |
| Re-authorization immediately before execution (enabled, scopes, credentials, entitlement, approval) | ✅ | ✅ | ❌ | – |
| Crash recovery of stale runs from checkpoints | ✅ | ✅ (BaseException crash + `recover`) | ❌ | Needs an external scheduler/backend to call `recover`; none is provided. |
| Spec + knowledge-version pinning, hash integrity | ✅ | ✅ | ❌ | – |

## B. Tenant isolation and data protection

| Capability | Implemented | Mock-tested | Live-tested | Remaining gap |
|---|:-:|:-:|:-:|---|
| Tenant-scoped repositories, runs, checkpoints (`ws:as:conv:run`), tool lookup, execution records, leases | ✅ | ✅ | ❌ | – |
| Cross-tenant run/resume/cancel → 404 | ✅ | ✅ | ❌ | – |
| Credential non-leakage (events, runs, checkpoints, records, prompts, logs, HTTP, approvals) | ✅ | ✅ (`test_agent_leakage_audit.py`) | ❌ | Audit covers paths we know; a real provider's error bodies are untested. |
| Customer data minimisation in traces (`tool_completed` carries field names only) | ✅ | ✅ | ❌ | **Checkpoints and `agent_runs.messages` contain customer text/PII at rest** (TTL-limited); encryption at rest is the database's job. Approval summaries show redacted arguments to reviewers by design. |
| Prompt-injection containment (untrusted fencing, no LLM-chosen tools/args) | ✅ | ✅ | ❌ | Model robustness itself is not measured. |

## C. Integrations and infrastructure

| Capability | Implemented | Mock-tested | Live-tested | Blocker |
|---|:-:|:-:|:-:|---|
| REST tool adapter (https, allowlist, pinned IP, no redirects, size/time caps) | ✅ | ✅ | ❌ | Not run against a real API/network. |
| DNS-rebinding mitigation (`PinnedIPTransport`) | ✅ | ✅ | ❌ | Network egress rules are still **mandatory** (see below). |
| CRM adapter | mock only | ✅ | ❌ | **No real CRM provider.** Real adapter fails closed. |
| Email adapter | mock + SMTP skeleton | ✅ (mock) | ❌ | SMTP path untested; no production provider. |
| Secret resolution | env-var placeholder | ✅ | ❌ | **No Vault/cloud secret manager resolver**: required before real credentialed tools. |
| MongoDB checkpointer (`PortableMongoSaver`) | ✅ | ✅ (mongomock) | ❌ | Live test `test_real_mongodb_checkpoint_…` skipped (needs `MONGODB_URI`, `RAGBOT_TEST_MONGO=1`). |
| Atlas Vector Search / hybrid retrieval | ✅ | ✅ (in-memory searcher) | ❌ | Needs Atlas cluster + indexes (`scripts/create_atlas_indexes.py`). |
| Gemini LLM | ✅ | ✅ (scripted) | ❌ | Needs `GEMINI_API_KEY`/`LLM_MODEL`. |
| Redis / Celery ingestion workers | ✅ | ✅ (eager/inline) | ❌ | Needs Redis + running worker. |
| Isolated per-workspace worker / container / Kubernetes | plan only (`IsolatedWorkerPlanner`) | ✅ (plan content) | ❌ | **Not deployed, not verified.** Do not claim isolation. |
| Network egress restrictions | documented | – | ❌ | Must be configured at VPC/NetworkPolicy level. |
| Express backend contract | AI-side client + spec (`BACKEND_INTEGRATION.md`) | ✅ vs mock backend | ❌ | Backend not built; contract may need adjustment when it is. |
| Entitlement enforcement | ✅ | ✅ | ❌ | depends on backend endpoint. |
| Observability (metrics/alerts) | structured JSON logs + request ids only | – | – | No metrics, tracing or alerting. |
| Load / soak testing | ❌ | ❌ | ❌ | Never performed. |

## D. Known limitations (honest list)

1. A Python thread cannot be stopped; only deadline-aware adapters (httpx) and process-isolated adapters are genuinely cancellable. Mock/in-process adapters leave the work running after a timeout.
2. Killing a child process or cancelling a socket stops *our* side; it never proves the remote system did not act — hence `UNCERTAIN`.
3. `POST /internal/agents/run` has no idempotency key: a blind retry creates another run.
4. Callbacks to Express (gaps, job status, run status, escalations) are best-effort and not retried.
5. Stale-run recovery must be triggered by the caller.
6. Leases assume `AGENT_LEASE_SECONDS` ≥ the longest single node; the effective TTL is `max(AGENT_LEASE_SECONDS, timeout ceiling + 60)`.
7. Dev-only switches exist (`AGENT_CHECKPOINTER=memory`, `allow_all` entitlement, local deployment runtime, mock adapters); the settings validator rejects them in staging/production, but that guard itself is only mock-tested.

## E. Go-live gates (all currently open)

- [ ] Run the live tests with real MongoDB (checkpoints + unique/partial indexes + lease upsert), Atlas, Gemini, Redis/Celery and record results.
- [ ] Implement a secret-manager `SecretResolver` and at least one real CRM/email provider adapter, with provider-level idempotency verified.
- [ ] Build the Express callbacks and run the contract tests against the real backend.
- [ ] Apply network egress policy and verify it blocks metadata/RFC1918/loopback from the AI workers.
- [ ] Decide and implement worker isolation (if required) and verify it in a real cluster.
- [ ] Add metrics/alerts (UNCERTAIN outcomes, lease-lost, abandoned threads, approval latency) and run a load test.
