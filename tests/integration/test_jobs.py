import pytest

from app.config.settings import ConfigurationError, Settings
from app.schemas.knowledge import IngestionSpec
from app.schemas.rag import IngestionJobRequest, ReindexRequest
from app.services.ingestion_jobs import IngestionJobService, is_transient
from app.utils.exceptions import InvalidContentError, NotFoundError, ServiceUnavailableError
from tests.conftest import PROD_ENV, make_settings
from tests.fixtures.support import CORPUS, TENANT, OTHER_WS, build_env, ingest_text

RAW = IngestionSpec(sourceType="raw_text", text=CORPUS, name="Policies")


def svc(env, dispatcher=None, **settings):
    s = env.pipeline.settings if not settings else env.pipeline.settings.model_copy(update=settings)
    return IngestionJobService(env.db, env.pipeline, s, dispatcher)


def test_sync_dev_mode_runs_job_through_lifecycle():
    env = build_env()
    job, replay = svc(env).submit_ingest(TENANT, IngestionJobRequest(spec=RAW))
    assert not replay and job["status"] == "SUCCEEDED" and job["attempts"] == 1
    assert job["progress"] == {"stage": "done", "percent": 100}
    assert job["result"]["chunks"] >= 2 and job["result"]["knowledgeVersion"] == 1 and job["result"]["unchanged"] is False
    src = env.db["sources"].find_one({"_id": job["sourceId"]})
    assert src["status"] == "READY" and src["publishedSourceVersion"] == 1
    assert env.backend.job_status[-1]["status"] == "SUCCEEDED"


def test_source_lifecycle_registered_processing_ready():
    env = build_env()
    seen = []
    real = env.pipeline.ingest_source

    def spy(tenant, sid, spec, **kw):
        seen.append(env.db["sources"].find_one({"_id": sid})["status"])
        out = real(tenant, sid, spec, **kw)
        return out

    env.pipeline.ingest_source = spy
    sid = env.pipeline.register_source(TENANT, RAW)
    assert env.db["sources"].find_one({"_id": sid})["status"] == "REGISTERED"
    real_prod = env.pipeline._produce
    states = []
    env.pipeline._produce = lambda t, s, p: (states.append(env.db["sources"].find_one({"_id": sid})["status"]), real_prod(t, s, p))[1]
    env.pipeline.ingest_source(TENANT, sid, RAW)
    assert states == ["PROCESSING"] and env.db["sources"].find_one({"_id": sid})["status"] == "READY"


def test_idempotency_key_replays_same_job_without_new_work():
    env = build_env()
    s = svc(env)
    req = IngestionJobRequest(spec=RAW, idempotencyKey="key-12345678")
    a, ra = s.submit_ingest(TENANT, req)
    b, rb = s.submit_ingest(TENANT, req)
    assert not ra and rb and a["_id"] == b["_id"]
    assert env.db["ingestion_jobs"].count_documents({}) == 1 and env.db["sources"].count_documents({}) == 1
    # keys are tenant-scoped
    c, rc = s.submit_ingest(OTHER_WS, req)
    assert not rc and c["_id"] != a["_id"]


def test_replacing_a_source_through_jobs_keeps_one_source():
    env = build_env()
    s = svc(env)
    a, _ = s.submit_ingest(TENANT, IngestionJobRequest(spec=RAW))
    spec2 = IngestionSpec(sourceType="raw_text", text=CORPUS.replace("five", "two"), name="Policies")
    b, _ = s.submit_ingest(TENANT, IngestionJobRequest(spec=spec2, sourceId=str(a["sourceId"])))
    assert b["sourceId"] == a["sourceId"] and b["result"]["knowledgeVersion"] == 2 and env.db["sources"].count_documents({}) == 1
    c, _ = s.submit_ingest(TENANT, IngestionJobRequest(spec=spec2, sourceId=str(a["sourceId"])))
    assert c["result"]["unchanged"] is True
    d, _ = s.submit_ingest(TENANT, IngestionJobRequest(spec=spec2, sourceId=str(a["sourceId"]), force=True))
    assert d["result"]["unchanged"] is False and d["result"]["knowledgeVersion"] == 3


def test_reindex_job():
    env = build_env()
    s = svc(env)
    a, _ = s.submit_ingest(TENANT, IngestionJobRequest(spec=RAW))
    r, _ = s.submit_reindex(TENANT, ReindexRequest(sourceId=str(a["sourceId"])))
    assert r["jobType"] == "REINDEX" and r["status"] == "SUCCEEDED" and r["result"]["knowledgeVersion"] == 2
    with pytest.raises(NotFoundError):
        s.submit_reindex(OTHER_WS, ReindexRequest(sourceId=str(a["sourceId"])))


def test_permanent_failure_is_not_retried_and_marks_source_failed():
    env = build_env()
    bad = IngestionSpec(sourceType="raw_text", text="   ", name="blank")
    job, _ = svc(env).submit_ingest(TENANT, IngestionJobRequest(spec=bad))
    assert job["status"] == "FAILED" and job["attempts"] == 1 and "empty" in job["error"].lower()
    assert env.db["sources"].find_one({"_id": job["sourceId"]})["status"] == "FAILED"
    assert env.backend.job_status[-1]["status"] == "FAILED"


def test_transient_failures_retry_with_backoff_then_fail():
    env = build_env()
    s = svc(env)
    env.embedder.fail_after = 0  # ConnectionError => transient
    job, _ = s.submit_ingest(TENANT, IngestionJobRequest(spec=RAW))  # sync mode: single attempt, no retry loop
    assert job["status"] == "FAILED"
    # worker path: the first attempts ask Celery to retry, the last one fails
    jobs = env.db["ingestion_jobs"]
    jid = str(job["_id"])
    jobs.update_one({"_id": job["_id"]}, {"$set": {"status": "QUEUED"}})
    out = s.run(TENANT, jid, retries_so_far=0)
    assert out.state == "retry" and out.countdown == 10 and jobs.find_one({"_id": job["_id"]})["status"] == "RETRYING"
    assert s.run(TENANT, jid, retries_so_far=1).countdown == 20
    out = s.run(TENANT, jid, retries_so_far=env.pipeline.settings.ingestion_max_retries)
    assert out.state == "failed" and jobs.find_one({"_id": job["_id"]})["status"] == "FAILED"
    env.embedder.fail_after = None
    jobs.update_one({"_id": job["_id"]}, {"$set": {"status": "RETRYING"}})
    assert s.run(TENANT, jid).state == "succeeded"  # a later retry recovers
    assert s.run(TENANT, jid).state == "skipped"  # redelivery of a finished job is a no-op


def test_is_transient_classification():
    import httpx
    from pymongo.errors import ServerSelectionTimeoutError
    assert is_transient(ServiceUnavailableError("x")) and is_transient(ServerSelectionTimeoutError("x")) and is_transient(httpx.ConnectError("x"))
    assert not is_transient(InvalidContentError("x")) and not is_transient(ValueError("x"))


def test_async_mode_dispatches_to_queue_and_does_not_run_inline():
    env = build_env()
    sent = []
    s = svc(env, dispatcher=lambda jid, tenant: sent.append((jid, tenant)), dev_sync_ingestion=False)
    job, _ = s.submit_ingest(TENANT, IngestionJobRequest(spec=RAW))
    assert job["status"] == "QUEUED" and env.db["chunks"].count_documents({}) == 0
    assert sent == [(str(job["_id"]), {"workspaceId": "ws_1", "assistantId": "as_1", "knowledgeBaseId": "kb_1"})]
    # the worker later picks it up with the tenant it was queued under
    assert s.run(TENANT, str(job["_id"])).state == "succeeded" and env.db["chunks"].count_documents({}) > 0


def test_broker_down_fails_closed_without_inline_fallback():
    env = build_env()

    def broken(jid, tenant):
        raise ConnectionError("redis down")

    s = svc(env, dispatcher=broken, dev_sync_ingestion=False)
    with pytest.raises(ServiceUnavailableError, match="queue"):
        s.submit_ingest(TENANT, IngestionJobRequest(spec=RAW))
    assert env.db["chunks"].count_documents({}) == 0
    assert env.db["ingestion_jobs"].find_one()["status"] == "FAILED"
    with pytest.raises(ServiceUnavailableError):
        svc(env, dispatcher=None, dev_sync_ingestion=False).submit_ingest(TENANT, IngestionJobRequest(spec=RAW))


def test_jobs_are_tenant_scoped():
    env = build_env()
    s = svc(env)
    job, _ = s.submit_ingest(TENANT, IngestionJobRequest(spec=RAW))
    assert s.get(TENANT, str(job["_id"])).status == "SUCCEEDED"
    with pytest.raises(NotFoundError):
        s.get(OTHER_WS, str(job["_id"]))
    with pytest.raises(NotFoundError):
        s.get(TENANT, "not-an-object-id")


def test_dev_only_options_rejected_in_production():
    with pytest.raises(ConfigurationError, match="development-only"):
        Settings(_env_file=None, **{**PROD_ENV, "dev_sync_ingestion": True})
    with pytest.raises(ConfigurationError, match="development-only"):
        Settings(_env_file=None, **{**PROD_ENV, "knowledge_version_source": "local"})
    assert Settings(_env_file=None, **PROD_ENV).knowledge_version_source == "backend"
