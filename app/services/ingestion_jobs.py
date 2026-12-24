"""Ingestion job lifecycle: submit, idempotency, execution, retries, status.

Jobs are executed by Celery in production. `DEV_SYNC_INGESTION=true` (development
only; rejected by Settings in staging/production) runs the job inline instead.
There is no automatic fallback: if the broker is down, submission fails with 503.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import httpx
from bson import ObjectId
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.config.settings import Settings
from app.rag.rag_pipeline import RagPipeline
from app.repositories.knowledge import JobRepository, SourceRepository
from app.schemas.knowledge import IngestionSpec, JobStatus, JobType
from app.schemas.rag import IngestionJobRequest, IngestionJobResponse, JobProgress, ReindexRequest
from app.schemas.tenant import TenantContext
from app.utils.exceptions import AppError, NotFoundError, ProviderError, ServiceUnavailableError

logger = logging.getLogger(__name__)

Dispatcher = Callable[[str, dict[str, str]], None]
TERMINAL = {JobStatus.SUCCEEDED.value, JobStatus.FAILED.value}


def is_transient(exc: BaseException) -> bool:
    """Retry only infrastructure-type failures; bad input / policy violations are permanent."""
    if isinstance(exc, (ServiceUnavailableError, ProviderError, PyMongoError, httpx.TransportError, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return False


@dataclass
class JobOutcome:
    state: str  # "succeeded" | "failed" | "retry" | "skipped"
    countdown: int = 0


class IngestionJobService:
    def __init__(self, db: Database, pipeline: RagPipeline, settings: Settings, dispatcher: Dispatcher | None = None) -> None:
        self.db, self.pipeline, self.settings, self._dispatch = db, pipeline, settings, dispatcher

    # -- submit ------------------------------------------------------------
    def submit_ingest(self, tenant: TenantContext, req: IngestionJobRequest) -> tuple[dict[str, Any], bool]:
        jobs = JobRepository(self.db, tenant)
        if req.idempotencyKey and (existing := jobs.find_by_idempotency_key(req.idempotencyKey)):
            return existing, True
        source_id = self.pipeline.register_source(tenant, req.spec, req.sourceId)
        return self._create_and_dispatch(
            tenant, jobs, JobType.INGEST, source_id, {"spec": req.spec.model_dump(mode="json", exclude_none=True), "force": req.force}, req.idempotencyKey
        )

    def submit_reindex(self, tenant: TenantContext, req: ReindexRequest) -> tuple[dict[str, Any], bool]:
        jobs = JobRepository(self.db, tenant)
        if req.idempotencyKey and (existing := jobs.find_by_idempotency_key(req.idempotencyKey)):
            return existing, True
        source_id = ObjectId(req.sourceId)
        if not SourceRepository(self.db, tenant).find_one({"_id": source_id}):
            raise NotFoundError("Source not found")
        return self._create_and_dispatch(tenant, jobs, JobType.REINDEX, source_id, {"refetch": req.refetch}, req.idempotencyKey)

    def _create_and_dispatch(self, tenant, jobs: JobRepository, jtype: JobType, source_id: ObjectId, payload: dict, key: str | None):
        doc = {
            "jobType": jtype.value, "sourceId": source_id, "status": JobStatus.QUEUED.value, "attempts": 0,
            "progress": {"stage": "queued", "percent": 0}, "error": None, "result": None, "payload": payload,
        }
        if key:
            doc["idempotencyKey"] = key
        try:
            job_id = jobs.insert_one(doc)
        except DuplicateKeyError:  # concurrent submit with the same key
            return jobs.find_by_idempotency_key(key), True
        job = jobs.find_one({"_id": job_id})
        if self.settings.dev_sync_ingestion:
            self.run(tenant, str(job_id), retries_so_far=self.settings.ingestion_max_retries)  # one attempt, no retry loop
        elif self._dispatch is None:
            self._fail(jobs, job_id, "queue_unavailable")
            raise ServiceUnavailableError("Ingestion queue is not configured")
        else:
            try:
                self._dispatch(str(job_id), tenant.model_dump(by_alias=True))
            except Exception as exc:  # broker down: do NOT silently run inline
                self._fail(jobs, job_id, "queue_unavailable")
                raise ServiceUnavailableError("Ingestion queue is unavailable") from exc
        return jobs.find_one({"_id": job_id}) or job, False

    @staticmethod
    def _fail(jobs: JobRepository, job_id, error: str) -> None:
        jobs.update_one({"_id": job_id}, {"$set": {"status": JobStatus.FAILED.value, "error": error}})

    # -- execute -----------------------------------------------------------
    def run(self, tenant: TenantContext, job_id: str, *, retries_so_far: int = 0) -> JobOutcome:
        jobs = JobRepository(self.db, tenant)
        oid = ObjectId(job_id)
        job = jobs.find_one({"_id": oid})
        if job is None:
            raise NotFoundError("Job not found")
        if job["status"] in TERMINAL:  # Celery redelivery (acks_late): already finished
            return JobOutcome("skipped")
        jobs.find_one_and_update({"_id": oid}, {"$set": {"status": JobStatus.RUNNING.value}, "$inc": {"attempts": 1}})

        def progress(stage: str, pct: int) -> None:
            jobs.progress(oid, stage, pct)

        try:
            result = self._execute(tenant, job, progress)
        except Exception as exc:
            logger.warning("job_failed", extra={"job_id": job_id, "error": type(exc).__name__})
            msg = exc.message if isinstance(exc, AppError) else f"{type(exc).__name__}"
            if is_transient(exc) and retries_so_far < self.settings.ingestion_max_retries:
                jobs.update_one({"_id": oid}, {"$set": {"status": JobStatus.RETRYING.value, "error": msg}})
                return JobOutcome("retry", countdown=min(2 ** (retries_so_far + 1) * 5, 300))
            jobs.update_one({"_id": oid}, {"$set": {"status": JobStatus.FAILED.value, "error": msg, "progress": {"stage": "failed", "percent": 100}}})
            self._report(tenant, job_id, "FAILED", msg)
            return JobOutcome("failed")
        jobs.update_one({"_id": oid}, {"$set": {"status": JobStatus.SUCCEEDED.value, "error": None, "result": result, "progress": {"stage": "done", "percent": 100}}})
        self._report(tenant, job_id, "SUCCEEDED", None)
        return JobOutcome("succeeded")

    def _execute(self, tenant: TenantContext, job: dict, progress) -> dict:
        sid = job["sourceId"]
        if job["jobType"] == JobType.INGEST.value:
            spec = IngestionSpec.model_validate(job["payload"]["spec"])
            r = self.pipeline.ingest_source(tenant, sid, spec, force=job["payload"].get("force", False), progress=progress)
        elif job["jobType"] == JobType.REINDEX.value:
            r = self.pipeline.reindex_source(tenant, sid, refetch=job["payload"].get("refetch", False), progress=progress)
        else:
            return {"deletedChunks": self.pipeline.delete_source(tenant, sid)}
        return {
            "sourceVersion": r.source_version, "knowledgeVersion": r.knowledge_version, "documents": r.documents,
            "chunks": r.chunks, "unchanged": r.unchanged,
        }

    def _report(self, tenant: TenantContext, job_id: str, status: str, detail: str | None) -> None:
        backend = self.pipeline.backend
        if backend is None:
            return
        try:
            backend.post_job_status(job_id, status, detail)
        except Exception as exc:
            logger.warning("job_status_report_failed", extra={"error": type(exc).__name__})

    # -- read --------------------------------------------------------------
    def to_response(self, tenant: TenantContext, job: dict, replay: bool = False) -> IngestionJobResponse:
        src = SourceRepository(self.db, tenant).find_one({"_id": job["sourceId"]})
        prog = job.get("progress")
        return IngestionJobResponse(
            jobId=str(job["_id"]), sourceId=str(job["sourceId"]), jobType=job["jobType"], status=job["status"],
            sourceStatus=src["status"] if src else None, progress=JobProgress(**prog) if prog else None,
            attempts=job.get("attempts", 0), error=job.get("error"), result=job.get("result"), idempotentReplay=replay,
            createdAt=job.get("createdAt"), updatedAt=job.get("updatedAt"),
        )

    def get(self, tenant: TenantContext, job_id: str) -> IngestionJobResponse:
        try:
            oid = ObjectId(job_id)
        except Exception as exc:
            raise NotFoundError("Job not found") from exc
        job = JobRepository(self.db, tenant).find_one({"_id": oid})
        if not job:
            raise NotFoundError("Job not found")
        return self.to_response(tenant, job)
