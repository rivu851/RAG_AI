"""Celery tasks for knowledge ingestion."""

from __future__ import annotations

from app.config.settings import get_settings
from app.schemas.tenant import TenantContext
from app.services.ingestion_jobs import IngestionJobService
from app.services.pipeline_factory import get_worker_pipeline
from app.workers.celery_app import celery_app


@celery_app.task(bind=True, name="ragbot.ingestion.run_job", acks_late=True, max_retries=None)
def run_ingestion_job(self, job_id: str, tenant: dict) -> str:
    settings = get_settings()
    pipeline = get_worker_pipeline(settings)
    service = IngestionJobService(pipeline.db, pipeline, settings)
    outcome = service.run(TenantContext(**tenant), job_id, retries_so_far=self.request.retries)
    if outcome.state == "retry":
        raise self.retry(countdown=outcome.countdown)
    return outcome.state


def dispatch_job(job_id: str, tenant: dict) -> None:
    run_ingestion_job.apply_async(args=[job_id, tenant], retry=False, ignore_result=True)
