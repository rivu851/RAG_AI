"""Celery application (Redis broker/backend). Tasks are added with later features."""

from __future__ import annotations

from celery import Celery

from app.config.settings import get_settings
from app.utils.logging import configure_logging

settings = get_settings()
configure_logging(settings.log_level, f"{settings.app_name}-worker", settings.app_env)

celery_app = Celery(
    "ragbot_ai",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.workers.ingestion_tasks"],
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],  # never accept pickle
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    result_expires=3600,
    broker_connection_retry_on_startup=True,
)


@celery_app.task(name="ragbot.ping")
def ping() -> str:
    """Smoke-test task proving the worker is wired to the broker."""
    return "pong"
