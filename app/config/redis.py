"""Redis connectivity (cache / rate-limit / memory). Celery uses its own URLs."""

from __future__ import annotations

import logging

import redis as redis_lib

from app.config.settings import Settings

logger = logging.getLogger(__name__)


class RedisManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: redis_lib.Redis | None = None

    @property
    def client(self) -> redis_lib.Redis:
        if self._client is None:
            self._client = redis_lib.Redis.from_url(
                self._settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=3,
                socket_timeout=3,
            )
        return self._client

    def ping(self) -> None:
        if not self.client.ping():
            raise RuntimeError("redis ping returned falsy")

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            logger.info("redis_closed")
