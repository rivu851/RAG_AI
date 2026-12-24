"""MongoDB Atlas connectivity (synchronous PyMongo).

Sync PyMongo is used deliberately: it is shared by FastAPI (sync routes /
threadpool) and Celery workers. The client is created lazily and connects on
first use, so importing this module never touches the network.
"""

from __future__ import annotations

import logging

from pymongo import MongoClient
from pymongo.database import Database

from app.config.settings import Settings

logger = logging.getLogger(__name__)


class MongoManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: MongoClient | None = None

    @property
    def configured(self) -> bool:
        return self._settings.mongodb_uri is not None

    @property
    def client(self) -> MongoClient:
        if self._settings.mongodb_uri is None:
            raise RuntimeError("MONGODB_URI is not configured")
        if self._client is None:
            self._client = MongoClient(
                self._settings.mongodb_uri.get_secret_value(),
                appname=self._settings.app_name,
                serverSelectionTimeoutMS=5000,
                tz_aware=True,
            )
        return self._client

    @property
    def db(self) -> Database:
        return self.client[self._settings.mongodb_db_name]

    def ping(self) -> None:
        self.client.admin.command("ping")

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            logger.info("mongo_closed")
