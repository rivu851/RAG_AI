"""S3-compatible object storage (AWS S3, MinIO, R2, ...). Keys are tenant-prefixed."""

from __future__ import annotations

import posixpath

import boto3
from botocore.config import Config

from app.config.settings import ConfigurationError, Settings
from app.schemas.tenant import TenantContext
from app.utils.exceptions import TenantScopeError


BACKEND_KEY_ROOT = "tenants"


class ObjectStorage:
    def __init__(self, settings: Settings) -> None:
        if not settings.s3_configured:
            raise ConfigurationError("S3_BUCKET_NAME, S3_ACCESS_KEY and S3_SECRET_KEY are required")
        self._bucket = settings.s3_bucket_name
        self._client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            region_name=settings.s3_region,
            aws_access_key_id=settings.s3_access_key.get_secret_value(),
            aws_secret_access_key=settings.s3_secret_key.get_secret_value(),
            config=Config(signature_version="s3v4", retries={"max_attempts": 3}, connect_timeout=5, read_timeout=15),
        )

    @staticmethod
    def tenant_key(tenant: TenantContext, name: str) -> str:
        clean = posixpath.normpath(name).lstrip("/")
        if clean.startswith("..") or clean in {"", "."}:
            raise TenantScopeError("Invalid object name")
        return f"{tenant.workspace_id}/{tenant.assistant_id}/{tenant.knowledge_base_id}/{clean}"

    @classmethod
    def readable_key(cls, tenant: TenantContext, name: str) -> str:
        """Key to read for a `storageKey`. Uploads made by the backend are stored under
        `tenants/<workspaceId>/knowledge/...` and are used as given, but only for the caller's own workspace.
        Any other name is relative to this service's own tenant prefix."""
        clean = posixpath.normpath(name).lstrip("/")
        if clean.split("/", 1)[0] != BACKEND_KEY_ROOT:
            return cls.tenant_key(tenant, name)
        own = f"{BACKEND_KEY_ROOT}/{tenant.workspace_id}/knowledge/"
        if clean != name or not name.startswith(own):
            raise TenantScopeError("Object key does not belong to this workspace")
        return name

    def put(self, tenant: TenantContext, name: str, data: bytes, content_type: str | None = None) -> str:
        key = self.tenant_key(tenant, name)
        extra = {"ContentType": content_type} if content_type else {}
        self._client.put_object(Bucket=self._bucket, Key=key, Body=data, **extra)
        return key

    def get(self, tenant: TenantContext, name: str) -> bytes:
        key = self.readable_key(tenant, name)
        return self._client.get_object(Bucket=self._bucket, Key=key)["Body"].read()

    def delete(self, tenant: TenantContext, name: str) -> None:
        self._client.delete_object(Bucket=self._bucket, Key=self.tenant_key(tenant, name))

    def ping(self) -> None:
        self._client.head_bucket(Bucket=self._bucket)
