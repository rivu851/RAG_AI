"""Knowledge lifecycle enums and ingestion request specs (shared by API, jobs and storage)."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from bson import ObjectId
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator


class SourceType(StrEnum):
    WEBSITE_URL = "website_url"
    WEBSITE_CRAWL = "website_crawl"
    SITEMAP = "sitemap"
    FILE = "file"
    RAW_TEXT = "raw_text"
    APPROVED_QA = "approved_qa"


class SourceStatus(StrEnum):
    REGISTERED = "REGISTERED"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


class JobType(StrEnum):
    INGEST = "INGEST"
    REINDEX = "REINDEX"
    DELETE = "DELETE"


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    RETRYING = "RETRYING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


def parse_object_id(value: str | ObjectId, field: str = "id") -> ObjectId:
    try:
        return value if isinstance(value, ObjectId) else ObjectId(str(value))
    except Exception as exc:  # bson.errors.InvalidId
        raise ValueError(f"{field} must be a 24-char hex ObjectId") from exc


ObjectIdStr = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{24}$")]


class FileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(min_length=1, max_length=255)
    storageKey: str | None = Field(default=None, description="Key in tenant object storage")
    contentBase64: str | None = Field(default=None, description="Inline content (size-capped)")
    contentType: str | None = None

    @model_validator(mode="after")
    def _one_source(self):
        if bool(self.storageKey) == bool(self.contentBase64):
            raise ValueError("Provide exactly one of storageKey or contentBase64")
        return self


class ApprovedQAInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approvalId: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_\-:]+$")
    question: str = Field(min_length=3, max_length=1000)
    answer: str = Field(min_length=3, max_length=6000)
    status: Literal["APPROVED", "REVOKED", "REJECTED", "PENDING"] = "APPROVED"
    gapId: ObjectIdStr | None = None
    approvedBy: str | None = Field(default=None, max_length=128)


class IngestionSpec(BaseModel):
    """What to ingest. Stored on the source so it can be re-fetched on re-index."""

    model_config = ConfigDict(extra="forbid")
    sourceType: SourceType
    name: str | None = Field(default=None, max_length=300)
    url: str | None = Field(default=None, max_length=2048)
    allowedDomains: list[str] = Field(default_factory=list, max_length=20)
    maxPages: int | None = Field(default=None, ge=1, le=5000)
    maxDepth: int | None = Field(default=None, ge=0, le=10)
    file: FileInput | None = None
    text: str | None = Field(default=None, max_length=2_000_000)
    qa: ApprovedQAInput | None = None

    @field_validator("allowedDomains")
    @classmethod
    def _lower(cls, v: list[str]) -> list[str]:
        return [d.strip().lower().lstrip(".") for d in v if d.strip()]

    @model_validator(mode="after")
    def _required_inputs(self):
        needs = {
            SourceType.WEBSITE_URL: self.url,
            SourceType.WEBSITE_CRAWL: self.url,
            SourceType.SITEMAP: self.url,
            SourceType.FILE: self.file,
            SourceType.RAW_TEXT: self.text,
            SourceType.APPROVED_QA: self.qa,
        }
        if not needs[self.sourceType]:
            raise ValueError(f"sourceType={self.sourceType.value} requires its matching input field")
        return self
