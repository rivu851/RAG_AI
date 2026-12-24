"""Request/response schemas for the internal RAG, ingestion and knowledge APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.knowledge import ApprovedQAInput, IngestionSpec, JobStatus, JobType, ObjectIdStr, SourceStatus


class TenantBody(BaseModel):
    """Optional tenant ids in a body. They must equal the authenticated headers or the request is rejected."""

    workspaceId: str | None = Field(default=None, description="Must match X-Workspace-Id if sent")
    assistantId: str | None = Field(default=None, description="Must match X-Assistant-Id if sent")
    knowledgeBaseId: str | None = Field(default=None, description="Must match X-Knowledge-Base-Id if sent")


# ---- shared answer parts ------------------------------------------------------
class Citation(BaseModel):
    index: int = Field(description="Passage number used as [n] in the answer")
    chunkId: str
    documentId: str
    sourceId: str
    title: str | None = None
    sourceUrl: str | None = None
    headings: list[str] = Field(default_factory=list)
    pageNumber: int | None = None
    snippet: str = Field(description="Verbatim excerpt of the cited passage")
    similarity: float | None = None


class EvidenceOut(BaseModel):
    sufficient: bool
    bestScore: float | None
    threshold: float
    retrieved: int
    used: int
    reason: str


class ConfidenceOut(BaseModel):
    score: float
    level: Literal["high", "medium", "low"]
    method: str = "heuristic_v1"
    components: dict[str, float]


class KnowledgeGapOut(BaseModel):
    detected: bool
    gapId: str | None = None
    deduplicated: bool = False
    reportedToBackend: bool = False
    reason: str | None = None


class TokenUsage(BaseModel):
    promptTokens: int
    completionTokens: int
    totalTokens: int


class HistoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]  # "system" is deliberately not accepted
    content: str = Field(min_length=1, max_length=4000)


class QueryOptions(BaseModel):
    topK: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["vector", "keyword", "hybrid"] | None = None
    minScore: float | None = Field(default=None, ge=-1, le=1)


# ---- /internal/rag/query ------------------------------------------------------
class RagQueryRequest(TenantBody, QueryOptions):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)

    @field_validator("question")
    @classmethod
    def _strip(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()


class RagQueryResponse(BaseModel):
    answer: str
    status: Literal["answered", "insufficient_evidence"]
    citations: list[Citation]
    evidence: EvidenceOut
    confidence: ConfidenceOut | None = Field(default=None, description="Null when no answer was generated")
    knowledgeGap: KnowledgeGapOut
    knowledgeVersion: int
    latencyMs: float
    latencyBreakdownMs: dict[str, float]
    tokenUsage: TokenUsage | None = Field(default=None, description="Null when the provider did not report usage")
    model: str | None = None


# ---- /internal/rag/retrieve ---------------------------------------------------
class RetrieveRequest(TenantBody, QueryOptions):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=2000)


class RetrievedPassage(BaseModel):
    chunkId: str
    documentId: str
    sourceId: str
    text: str
    title: str | None = None
    sourceUrl: str | None = None
    headings: list[str] = Field(default_factory=list)
    pageNumber: int | None = None
    similarity: float | None = None
    lexicalScore: float | None = None
    fusedScore: float | None = None
    rerankScore: float | None = None
    retrievedBy: list[str] = Field(default_factory=list)


class RetrieveResponse(BaseModel):
    passages: list[RetrievedPassage]
    evidence: EvidenceOut
    mode: str
    knowledgeVersion: int
    latencyMs: float


# ---- ingestion ---------------------------------------------------------------
class IngestionJobRequest(TenantBody):
    model_config = ConfigDict(extra="forbid")
    spec: IngestionSpec
    sourceId: ObjectIdStr | None = Field(default=None, description="Existing source to replace; omit to register a new one")
    idempotencyKey: str | None = Field(default=None, min_length=8, max_length=128, pattern=r"^[A-Za-z0-9_\-:.]+$")
    force: bool = Field(default=False, description="Re-index even if content is unchanged")


class JobProgress(BaseModel):
    stage: str
    percent: int
    detail: dict[str, Any] | None = None


class IngestionJobResponse(BaseModel):
    jobId: str
    sourceId: str
    jobType: JobType
    status: JobStatus
    sourceStatus: SourceStatus | None = None
    progress: JobProgress | None = None
    attempts: int = 0
    error: str | None = None
    result: dict[str, Any] | None = None
    idempotentReplay: bool = False
    createdAt: datetime | None = None
    updatedAt: datetime | None = None


# ---- knowledge ----------------------------------------------------------------
class IndexApprovedRequest(TenantBody):
    model_config = ConfigDict(extra="forbid")
    qa: ApprovedQAInput


class IndexApprovedResponse(BaseModel):
    action: Literal["indexed", "replaced", "unchanged", "revoked", "not_found"]
    sourceId: str | None
    knowledgeVersion: int | None
    gapResolved: bool = False


class ReindexRequest(TenantBody):
    model_config = ConfigDict(extra="forbid")
    sourceId: ObjectIdStr
    refetch: bool = Field(default=False, description="Re-fetch/re-parse the original source instead of re-embedding stored chunks")
    idempotencyKey: str | None = Field(default=None, min_length=8, max_length=128, pattern=r"^[A-Za-z0-9_\-:.]+$")
