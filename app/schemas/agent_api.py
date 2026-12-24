"""Request/response bodies for /internal/agents/* and /internal/tools/*."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.agent import (
    AgentRequirements, AgentSpecification, AgentTestCase, ClarificationAnswer, RunMessage, ToolDefinition, WorkflowDefinition,
)
from app.schemas.rag import TenantBody


class AnalyzeRequest(TenantBody):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(min_length=10, max_length=8000)


class ClarifyRequest(TenantBody):
    model_config = ConfigDict(extra="forbid")
    requirements: AgentRequirements
    answers: list[ClarificationAnswer] = Field(default_factory=list, max_length=30)
    round: int = Field(default=1, ge=1, le=10)


class GenerateRequest(TenantBody):
    model_config = ConfigDict(extra="forbid")
    requirements: AgentRequirements
    version: int = Field(default=1, ge=1)
    workflow: WorkflowDefinition | None = Field(default=None, description="Supply a revised workflow to be validated instead of generating one")
    useLlmWorkflow: bool = False
    round: int = Field(default=1, ge=1, le=10)


class SpecRequest(TenantBody):
    model_config = ConfigDict(extra="forbid")
    spec: AgentSpecification


class TestRequest(SpecRequest):
    __test__ = False
    cases: list[AgentTestCase] = Field(min_length=1, max_length=25)


class ValidateResponse(BaseModel):
    spec: AgentSpecification
    validation: dict[str, Any]


class RunRequest(TenantBody):
    model_config = ConfigDict(extra="forbid")
    conversationId: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_\-:.]+$")
    messages: list[RunMessage] = Field(min_length=1, max_length=40)
    version: int | None = Field(default=None, ge=1, description="Must equal the ACTIVE deployment version if given")
    requestedBy: str | None = Field(default=None, max_length=128, description="End-user/actor id (used for the no-self-approval rule)")


class ResumeRequest(TenantBody):
    model_config = ConfigDict(extra="forbid")
    approvalId: str | None = Field(default=None, max_length=128)
    decision: Literal["approved", "denied"] | None = None
    reviewedBy: str | None = Field(default=None, max_length=128)
    recover: bool = Field(default=False, description="Recover a stale RUNNING run from its last checkpoint instead of resuming an approval")
    stream: bool = False


class ToolValidateRequest(TenantBody):
    model_config = ConfigDict(extra="forbid")
    tool: ToolDefinition
    sampleArguments: dict[str, Any] | None = None
