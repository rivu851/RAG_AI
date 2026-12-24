"""Typed contracts for the Agent Factory and runtime.

Everything the LLM produces is parsed into these models; conditions are a closed,
declarative representation (never an executable expression) and node configs are
validated per node type before an agent can be built.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.knowledge import ObjectIdStr

IDENT = r"^[A-Za-z][A-Za-z0-9_\-]{0,63}$"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- enums
class AgentStatus(StrEnum):
    DRAFT = "DRAFT"
    VALIDATED = "VALIDATED"
    BUILT = "BUILT"
    TESTED = "TESTED"
    PUBLISHED = "PUBLISHED"


class NodeType(StrEnum):
    INPUT_VALIDATION = "input_validation"
    INTENT_CLASSIFIER = "intent_classifier"
    SLOT_COLLECTION = "slot_collection"  # requirement clarification: extract + validate required inputs
    LLM_REASONING = "llm_reasoning"
    PLANNER = "planner"
    ROUTER = "router"
    RAG = "rag"
    TOOL = "tool"
    MEMORY_RETRIEVAL = "memory_retrieval"
    STATE_UPDATE = "state_update"
    HUMAN_APPROVAL = "human_approval"
    OUTPUT_VALIDATION = "output_validation"
    RESPONSE = "response"
    HUMAN_ESCALATION = "human_escalation"
    ERROR_HANDLER = "error_handler"
    SUBGRAPH = "subgraph"
    TERMINAL = "terminal"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RunStatus(StrEnum):
    RUNNING = "RUNNING"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ApprovalStatus(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    DENIED = "DENIED"
    EXPIRED = "EXPIRED"
    REVOKED = "REVOKED"


class FactoryStatus(StrEnum):
    CLARIFICATION_REQUIRED = "CLARIFICATION_REQUIRED"
    DEPENDENCY_NOT_READY = "DEPENDENCY_NOT_READY"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    READY = "READY"


# --------------------------------------------------------------------------- conditions
# Closed vocabulary of state paths a condition/mapping may read. No attribute walking, no code.
STATE_PATH = re.compile(
    r"^(intent|last_error|step_count|tool_call_count|errors_count|approval\.(status|decision)|"
    r"rag\.(status|sufficient|best_score|gap_detected)|slots\.[a-z][a-z0-9_]{0,40}|slots_missing_count|"
    r"vars\.[a-z][a-z0-9_]{0,40}|tool\.[A-Za-z][A-Za-z0-9_\-]{0,63}\.[A-Za-z_][A-Za-z0-9_]{0,40}|"
    r"input\.[a-z][a-z0-9_]{0,40}|guard\.(flagged|blocked))$"
)
Scalar = str | int | float | bool | None


class Predicate(Strict):
    field: str
    op: Literal["eq", "neq", "in", "not_in", "gt", "gte", "lt", "lte", "exists", "not_exists", "contains", "truthy", "falsy"]
    value: Scalar | list[Scalar] = None

    @field_validator("field")
    @classmethod
    def _path(cls, v: str) -> str:
        if not STATE_PATH.match(v):
            raise ValueError(f"condition field '{v}' is not an allowed state path")
        return v

    @model_validator(mode="after")
    def _value_shape(self):
        if self.op in ("in", "not_in") and not isinstance(self.value, list):
            raise ValueError(f"op '{self.op}' needs a list value")
        if self.op in ("gt", "gte", "lt", "lte") and not isinstance(self.value, (int, float)):
            raise ValueError(f"op '{self.op}' needs a numeric value")
        return self


class WorkflowCondition(Strict):
    """`all` predicates AND-ed, `any` predicates OR-ed; both may be present (all AND any)."""

    all: list[Predicate] = Field(default_factory=list, max_length=8)
    any: list[Predicate] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _non_empty(self):
        if not self.all and not self.any:
            raise ValueError("a condition needs at least one predicate")
        return self


# --------------------------------------------------------------------------- policies
class RetryPolicy(Strict):
    maxAttempts: int = Field(default=1, ge=1, le=5)
    backoffSeconds: float = Field(default=0.5, ge=0, le=30)
    retryOn: list[Literal["transient", "timeout"]] = Field(default_factory=lambda: ["transient"])


class ApprovalGate(Strict):
    forNode: str  # the tool node this gate protects
    reason: str = Field(default="Sensitive action requires human approval", max_length=300)
    ttlSeconds: int | None = Field(default=None, ge=60, le=86400)


class ExecutionPolicy(Strict):
    maxSteps: int = Field(default=15, ge=1, le=200)
    maxToolCalls: int = Field(default=8, ge=0, le=100)
    timeoutSeconds: int = Field(default=120, ge=1, le=3600)
    maxRetries: int = Field(default=2, ge=0, le=10)
    maxTokens: int = Field(default=20000, ge=1, le=500_000)
    maxNodeVisits: int = Field(default=3, ge=1, le=20)
    maxConcurrentRuns: int = Field(default=5, ge=1, le=100)
    forbidSelfApproval: bool = True
    grantedScopes: list[str] = Field(default_factory=list, max_length=50)  # scopes the published agent may use


# --------------------------------------------------------------------------- workflow
class SlotSpec(Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,40}$")
    type: Literal["string", "email", "phone", "integer", "boolean", "enum", "order_id"] = "string"
    required: bool = True
    description: str = Field(default="", max_length=200)
    enum: list[str] | None = None
    pattern: str | None = Field(default=None, max_length=200)
    question: str | None = Field(default=None, max_length=300)
    consent: bool = False  # boolean slot that must be explicitly true
    forIntents: list[str] = Field(default_factory=list, max_length=15)  # empty = every action intent


class IntentSpec(Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,40}$")
    description: str = Field(default="", max_length=300)
    examples: list[str] = Field(default_factory=list, max_length=10)
    kind: Literal["knowledge", "action", "escalate"] = "knowledge"
    capability: str | None = Field(default=None, max_length=100)  # tool capability an `action` intent needs


class WorkflowNode(Strict):
    id: str = Field(pattern=IDENT)
    type: NodeType
    description: str = Field(default="", max_length=300)
    config: dict[str, Any] = Field(default_factory=dict)
    toolId: str | None = Field(default=None, max_length=100)
    subgraphId: str | None = Field(default=None, pattern=IDENT)
    inputMapping: dict[str, str] = Field(default_factory=dict)  # tool arg / subgraph input <- state path or {"$const":..}
    outputMapping: dict[str, str] = Field(default_factory=dict)  # vars.<name> <- result path
    retry: RetryPolicy = Field(default_factory=RetryPolicy)
    timeoutSeconds: int = Field(default=30, ge=1, le=300)
    onError: str | None = Field(default=None, pattern=IDENT)  # fallback node
    maxVisits: int | None = Field(default=None, ge=1, le=20)  # bounds loops
    terminalStatus: Literal["COMPLETED", "FAILED"] | None = None  # for terminal nodes


class WorkflowEdge(Strict):
    source: str
    target: str
    condition: WorkflowCondition | None = None
    default: bool = False  # taken when no conditional edge matches
    label: str | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def _shape(self):
        if self.default and self.condition is not None:
            raise ValueError("a default edge cannot carry a condition")
        return self


class SubgraphDefinition(Strict):
    id: str = Field(pattern=IDENT)
    description: str = Field(default="", max_length=300)
    inputSchema: dict[str, Any] = Field(default_factory=dict)  # JSON schema of vars passed in
    outputSchema: dict[str, Any] = Field(default_factory=dict)  # JSON schema of vars returned
    permittedToolIds: list[str] = Field(default_factory=list)
    timeoutSeconds: int = Field(default=30, ge=1, le=300)
    maxSteps: int = Field(default=10, ge=1, le=100)
    entryPoint: str
    nodes: list[WorkflowNode]
    edges: list[WorkflowEdge] = Field(default_factory=list)


class WorkflowDefinition(Strict):
    entryPoint: str
    nodes: list[WorkflowNode] = Field(min_length=1, max_length=60)
    edges: list[WorkflowEdge] = Field(default_factory=list, max_length=200)
    subgraphs: list[SubgraphDefinition] = Field(default_factory=list, max_length=10)
    approvalGates: list[ApprovalGate] = Field(default_factory=list, max_length=20)
    fallbackNode: str | None = None  # where unrecoverable node errors are routed
    terminationConditions: list[str] = Field(default_factory=list, max_length=10)  # human-readable documentation


# --------------------------------------------------------------------------- tools
class ToolDefinition(Strict):
    toolId: str = Field(pattern=IDENT)
    workspaceId: str  # "platform" for platform-provided tools
    name: str = Field(max_length=100)
    description: str = Field(max_length=500)
    adapterType: Literal["rag", "crm", "email", "rest_api"]
    operation: str = Field(default="default", max_length=60)  # e.g. search_customers, create_lead, send, http
    inputSchema: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})
    outputSchema: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})
    requiredScopes: list[str] = Field(default_factory=list, max_length=20)
    credentialRef: str | None = Field(default=None, max_length=200)  # reference only, never a secret
    riskLevel: RiskLevel = RiskLevel.LOW
    requiresApproval: bool = False
    sideEffects: bool = False
    supportsIdempotencyKey: bool = False
    timeoutSeconds: int = Field(default=15, ge=1, le=120)
    retryPolicy: RetryPolicy = Field(default_factory=RetryPolicy)
    enabled: bool = True
    config: dict[str, Any] = Field(default_factory=dict)  # adapter config (endpoint, mockHandler, ...) - no secrets
    sandboxResponse: dict[str, Any] | None = None  # dry-run result used when no mock adapter exists


# --------------------------------------------------------------------------- requirements
class IntegrationNeed(Strict):
    name: str = Field(max_length=100)
    purpose: str = Field(default="", max_length=300)
    capability: Literal["knowledge", "crm", "email", "rest_api", "other"] = "other"


class AgentRequirements(Strict):
    businessObjective: str = Field(default="", max_length=1000)
    agentName: str = Field(default="", max_length=100)
    purpose: str = Field(default="", max_length=500)
    intents: list[IntentSpec] = Field(default_factory=list, max_length=15)
    knowledgeSources: list[str] = Field(default_factory=list, max_length=20)
    integrations: list[IntegrationNeed] = Field(default_factory=list, max_length=15)
    requiredToolCapabilities: list[str] = Field(default_factory=list, max_length=20)  # e.g. "lookup_order", "create_lead"
    inputRequirements: list[SlotSpec] = Field(default_factory=list, max_length=20)
    outputRequirements: list[str] = Field(default_factory=list, max_length=10)
    businessRules: list[str] = Field(default_factory=list, max_length=30)
    successCriteria: list[str] = Field(default_factory=list, max_length=15)
    sensitiveOperations: list[str] = Field(default_factory=list, max_length=15)
    approvalRequired: bool | None = None  # None = not decided yet -> must be clarified when sensitive operations exist
    approvalRules: list[str] = Field(default_factory=list, max_length=15)
    escalationConditions: list[str] = Field(default_factory=list, max_length=15)
    leadConsentText: str | None = Field(default=None, max_length=500)
    verificationMethod: str | None = Field(default=None, max_length=300)  # e.g. "order id + email must match"
    openQuestions: list[str] = Field(default_factory=list, max_length=15)  # raised by the analyzer


class ClarificationQuestion(Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,60}$")
    question: str = Field(max_length=400)
    reason: str = Field(default="", max_length=300)
    critical: bool = True


class ClarificationRequest(Strict):
    status: Literal["CLARIFICATION_REQUIRED"] = "CLARIFICATION_REQUIRED"
    round: int = 1
    maxRounds: int = 3
    questions: list[ClarificationQuestion]
    exhausted: bool = False  # rounds used up while critical info is still missing


class ClarificationAnswer(Strict):
    questionId: str
    question: str | None = None
    answer: str = Field(max_length=2000)


# --------------------------------------------------------------------------- spec
class ModelConfig(Strict):
    provider: Literal["gemini"] = "gemini"
    model: str | None = None
    temperature: float = Field(default=0.1, ge=0, le=1)
    maxOutputTokens: int = Field(default=700, ge=16, le=8192)


class KnowledgeConfig(Strict):
    knowledgeBaseId: str
    topK: int = Field(default=6, ge=1, le=20)
    mode: Literal["vector", "keyword", "hybrid"] | None = None
    pinKnowledgeVersion: bool = True


class MemoryConfig(Strict):
    windowTurns: int = Field(default=8, ge=0, le=50)
    summarize: bool = False
    summarizeAfterTurns: int = Field(default=12, ge=4, le=100)
    retentionDays: int = Field(default=30, ge=1, le=365)


class DeploymentConfig(Strict):
    runtimeClass: Literal["local", "isolated_worker"] = "local"
    cpuLimit: str = "1"
    memoryLimit: str = "1Gi"
    networkPolicy: Literal["deny_all_except_allowlist"] = "deny_all_except_allowlist"
    egressAllowlist: list[str] = Field(default_factory=list)
    workloadIdentity: str | None = None
    secretsScope: str | None = None


class AgentSpecification(Strict):
    workspaceId: str
    assistantId: str
    version: int = Field(default=1, ge=1)
    name: str = Field(max_length=100)
    description: str = Field(default="", max_length=500)
    status: AgentStatus = AgentStatus.DRAFT
    requirements: AgentRequirements = Field(default_factory=AgentRequirements)
    workflow: WorkflowDefinition
    knowledge: KnowledgeConfig | None = None
    toolIds: list[str] = Field(default_factory=list, max_length=30)
    modelConfig: ModelConfig = Field(default_factory=ModelConfig)
    memoryConfig: MemoryConfig = Field(default_factory=MemoryConfig)
    policies: ExecutionPolicy = Field(default_factory=ExecutionPolicy)
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)
    intents: list[IntentSpec] = Field(default_factory=list, max_length=15)
    slots: list[SlotSpec] = Field(default_factory=list, max_length=20)
    specHash: str | None = None  # set when prepared for publication; verified on every run
    def canonical_hash(self) -> str:
        body = self.model_dump(mode="json", exclude={"status", "specHash"})
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ValidationIssue(Strict):
    code: str
    message: str
    nodeId: str | None = None
    severity: Literal["error", "warning"] = "error"


class ValidationReport(Strict):
    valid: bool
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)


class ActionApproval(Strict):
    approvalId: str
    workspaceId: str
    agentRunId: str
    toolId: str
    nodeId: str
    actionHash: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    expiresAt: datetime
    reviewedBy: str | None = None
    summary: dict[str, Any] = Field(default_factory=dict)  # redacted, human-readable description of the action


class AgentRun(Strict):
    runId: str
    workspaceId: str
    assistantId: str
    knowledgeBaseId: str
    conversationId: str
    agentSpecId: str
    agentVersion: int
    knowledgeVersion: int
    status: RunStatus
    stepCount: int = 0
    toolCallCount: int = 0
    usage: dict[str, int] = Field(default_factory=dict)
    sandbox: bool = False
    createdAt: datetime | None = None
    updatedAt: datetime | None = None


# --------------------------------------------------------------------------- API models
class RunMessage(Strict):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class AgentTestCase(Strict):
    __test__ = False
    name: str = Field(max_length=100)
    messages: list[RunMessage] = Field(min_length=1, max_length=20)
    expectIntent: str | None = None
    expectStatus: RunStatus | None = None
    expectResponseContains: list[str] = Field(default_factory=list)
    expectToolIds: list[str] = Field(default_factory=list)
    approveWith: Literal["approved", "denied"] | None = None  # auto-decide approvals in the sandbox


class TestCaseResult(Strict):
    __test__ = False
    name: str
    passed: bool
    status: str
    response: str | None = None
    failures: list[str] = Field(default_factory=list)
    toolsCalled: list[str] = Field(default_factory=list)
    intent: str | None = None
    steps: int = 0
