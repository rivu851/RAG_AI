"""Authorized tool registry: platform tools + workspace tools from the backend-owned `tools` collection.

The registry is the ONLY source of executable tools; LLM output can reference ids but never
define tools. Schemas for arguments/results are enforced here with JSON Schema."""

from __future__ import annotations

from typing import Any

import jsonschema
from bson import ObjectId
from pymongo.database import Database

from app.schemas.agent import ToolDefinition
from app.utils.exceptions import AppError, NotFoundError

PLATFORM = "platform"

RAG_SEARCH = ToolDefinition(
    toolId="rag_search", workspaceId=PLATFORM, name="Knowledge search", adapterType="rag", operation="retrieve",
    description="Read-only retrieval of grounded passages from the workspace knowledge base.",
    inputSchema={"type": "object", "required": ["query"], "additionalProperties": False,
                 "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 2000}, "topK": {"type": "integer", "minimum": 1, "maximum": 20}}},
    outputSchema={"type": "object", "required": ["passages"], "properties": {"passages": {"type": "array"}}},
    requiredScopes=["knowledge:read"], riskLevel="low", requiresApproval=False, sideEffects=False,
)


def validate_json(schema: dict, instance: Any, what: str) -> None:
    try:
        jsonschema.Draft202012Validator(schema).validate(instance)
    except jsonschema.ValidationError as exc:
        path = ".".join(str(p) for p in exc.absolute_path) or "(root)"
        raise InvalidToolPayload(f"{what} invalid at {path}: {exc.message[:200]}") from exc
    except jsonschema.SchemaError as exc:
        raise InvalidToolPayload(f"{what} schema is invalid: {exc.message[:200]}") from exc


class InvalidToolPayload(AppError):
    status_code, code = 422, "invalid_tool_payload"


def doc_to_tool(doc: dict) -> ToolDefinition:
    """Map a backend `tools` document (spec field names) to a ToolDefinition."""
    d = dict(doc)
    d["toolId"] = d.get("toolId") or str(d["_id"])
    d["requiredScopes"] = d.pop("requiredScopes", None) or d.pop("scopes", []) or []
    d.pop("scopes", None)
    for k in ("_id", "createdAt", "updatedAt"):
        d.pop(k, None)
    d["workspaceId"] = str(d["workspaceId"])
    return ToolDefinition.model_validate(d)


class ToolRegistry:
    def __init__(self, db: Database | None = None, extra: list[ToolDefinition] | None = None) -> None:
        self._db = db
        self._static: dict[tuple[str, str], ToolDefinition] = {(PLATFORM, RAG_SEARCH.toolId): RAG_SEARCH}
        for t in extra or []:
            self._static[(t.workspaceId, t.toolId)] = t

    def register_static(self, tool: ToolDefinition) -> None:
        self._static[(tool.workspaceId, tool.toolId)] = tool

    def get(self, workspace_id: str, tool_id: str) -> ToolDefinition:
        """Workspace tool wins over a platform tool of the same id; other workspaces' tools never resolve."""
        for scope in (workspace_id, PLATFORM):
            if (scope, tool_id) in self._static:
                return self._static[(scope, tool_id)]
        if self._db is not None:
            q: list[dict] = [{"toolId": tool_id}]
            if ObjectId.is_valid(tool_id):
                q.append({"_id": ObjectId(tool_id)})
            doc = self._db["tools"].find_one({"workspaceId": workspace_id, "$or": q})  # always workspace-scoped
            if doc:
                return doc_to_tool(doc)
        raise NotFoundError(f"Tool '{tool_id}' is not registered for this workspace")

    def list(self, workspace_id: str, *, include_disabled: bool = False) -> list[ToolDefinition]:
        out: dict[str, ToolDefinition] = {}
        for (scope, tid), t in self._static.items():
            if scope in (PLATFORM, workspace_id):
                out[tid] = t
        if self._db is not None:
            for doc in self._db["tools"].find({"workspaceId": workspace_id}):
                try:
                    t = doc_to_tool(doc)
                except Exception:  # a malformed backend record must not break listing
                    continue
                out[t.toolId] = t
        return [t for t in sorted(out.values(), key=lambda t: t.toolId) if include_disabled or t.enabled]

    @staticmethod
    def validate_args(tool: ToolDefinition, args: dict) -> None:
        validate_json(tool.inputSchema, args, f"arguments for {tool.toolId}")

    @staticmethod
    def validate_output(tool: ToolDefinition, output: Any) -> None:
        validate_json(tool.outputSchema, output, f"result of {tool.toolId}")

    @staticmethod
    def validate_definition(tool: ToolDefinition) -> list[str]:
        """Static sanity checks for POST /internal/tools/validate."""
        problems: list[str] = []
        for name, schema in (("inputSchema", tool.inputSchema), ("outputSchema", tool.outputSchema)):
            try:
                jsonschema.Draft202012Validator.check_schema(schema)
            except jsonschema.SchemaError as exc:
                problems.append(f"{name} is not a valid JSON Schema: {exc.message[:150]}")
        if tool.sideEffects and not tool.requiresApproval and tool.riskLevel == "high":
            problems.append("high-risk side-effecting tools must set requiresApproval=true")
        if tool.adapterType == "rest_api":
            cfg = tool.config
            if not cfg.get("mockHandler") and not (cfg.get("baseUrl") and cfg.get("method") and cfg.get("path")):
                problems.append("rest_api tools need config.baseUrl, config.method and config.path (or config.mockHandler)")
            if cfg.get("baseUrl") and not str(cfg["baseUrl"]).startswith("https://"):
                problems.append("rest_api baseUrl must use https")
        if any(k.lower() in ("password", "apikey", "api_key", "token", "secret", "authorization") for k in tool.config):
            problems.append("config must not contain credentials; use credentialRef")
        if tool.sideEffects and tool.retryPolicy.maxAttempts > 1 and not tool.supportsIdempotencyKey:
            problems.append("side-effecting tools without idempotency-key support must not retry (maxAttempts=1)")
        return problems
