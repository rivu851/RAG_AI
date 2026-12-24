"""CRM adapters.

`MockCRMAdapter` is an in-memory store for local development and tests.
`CRMProvider` is the extension point for a real integration (HubSpot, Salesforce, ...). No real CRM
provider is implemented in this repository: until one is registered, real CRM tools fail closed."""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from typing import Any

from app.agentic.tools.base import AdapterContext, ToolAdapter, ToolOutcome
from app.schemas.agent import ToolDefinition
from app.utils.exceptions import ConfigurationError, ToolError


class CRMProvider(ABC):
    @abstractmethod
    def search_customers(self, ws: str, query: str, limit: int) -> list[dict]: ...
    @abstractmethod
    def get_customer(self, ws: str, customer_id: str) -> dict | None: ...
    @abstractmethod
    def create_lead(self, ws: str, lead: dict, idempotency_key: str | None) -> dict: ...
    @abstractmethod
    def update_record(self, ws: str, record_id: str, fields: dict, idempotency_key: str | None) -> dict: ...


class InMemoryCRM(CRMProvider):
    def __init__(self) -> None:
        self.customers: dict[str, dict[str, dict]] = {}  # ws -> id -> record
        self.leads: dict[str, list[dict]] = {}
        self._ids = itertools.count(1)
        self._idem: dict[tuple[str, str], dict] = {}

    def add_customer(self, ws: str, customer_id: str, **fields: Any) -> None:
        self.customers.setdefault(ws, {})[customer_id] = {"id": customer_id, **fields}

    def search_customers(self, ws, query, limit):
        q = query.lower()
        return [c for c in self.customers.get(ws, {}).values() if q in " ".join(str(v) for v in c.values()).lower()][:limit]

    def get_customer(self, ws, customer_id):
        return self.customers.get(ws, {}).get(customer_id)

    def create_lead(self, ws, lead, idempotency_key):
        if idempotency_key and (ws, idempotency_key) in self._idem:
            return self._idem[(ws, idempotency_key)]
        rec = {"leadId": f"lead_{next(self._ids)}", **lead}
        self.leads.setdefault(ws, []).append(rec)
        if idempotency_key:
            self._idem[(ws, idempotency_key)] = rec
        return rec

    def update_record(self, ws, record_id, fields, idempotency_key):
        rec = self.customers.get(ws, {}).get(record_id)
        if rec is None:
            raise ToolError("Record not found")
        rec.update(fields)
        return {"id": record_id, "updated": sorted(fields)}


class CRMAdapter(ToolAdapter):
    """Operations: search_customers | get_customer | create_lead | update_record.
    tool.config: exposedFields (what get/search may return), allowedUpdateFields, leadFields."""

    adapter_type = "crm"

    def __init__(self, provider: CRMProvider | None = None, *, mock: bool = False) -> None:
        self.provider, self.is_mock = provider, mock

    def _p(self) -> CRMProvider:
        if self.provider is None:
            raise ConfigurationError("No CRM provider is configured")
        return self.provider

    @staticmethod
    def _project(rec: dict, tool: ToolDefinition) -> dict:
        exposed = tool.config.get("exposedFields")
        return {k: v for k, v in rec.items() if not exposed or k in exposed or k == "id"}

    def execute(self, tool, args, ctx):
        ws, op = ctx.workspace_id, tool.operation
        if op == "search_customers":
            rows = self._p().search_customers(ws, str(args["query"]), min(int(args.get("limit", 5)), 20))
            return ToolOutcome({"results": [self._project(r, tool) for r in rows], "count": len(rows)})
        if op == "get_customer":
            rec = self._p().get_customer(ws, str(args["customerId"]))
            return ToolOutcome({"found": rec is not None, "customer": self._project(rec, tool) if rec else None})
        if op == "create_lead":
            allowed = tool.config.get("leadFields")
            lead = {k: v for k, v in args.items() if not allowed or k in allowed}
            rec = self._p().create_lead(ws, lead, ctx.idempotency_key)
            return ToolOutcome({"created": True, "leadId": rec["leadId"]}, side_effect_performed=True)
        if op == "update_record":
            allowed = set(tool.config.get("allowedUpdateFields") or [])
            fields = dict(args.get("fields") or {})
            bad = [k for k in fields if k not in allowed]
            if bad:
                raise ToolError(f"Fields not permitted for update: {', '.join(bad)}")
            out = self._p().update_record(ws, str(args["recordId"]), fields, ctx.idempotency_key)
            return ToolOutcome({"updated": True, **out}, side_effect_performed=True)
        raise ToolError(f"Unsupported CRM operation '{op}'")
