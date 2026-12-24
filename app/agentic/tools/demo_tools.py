"""Mock tool catalog + adapters for LOCAL DEVELOPMENT AND TESTS ONLY (never installed when APP_ENV is staging/production)."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.agentic.tools.api_tool import MockRestAdapter
from app.agentic.tools.crm_tool import CRMAdapter, InMemoryCRM
from app.agentic.tools.email_tool import EmailAdapter, MockEmailProvider
from app.schemas.agent import RetryPolicy, ToolDefinition

MOCK_ORDERS = {
    "ORD-1001": {"email": "alice@example.com", "status": "Shipped", "eta": "2 business days", "carrier": "UPS"},
    "ORD-1002": {"email": "bob@example.com", "status": "Processing", "eta": "5 business days", "carrier": "pending"},
}


@dataclass
class MockStack:
    crm: InMemoryCRM = field(default_factory=InMemoryCRM)
    email: MockEmailProvider = field(default_factory=MockEmailProvider)
    rest: MockRestAdapter = field(default_factory=MockRestAdapter)

    def __post_init__(self) -> None:
        def orders_lookup(args: dict, ws: str) -> dict:
            o = MOCK_ORDERS.get(str(args["order_id"]).upper())
            if o is None:
                return {"found": False, "verified": False}
            if o["email"].lower() != str(args["email"]).lower():
                return {"found": True, "verified": False}  # never reveals details to an unverified requester
            return {"found": True, "verified": True, "status": o["status"], "eta": o["eta"], "carrier": o["carrier"]}

        self.rest.register("orders_lookup", orders_lookup)

    @property
    def adapters(self) -> dict:
        return {"crm": CRMAdapter(self.crm, mock=True), "email": EmailAdapter(self.email, mock=True), "rest_api": self.rest}


def demo_tools(workspace_id: str, *, lead_requires_approval: bool = True) -> list[ToolDefinition]:
    return [
        ToolDefinition(
            toolId="order_lookup", workspaceId=workspace_id, name="Order status lookup", adapterType="rest_api", operation="lookup_order",
            description="Look up an order's status after verifying the customer's email matches the order.",
            inputSchema={"type": "object", "required": ["order_id", "email"], "additionalProperties": False,
                         "properties": {"order_id": {"type": "string", "maxLength": 30}, "email": {"type": "string", "maxLength": 200}}},
            outputSchema={"type": "object", "required": ["found", "verified"], "properties": {"found": {"type": "boolean"}, "verified": {"type": "boolean"},
                          "status": {"type": "string"}, "eta": {"type": "string"}, "carrier": {"type": "string"}}},
            requiredScopes=["orders:read"], riskLevel="low", config={"mock": True, "mockHandler": "orders_lookup"},
            retryPolicy=RetryPolicy(maxAttempts=2), sandboxResponse={"found": True, "verified": True, "status": "Shipped", "eta": "2 business days", "carrier": "UPS"},
        ),
        ToolDefinition(
            toolId="create_lead", workspaceId=workspace_id, name="Create CRM lead", adapterType="crm", operation="create_lead",
            description="Create a sales lead in the CRM from details the visitor provided with consent.",
            inputSchema={"type": "object", "required": ["name", "email", "consent"], "additionalProperties": False,
                         "properties": {"name": {"type": "string", "maxLength": 200}, "email": {"type": "string", "maxLength": 200}, "phone": {"type": "string", "maxLength": 40},
                                        "consent": {"const": True}}},
            outputSchema={"type": "object", "required": ["created", "leadId"], "properties": {"created": {"type": "boolean"}, "leadId": {"type": "string"}}},
            requiredScopes=["crm:write"], riskLevel="medium", requiresApproval=lead_requires_approval, sideEffects=True, supportsIdempotencyKey=True,
            config={"mock": True, "leadFields": ["name", "email", "phone", "consent"]}, retryPolicy=RetryPolicy(maxAttempts=2),
        ),
        ToolDefinition(
            toolId="crm_search", workspaceId=workspace_id, name="Search customers", adapterType="crm", operation="search_customers",
            description="Search customer records by name or email.",
            inputSchema={"type": "object", "required": ["query"], "additionalProperties": False, "properties": {"query": {"type": "string", "maxLength": 200}, "limit": {"type": "integer", "maximum": 20}}},
            outputSchema={"type": "object", "required": ["results"], "properties": {"results": {"type": "array"}, "count": {"type": "integer"}}},
            requiredScopes=["crm:read"], config={"mock": True, "exposedFields": ["name", "company"]},
        ),
        ToolDefinition(
            toolId="send_email", workspaceId=workspace_id, name="Send email", adapterType="email", operation="send",
            description="Send an email to a customer.",
            inputSchema={"type": "object", "required": ["to", "subject", "body"], "additionalProperties": False,
                         "properties": {"to": {"type": "string"}, "subject": {"type": "string", "maxLength": 200}, "body": {"type": "string", "maxLength": 5000}}},
            outputSchema={"type": "object", "required": ["sent"], "properties": {"sent": {"type": "boolean"}, "messageId": {"type": "string"}}},
            requiredScopes=["email:send"], riskLevel="high", requiresApproval=True, sideEffects=True, supportsIdempotencyKey=True, config={"mock": True},
        ),
    ]
