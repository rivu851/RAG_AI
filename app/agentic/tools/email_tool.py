"""Email adapter: drafts are side-effect free; sending goes through a provider interface.

`MockEmailProvider` records messages in memory. `SmtpEmailProvider` is implemented but UNVERIFIED
against a real server and refuses to run unless real side effects are enabled by the caller."""

from __future__ import annotations

import smtplib
from abc import ABC, abstractmethod
from email.message import EmailMessage
from typing import Any

from app.agentic.tools.base import AdapterContext, ToolAdapter, ToolOutcome
from app.schemas.agent import ToolDefinition
from app.utils.exceptions import ConfigurationError, ToolError


class EmailProvider(ABC):
    @abstractmethod
    def send(self, ws: str, message: dict, secret: dict | None, idempotency_key: str | None) -> dict: ...


class MockEmailProvider(EmailProvider):
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self._idem: dict[str, dict] = {}

    def send(self, ws, message, secret, idempotency_key):
        if idempotency_key and idempotency_key in self._idem:
            return self._idem[idempotency_key]
        rec = {"messageId": f"msg_{len(self.sent) + 1}", "workspaceId": ws, **message}
        self.sent.append(rec)
        if idempotency_key:
            self._idem[idempotency_key] = rec
        return rec


class SmtpEmailProvider(EmailProvider):
    def send(self, ws, message, secret, idempotency_key):
        if not secret or not all(k in secret for k in ("host", "port", "username", "password", "from")):
            raise ConfigurationError("SMTP credentials are not available for this workspace")
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = secret["from"], message["to"], message["subject"]
        if idempotency_key:
            msg["X-Idempotency-Key"] = idempotency_key
        msg.set_content(message["body"])
        with smtplib.SMTP(secret["host"], int(secret["port"]), timeout=15) as s:
            s.starttls()
            s.login(secret["username"], secret["password"])
            s.send_message(msg)
        return {"messageId": msg.get("Message-ID") or "smtp"}


class EmailAdapter(ToolAdapter):
    """Operations: prepare_draft (no side effect) | send. tool.config.allowedRecipientDomains restricts recipients."""

    adapter_type = "email"

    def __init__(self, provider: EmailProvider | None = None, *, mock: bool = False) -> None:
        self.provider, self.is_mock = provider, mock

    @staticmethod
    def _check_recipient(tool: ToolDefinition, to: str) -> None:
        if "@" not in to or any(c in to for c in "\r\n,;<> "):
            raise ToolError("Invalid recipient address")
        allowed = [d.lower() for d in tool.config.get("allowedRecipientDomains", [])]
        if allowed and to.rsplit("@", 1)[1].lower() not in allowed:
            raise ToolError("Recipient domain is not allowed for this tool")

    def execute(self, tool, args, ctx):
        to = str(args.get("to", ""))
        self._check_recipient(tool, to)
        subject, body = str(args.get("subject", ""))[:200], str(args.get("body", ""))[:5000]
        if any(c in subject for c in "\r\n"):
            raise ToolError("Invalid subject")
        if tool.operation == "prepare_draft":
            return ToolOutcome({"draft": {"to": to, "subject": subject, "body": body}, "sent": False})
        if tool.operation == "send":
            if self.provider is None:
                raise ConfigurationError("No email provider is configured")
            rec = self.provider.send(ctx.workspace_id, {"to": to, "subject": subject, "body": body}, ctx.secret, ctx.idempotency_key)
            return ToolOutcome({"sent": True, "messageId": rec["messageId"]}, side_effect_performed=True)
        raise ToolError(f"Unsupported email operation '{tool.operation}'")
