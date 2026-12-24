"""Common tenant context. Every tenant-owned operation requires all three ids."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Restrictive charset: rules out Mongo operator injection ("$ne", dotted paths, ...).
TenantId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_\-:]+$"),
]

TENANT_FIELDS: tuple[str, ...] = ("workspaceId", "assistantId", "knowledgeBaseId")


class TenantContext(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)

    workspace_id: TenantId = Field(alias="workspaceId")
    assistant_id: TenantId = Field(alias="assistantId")
    knowledge_base_id: TenantId = Field(alias="knowledgeBaseId")

    def as_filter(self) -> dict[str, str]:
        return {
            "workspaceId": self.workspace_id,
            "assistantId": self.assistant_id,
            "knowledgeBaseId": self.knowledge_base_id,
        }
