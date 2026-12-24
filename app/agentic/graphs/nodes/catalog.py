"""Allowed config keys per node type (anything else is rejected by the validator) and template helpers."""

from __future__ import annotations

import re
from typing import Any

from app.agentic.graphs.conditions import resolve_path
from app.schemas.agent import NodeType, STATE_PATH

NODE_CONFIG_KEYS: dict[NodeType, set[str]] = {
    NodeType.INPUT_VALIDATION: set(),
    NodeType.INTENT_CLASSIFIER: {"minConfidence"},
    NodeType.SLOT_COLLECTION: {"slots", "consentText"},
    NodeType.LLM_REASONING: {"instruction", "outputVar"},
    NodeType.PLANNER: {"options", "outputVar"},
    NodeType.ROUTER: set(),
    NodeType.RAG: {"mode", "topK", "retrievalMode", "outputVar", "queryTemplate"},
    NodeType.TOOL: set(),
    NodeType.MEMORY_RETRIEVAL: set(),
    NodeType.STATE_UPDATE: {"set"},
    NodeType.HUMAN_APPROVAL: {"action", "reason", "ttlSeconds"},
    NodeType.OUTPUT_VALIDATION: {"maxChars"},
    NodeType.RESPONSE: {"source", "template", "instruction"},
    NodeType.HUMAN_ESCALATION: {"reason", "message"},
    NodeType.ERROR_HANDLER: {"message"},
    NodeType.SUBGRAPH: set(),
    NodeType.TERMINAL: set(),
}

_PLACEHOLDER = re.compile(r"\{([^{}]{1,120})\}")


def template_paths(template: str) -> list[str]:
    return _PLACEHOLDER.findall(template or "")


def render_template(template: str, state: dict[str, Any]) -> str:
    def sub(m: re.Match) -> str:
        path = m.group(1)
        if not STATE_PATH.match(path):
            return ""
        val = resolve_path(state, path)
        if val is None:
            return ""
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        return str(val)[:500]

    return _PLACEHOLDER.sub(sub, template)
