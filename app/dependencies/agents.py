"""FastAPI dependency: lazily builds the AgentPipeline (tests can pre-set app.state.agent_pipeline)."""

from __future__ import annotations

import threading

from fastapi import Request

from app.agentic.agent_pipeline import AgentPipeline
from app.dependencies.pipeline import get_pipeline
from app.services.agent_factory import build_agent_pipeline

_lock = threading.Lock()


def get_agent_pipeline(request: Request) -> AgentPipeline:
    state = request.app.state
    if getattr(state, "agent_pipeline", None) is None:
        rag = get_pipeline(request)
        with _lock:
            if getattr(state, "agent_pipeline", None) is None:
                state.agent_pipeline = build_agent_pipeline(state.settings, rag, mongo=state.mongo)
    return state.agent_pipeline
