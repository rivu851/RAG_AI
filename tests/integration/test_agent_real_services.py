"""REAL-service tests for the agentic layer. Each is skipped (=> UNVERIFIED) unless its infrastructure is available.
Run `pytest -rs tests/integration/test_agent_real_services.py` to see why anything was skipped.

  * Gemini          : GEMINI_API_KEY + LLM_MODEL         -> requirement analysis + structured output on the real provider
  * MongoDB         : MONGODB_URI + RAGBOT_TEST_MONGO=1  -> LangGraph interrupt/resume against REAL MongoDB checkpoint collections
                      (uses a throw-away database `ragbot_agent_it_<random>` that is dropped afterwards)
  * Atlas retrieval : MONGODB_URI + RAGBOT_TEST_ATLAS=1 + indexes created (see scripts/create_atlas_indexes.py)
  * Redis / Celery  : reachable REDIS_URL                -> Celery broker connection (task round-trip needs a running worker)
"""

import os
import uuid

import pytest

from app.config.settings import Settings

MONGO = bool(os.getenv("MONGODB_URI")) and os.getenv("RAGBOT_TEST_MONGO") == "1"
ATLAS = bool(os.getenv("MONGODB_URI")) and os.getenv("RAGBOT_TEST_ATLAS") == "1"


def _redis_up() -> bool:
    try:
        import redis

        redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"), socket_connect_timeout=1).ping()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not (os.getenv("GEMINI_API_KEY") and os.getenv("LLM_MODEL")), reason="UNVERIFIED: GEMINI_API_KEY / LLM_MODEL not set")
def test_real_gemini_requirement_analysis_returns_valid_structured_output():
    from app.agentic.factory import requirement_analyzer
    from app.config.llm_config import get_llm_provider

    req = requirement_analyzer.analyze(get_llm_provider(Settings()), "We sell shoes online. Build an agent that answers shipping and returns questions from our help centre and hands unanswered questions to a human.")
    assert req.businessObjective and req.intents


@pytest.mark.skipif(not MONGO, reason="UNVERIFIED: set MONGODB_URI and RAGBOT_TEST_MONGO=1 to test real MongoDB checkpoints")
def test_real_mongodb_checkpoint_interrupt_and_resume_across_graph_instances():
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt
    from pymongo import MongoClient

    from app.agentic.memory.checkpoint_store import CHECKPOINT_COLLECTION, WRITES_COLLECTION, PortableMongoSaver

    class S(TypedDict, total=False):
        x: int
        answer: str

    def build(saver):
        g = StateGraph(S)
        g.add_node("a", lambda s: {"x": 1})
        g.add_node("b", lambda s: {"answer": interrupt({"ask": "approve?"})})
        g.add_edge(START, "a"); g.add_edge("a", "b"); g.add_edge("b", END)
        return g.compile(checkpointer=saver)

    client = MongoClient(os.environ["MONGODB_URI"], serverSelectionTimeoutMS=5000)
    name = f"ragbot_agent_it_{uuid.uuid4().hex[:8]}"
    try:
        mk = lambda: PortableMongoSaver(client, db_name=name, checkpoint_collection_name=CHECKPOINT_COLLECTION, writes_collection_name=WRITES_COLLECTION, ttl=3600)
        cfg = {"configurable": {"thread_id": "ws:as:conv:run"}}
        build(mk()).invoke({}, cfg)
        assert build(mk()).get_state(cfg).next == ("b",)  # a NEW saver/graph (i.e. a restarted worker) sees the paused run
        assert build(mk()).invoke(Command(resume="yes"), cfg)["answer"] == "yes"
        assert client[name][CHECKPOINT_COLLECTION].count_documents({}) > 0
    finally:
        client.drop_database(name)


@pytest.mark.skipif(not ATLAS, reason="UNVERIFIED: set MONGODB_URI (Atlas) and RAGBOT_TEST_ATLAS=1; run scripts/create_atlas_indexes.py first")
def test_real_atlas_retrieval_through_the_agent_rag_tool():
    from app.agentic.tools.rag_tool import RagTool
    from app.schemas.tenant import TenantContext
    from app.services.pipeline_factory import build_pipeline

    pipeline = build_pipeline(Settings())
    tenant = TenantContext(workspaceId="it_ws", assistantId="it_as", knowledgeBaseId=f"it_kb_{uuid.uuid4().hex[:6]}")
    res = RagTool(pipeline).retrieve_only(tenant, "anything")  # empty KB: must return a clean "no evidence", not an error
    assert res.status in ("no_evidence", "retrieved")


@pytest.mark.skipif(not _redis_up(), reason="UNVERIFIED: no reachable Redis at REDIS_URL")
def test_real_celery_broker_connection():
    from app.workers.celery_app import celery_app

    with celery_app.connection_for_write() as conn:
        conn.ensure_connection(max_retries=1)
