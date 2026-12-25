"""Publication safety: replaced knowledge stays queryable for older versions; unfinished jobs stay invisible."""

from __future__ import annotations

import pytest

from app.rag.retrieval.vector_search import LIVE
from app.services.knowledge_version import BackendVersionResolver
from app.utils.exceptions import NotFoundError, ServiceUnavailableError
from tests.fixtures.support import CORPUS, SHIPPING_Q, TENANT, build_env, ingest_text

NEW = CORPUS.replace("five business days", "three business days")


def _texts(env, **kw):
    result, _, _ = env.pipeline.retrieve(TENANT, SHIPPING_Q, **kw)
    return " ".join(c.text for c in result.chunks)


def _lagging_env():
    env = build_env()
    env.pipeline.versions = BackendVersionResolver(env.db, env.pipeline.backend)
    sid, res = ingest_text(env)
    env.backend.active_versions["kb_1"] = res.knowledge_version
    return env, str(sid)


def test_update_keeps_serving_old_text_until_backend_advances():
    env, sid = _lagging_env()
    _, res = ingest_text(env, NEW, source_id=sid)
    old = _texts(env)
    assert "five business" in old and "three business" not in old
    env.backend.active_versions["kb_1"] = res.knowledge_version
    new = _texts(env)
    assert "three business" in new and "five business" not in new


def test_superseded_rows_are_purged_only_after_backend_advances():
    env, sid = _lagging_env()
    env.pipeline.settings.superseded_retention_seconds = 0
    env.pipeline.settings.agent_approval_ttl_seconds = 0
    _, res = ingest_text(env, NEW, source_id=sid)
    ingest_text(env, "Parking is free for visitors.", name="Other")
    assert env.db["chunks"].count_documents({"retiredVersion": {"$lt": LIVE}}) > 0
    env.backend.active_versions["kb_1"] = res.knowledge_version
    ingest_text(env, "Offices close at six.", name="Third")
    assert env.db["chunks"].count_documents({"retiredVersion": {"$lt": LIVE}}) == 0


def test_second_job_cannot_publish_while_first_is_writing():
    env = build_env()
    env.pipeline.settings.knowledge_lock_wait_seconds = 0
    ix = env.pipeline.indexer(TENANT)
    with ix._publish_lock():
        with pytest.raises(ServiceUnavailableError):
            ingest_text(env)
    assert env.db["chunks"].count_documents({}) == 0
    ingest_text(env)
    assert "five business" in _texts(env)


def test_leftovers_of_a_killed_job_never_become_visible():
    env, sid = _lagging_env()
    ix = env.pipeline.indexer(TENANT)
    dead = ix.state.allocate_version()
    row = env.db["chunks"].find_one({})
    row.pop("_id")
    env.db["chunks"].insert_one({**row, "text": "HALF WRITTEN standard shipping", "knowledgeVersion": dead})
    env.db["chunks"].update_many({"knowledgeVersion": {"$lt": dead}}, {"$set": {"retiredVersion": dead}})
    _, res = ingest_text(env, "Parking is free for visitors.", name="Other")
    env.backend.active_versions["kb_1"] = res.knowledge_version
    text = _texts(env)
    assert "HALF WRITTEN" not in text and "five business" in text


def test_source_deleted_during_indexing_is_not_published():
    env = build_env()
    original = env.embedder.embed_documents

    def delete_then_embed(texts):
        env.db["sources"].delete_many({})
        return original(texts)

    env.embedder.embed_documents = delete_then_embed
    with pytest.raises(NotFoundError):
        ingest_text(env)
    assert env.db["chunks"].count_documents({}) == 0


def test_delete_removes_content_at_older_versions_too():
    env, sid = _lagging_env()
    ingest_text(env, NEW, source_id=sid)
    env.pipeline.delete_source(TENANT, sid)
    assert _texts(env) == ""
