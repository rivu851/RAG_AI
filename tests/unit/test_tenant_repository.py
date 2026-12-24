import mongomock
import pytest

from app.repositories.base import TenantRepository
from app.schemas.tenant import TenantContext
from app.utils.exceptions import TenantScopeError


class DocsRepo(TenantRepository):
    collection_name = "documents"


def ctx(ws="ws_1", a="as_1", kb="kb_1"):
    return TenantContext(workspaceId=ws, assistantId=a, knowledgeBaseId=kb)


@pytest.fixture
def db():
    return mongomock.MongoClient()["t"]


def test_requires_tenant_context(db):
    with pytest.raises(TenantScopeError):
        DocsRepo(db, None)


def test_insert_stamps_tenant_and_isolates(db):
    a, b = DocsRepo(db, ctx()), DocsRepo(db, ctx(ws="ws_2"))
    a.insert_one({"title": "A"})
    b.insert_one({"title": "B"})
    assert a.count() == 1 and a.find_one()["title"] == "A"
    assert b.find_one()["title"] == "B"
    assert a.find_one()["workspaceId"] == "ws_1"


def test_each_tenant_dimension_isolates(db):
    base = DocsRepo(db, ctx())
    base.insert_one({"n": 1})
    assert DocsRepo(db, ctx(a="as_2")).count() == 0
    assert DocsRepo(db, ctx(kb="kb_2")).count() == 0


def test_cannot_widen_filter_with_or_or_ne(db):
    DocsRepo(db, ctx(ws="ws_2")).insert_one({"title": "other"})
    a = DocsRepo(db, ctx())
    a.insert_one({"title": "mine"})
    assert a.count({"$or": [{"workspaceId": "ws_2"}, {"title": "mine"}]}) == 1
    assert a.find_one({"workspaceId": {"$ne": "x"}, "title": "other"}) is None
    assert len(list(a.find())) == 1


def test_insert_with_foreign_tenant_rejected(db):
    with pytest.raises(TenantScopeError):
        DocsRepo(db, ctx()).insert_one({"workspaceId": "ws_2"})


def test_update_and_delete_are_scoped_and_tenant_fields_immutable(db):
    DocsRepo(db, ctx(ws="ws_2")).insert_one({"title": "x"})
    a = DocsRepo(db, ctx())
    a.insert_one({"title": "x"})
    assert a.update_one({"title": "x"}, {"$set": {"title": "y"}}) == 1
    assert DocsRepo(db, ctx(ws="ws_2")).find_one()["title"] == "x"
    with pytest.raises(TenantScopeError):
        a.update_one({}, {"$set": {"workspaceId": "ws_2"}})
    with pytest.raises(TenantScopeError):
        a.update_one({}, {"title": "replacement"})
    assert a.delete_many({}) == 1
    assert DocsRepo(db, ctx(ws="ws_2")).count() == 1


def test_tenant_ids_reject_operator_injection():
    for bad in ("$ne", "a.b", "", "x" * 200, "a b"):
        with pytest.raises(ValueError):
            ctx(ws=bad)
