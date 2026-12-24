"""Tenant-scoped repository base.

A repository cannot be constructed without a TenantContext, and every query /
write is forced through the tenant filter:
  * reads:   {"$and": [caller_filter, tenant_filter]} — the caller cannot widen it
  * inserts: tenant fields are stamped; caller-supplied values must match or are rejected
  * updates: tenant fields can never be modified
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from pymongo.collection import Collection
from pymongo.database import Database

from app.schemas.tenant import TENANT_FIELDS, TenantContext
from app.utils.exceptions import TenantScopeError

_UPDATE_OPS_WITH_FIELDS = ("$set", "$unset", "$setOnInsert", "$inc", "$rename", "$push", "$addToSet")


class TenantRepository:
    collection_name: str = ""
    # Tenant fields enforced on reads/inserts. Knowledge data is shared by every
    # assistant of a knowledge base, so KnowledgeRepository narrows this.
    scope_fields: tuple[str, ...] = TENANT_FIELDS

    def __init__(self, db: Database, tenant: TenantContext) -> None:
        if not isinstance(tenant, TenantContext):
            raise TenantScopeError("A TenantContext is mandatory for repository access")
        if not self.collection_name:
            raise NotImplementedError(f"{type(self).__name__}.collection_name must be set")
        self._col: Collection = db[self.collection_name]
        self._tenant = tenant

    @property
    def tenant(self) -> TenantContext:
        return self._tenant

    # -- helpers -----------------------------------------------------------
    @property
    def scope_filter(self) -> dict[str, str]:
        full = self._tenant.as_filter()
        return {k: full[k] for k in self.scope_fields}

    def _scoped(self, flt: Mapping[str, Any] | None) -> dict[str, Any]:
        tenant_filter = self.scope_filter
        if not flt:
            return tenant_filter
        return {"$and": [dict(flt), tenant_filter]}

    def _check_doc(self, doc: Mapping[str, Any]) -> dict[str, Any]:
        full = self._tenant.as_filter()
        for key in TENANT_FIELDS:
            if key in doc and doc[key] != full[key]:
                raise TenantScopeError(f"Document {key} does not match the active tenant")
        return {**doc, **self.scope_filter}

    def _check_update(self, update: Mapping[str, Any]) -> None:
        for op, fields in update.items():
            if not op.startswith("$"):
                raise TenantScopeError("Replacement-style updates are not allowed; use operators")
            if op in _UPDATE_OPS_WITH_FIELDS and isinstance(fields, Mapping):
                for key in fields:
                    if key.split(".")[0] in TENANT_FIELDS:
                        raise TenantScopeError(f"Tenant field {key} is immutable")
                    if op == "$rename" and fields[key].split(".")[0] in TENANT_FIELDS:
                        raise TenantScopeError("Tenant field is immutable")

    # -- operations --------------------------------------------------------
    def insert_one(self, doc: Mapping[str, Any]) -> Any:
        return self._col.insert_one(self._check_doc(doc)).inserted_id

    def insert_many(self, docs: list[Mapping[str, Any]]) -> list[Any]:
        return self._col.insert_many([self._check_doc(d) for d in docs]).inserted_ids

    def find_one(self, flt: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any] | None:
        return self._col.find_one(self._scoped(flt), **kwargs)

    def find(
        self, flt: Mapping[str, Any] | None = None, *, limit: int = 100, skip: int = 0, **kwargs: Any
    ) -> Iterator[dict[str, Any]]:
        return iter(self._col.find(self._scoped(flt), skip=skip, limit=limit, **kwargs))

    def count(self, flt: Mapping[str, Any] | None = None) -> int:
        return self._col.count_documents(self._scoped(flt))

    def update_one(self, flt: Mapping[str, Any], update: Mapping[str, Any]) -> int:
        self._check_update(update)
        return self._col.update_one(self._scoped(flt), dict(update)).modified_count

    def update_many(self, flt: Mapping[str, Any], update: Mapping[str, Any]) -> int:
        self._check_update(update)
        return self._col.update_many(self._scoped(flt), dict(update)).modified_count

    def find_one_and_update(self, flt: Mapping[str, Any], update: Mapping[str, Any], *, return_new: bool = True):
        self._check_update(update)
        from pymongo import ReturnDocument

        return self._col.find_one_and_update(
            self._scoped(flt),
            dict(update),
            return_document=ReturnDocument.AFTER if return_new else ReturnDocument.BEFORE,
        )

    def delete_one(self, flt: Mapping[str, Any]) -> int:
        return self._col.delete_one(self._scoped(flt)).deleted_count

    def delete_many(self, flt: Mapping[str, Any]) -> int:
        # An empty filter still only deletes within the tenant scope.
        return self._col.delete_many(self._scoped(flt)).deleted_count
