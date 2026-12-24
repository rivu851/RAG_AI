"""Create the MongoDB indexes RAGBOT_AI needs, including the Atlas Vector Search index.

    python scripts/create_atlas_indexes.py --print-only      # emit JSON to paste into the Atlas UI
    python scripts/create_atlas_indexes.py                   # create regular + vector index
    python scripts/create_atlas_indexes.py --lexical         # also create the Atlas Search (keyword) index
    python scripts/create_atlas_indexes.py --wait 120         # wait until the search indexes are queryable

Needs MONGODB_URI (an Atlas cluster: M10+ or a free/shared tier that supports Atlas Search).
The vector index covers `chunks.embedding` (cosine, EMBEDDING_DIMENSION dims) and filter fields
workspaceId, knowledgeBaseId, knowledgeVersion, embeddingModel.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymongo import MongoClient  # noqa: E402
from pymongo.operations import SearchIndexModel  # noqa: E402

from app.config.settings import Settings  # noqa: E402
from app.repositories.indexes import ensure_indexes, lexical_index_definition, vector_index_definition  # noqa: E402

LEXICAL_NAME_DEFAULT = "ragbot_text_index"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print-only", action="store_true", help="print index definitions and exit (no database access)")
    ap.add_argument("--lexical", action="store_true", help="also create the Atlas Search keyword index")
    ap.add_argument("--wait", type=int, default=0, metavar="SECONDS", help="wait for search indexes to become queryable")
    args = ap.parse_args()

    s = Settings()
    vec_def = vector_index_definition(s.embedding_dim)
    lex_name = s.lexical_search_index or LEXICAL_NAME_DEFAULT
    if args.print_only:
        print(json.dumps({
            "collection": "chunks",
            "vectorSearchIndex": {"name": s.mongodb_vector_index, "type": "vectorSearch", "definition": vec_def},
            "searchIndex": {"name": lex_name, "type": "search", "definition": lexical_index_definition()},
        }, indent=2))
        return 0

    if s.mongodb_uri is None:
        print("MONGODB_URI is not set", file=sys.stderr)
        return 2
    client = MongoClient(s.mongodb_uri.get_secret_value(), serverSelectionTimeoutMS=8000)
    db = client[s.mongodb_db_name]
    db.command("ping")
    print("regular indexes:", ensure_indexes(db))

    chunks = db["chunks"]
    existing = {i["name"] for i in chunks.list_search_indexes()}
    wanted = [(s.mongodb_vector_index, "vectorSearch", vec_def)]
    if args.lexical:
        wanted.append((lex_name, "search", lexical_index_definition()))
    for name, kind, definition in wanted:
        if name in existing:
            print(f"search index '{name}' already exists (update it in Atlas if the definition changed)")
            continue
        chunks.create_search_index(SearchIndexModel(definition=definition, name=name, type=kind))
        print(f"created {kind} index '{name}'")

    if args.wait:
        deadline = time.time() + args.wait
        names = {n for n, _, _ in wanted}
        while time.time() < deadline:
            status = {i["name"]: i.get("queryable") for i in chunks.list_search_indexes() if i["name"] in names}
            if len(status) == len(names) and all(status.values()):
                print("all search indexes are queryable")
                return 0
            time.sleep(5)
        print("timed out waiting for indexes; check Atlas UI", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
