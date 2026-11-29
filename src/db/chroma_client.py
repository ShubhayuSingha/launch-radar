"""ChromaDB vector store client with diversity-aware review retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

from src.config import settings


COLLECTION_NAME = "steam_reviews"


def get_collection(chroma_path: Path | None = None) -> chromadb.Collection:
    """Open or create the persistent Chroma collection for cleaned Steam reviews."""
    path = chroma_path or settings.chroma_path
    path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(path))
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
    )


def upsert_reviews(
    collection: chromadb.Collection,
    reviews: list[dict[str, Any]],
    batch_size: int = 200,
) -> int:
    """Upsert cleaned reviews into ChromaDB in batches."""
    total = 0
    for i in range(0, len(reviews), batch_size):
        batch = reviews[i : i + batch_size]
        ids = [str(r["recommendation_id"]) for r in batch]
        docs = [r["review_text"][:1500] for r in batch]
        metas = [
            {
                "app_id": int(r["app_id"]),
                "voted_up": bool(r["voted_up"]),
                "votes_up": int(r.get("votes_up", 0)),
                "playtime_hours": float(r.get("playtime_hours", 0.0)),
                "playtime_bucket": str(r.get("playtime_bucket", "<2h")),
                "created_date": str(r.get("created_date", "")),
            }
            for r in batch
        ]
        collection.upsert(ids=ids, documents=docs, metadatas=metas)
        total += len(batch)
    return total


def search_reviews(
    collection: chromadb.Collection,
    query: str,
    app_ids: list[int] | None = None,
    voted_up: bool | None = None,
    playtime_bucket: str | None = None,
    n_results: int = 10,
) -> list[dict[str, Any]]:
    """Semantic search over reviews with metadata filters and simple diversity dedup."""
    clauses: list[dict[str, Any]] = []
    if app_ids:
        clauses.append({"app_id": {"$in": app_ids}})
    if voted_up is not None:
        clauses.append({"voted_up": voted_up})
    if playtime_bucket:
        clauses.append({"playtime_bucket": playtime_bucket})

    where: dict[str, Any] | None = None
    if len(clauses) == 1:
        where = clauses[0]
    elif len(clauses) > 1:
        where = {"$and": clauses}

    fetch_k = min(max(n_results * 3, 15), 50)
    raw = collection.query(
        query_texts=[query],
        n_results=fetch_k,
        where=where,
    )

    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]

    # Prefer helpful, substantive reviews over 0-vote short joke/meme candidates
    candidates = sorted(
        zip(docs, metas),
        key=lambda item: (
            int(item[1].get("votes_up", 0)) > 0,
            int(item[1].get("votes_up", 0)),
            len(item[0]) >= 80,
        ),
        reverse=True,
    )

    # Diversity filter: cap repeats per app_id and skip near-identical prefixes
    results: list[dict[str, Any]] = []
    per_app_counts: dict[int, int] = {}
    seen_prefixes: set[str] = set()

    for doc, meta in candidates:
        prefix = doc[:60].lower().strip()
        app_id = int(meta.get("app_id", 0))
        if prefix in seen_prefixes:
            continue
        if app_ids is None or len(app_ids) > 2:
            if per_app_counts.get(app_id, 0) >= 3:
                continue

        seen_prefixes.add(prefix)
        per_app_counts[app_id] = per_app_counts.get(app_id, 0) + 1
        results.append({"text": doc, **meta})
        if len(results) >= n_results:
            break

    return results
