"""Typed LangChain tools wrapping DuckDB, Neo4j, ChromaDB, and live Steam API fallback."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from src.db.chroma_client import get_collection, search_reviews
from src.db.duckdb_client import (
    find_game_by_name,
    get_connection,
    get_monthly_sentiment_shifts,
    get_niche_market_stats,
    get_playtime_cliff,
    init_schema,
)
from src.db.neo4j_client import Neo4jClient
from src.ingest.steam_api import fetch_app_details, fetch_app_news, fetch_app_reviews


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


@tool
def find_niche_games(tags: list[str], limit: int = 25) -> str:
    """Find Steam games in Neo4j matching ALL given tags (e.g. ['Co-op', 'Roguelike']).
    If 0 games are returned, retry with fewer or broader tags."""
    neo = Neo4jClient()
    try:
        games = neo.find_games_by_tags(tags=tags, limit=limit)
        return _json({"tags": tags, "count": len(games), "games": games})
    except Exception as exc:
        return _json({"error": str(exc), "games": []})
    finally:
        neo.close()


@tool
def find_tag_opportunities(base_tag: str, min_games: int = 5, limit: int = 10) -> str:
    """Discover 2-hop co-occurring tags around base_tag in Neo4j ranked by Bayesian score."""
    neo = Neo4jClient()
    try:
        opps = neo.find_tag_opportunities(base_tag=base_tag, min_games=min_games, limit=limit)
        return _json({"base_tag": base_tag, "opportunities": opps})
    except Exception as exc:
        return _json({"error": str(exc), "opportunities": []})
    finally:
        neo.close()


@tool
def get_studio_catalog(studio_name: str) -> str:
    """Look up all games developed by a studio in Neo4j."""
    neo = Neo4jClient()
    try:
        games = neo.get_studio_catalog(studio_name=studio_name)
        return _json({"studio": studio_name, "games": games})
    except Exception as exc:
        return _json({"error": str(exc), "games": []})
    finally:
        neo.close()


@tool
def find_game(name: str, limit: int = 10) -> str:
    """Search for a game or franchise by name in DuckDB (returns up to `limit` matches)."""
    conn = get_connection()
    try:
        init_schema(conn)
        matches = find_game_by_name(conn, name=name, limit=limit)
        return _json({"query": name, "matches": matches})
    finally:
        conn.close()


@tool
def get_market_stats(app_ids: list[int] | None = None, min_reviews: int = 20) -> str:
    """Compute DuckDB market summary (median price, positive %, top Bayesian-ranked games)
    for a list of app_ids. Lower min_reviews (e.g. 5) if too few games match."""
    conn = get_connection()
    try:
        init_schema(conn)
        stats = get_niche_market_stats(conn, app_ids=app_ids, min_reviews=min_reviews)
        return _json(stats)
    finally:
        conn.close()


@tool
def get_playtime_cliff_stats(app_ids: list[int]) -> str:
    """Compute positive review % across <2h, 2-10h, 10-30h, 30h+ buckets and flag anomalies."""
    conn = get_connection()
    try:
        init_schema(conn)
        cliff = get_playtime_cliff(conn, app_ids=app_ids)
        return _json(cliff)
    finally:
        conn.close()


@tool
def get_sentiment_shifts(app_id: int) -> str:
    """Detect month-over-month sentiment drops (>=15 points) for a specific game in DuckDB."""
    conn = get_connection()
    try:
        init_schema(conn)
        shifts = get_monthly_sentiment_shifts(conn, app_id=app_id)
        return _json(shifts)
    finally:
        conn.close()


@tool
def search_player_reviews(
    query: str,
    app_ids: list[int] | None = None,
    voted_up: bool | None = None,
    n_results: int = 10,
) -> str:
    """Search cleaned Steam reviews in ChromaDB with diversity & helpfulness filtering.
    Filter by `app_ids` and `voted_up` (True for positive, False for negative)."""
    try:
        collection = get_collection()
        results = search_reviews(
            collection=collection,
            query=query,
            app_ids=app_ids,
            voted_up=voted_up,
            n_results=n_results,
        )
        return _json({"count": len(results), "reviews": results})
    except Exception as exc:
        return _json({"error": str(exc), "reviews": []})


@tool
def fetch_live_game_info(app_id: int) -> str:
    """Live Steam API fallback for brand-new or uncached games: fetches store metadata,
    official patch notes/news, and any available reviews."""
    details = fetch_app_details(app_id)
    news = fetch_app_news(app_id, count=5)
    reviews = fetch_app_reviews(app_id, max_reviews=30)
    return _json(
        {
            "app_id": app_id,
            "details": details,
            "recent_news": news,
            "live_reviews_count": len(reviews),
            "live_reviews": reviews[:10],
        }
    )


ALL_TOOLS = [
    find_niche_games,
    find_tag_opportunities,
    get_studio_catalog,
    find_game,
    get_market_stats,
    get_playtime_cliff_stats,
    get_sentiment_shifts,
    search_player_reviews,
    fetch_live_game_info,
]
