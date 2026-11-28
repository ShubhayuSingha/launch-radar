"""Polite client for Steam's public JSON APIs (Store details, Reviews, and Patch Notes)."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import httpx

STORE_DETAILS_URL = "https://store.steampowered.com/api/appdetails"
APP_REVIEWS_URL = "https://store.steampowered.com/appreviews/{app_id}"
APP_NEWS_URL = "https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/"

DEFAULT_TIMEOUT = 15.0
DEFAULT_HEADERS = {"User-Agent": "SteamPlayIntelligence/0.1"}


def classify_playtime_bucket(hours: float) -> str:
    """Group playtime hours into analytical buckets for cliff detection."""
    if hours < 2.0:
        return "<2h"
    if hours < 10.0:
        return "2-10h"
    if hours < 30.0:
        return "10-30h"
    return "30h+"


def _is_meaningful_review(text: str, min_chars: int = 20) -> bool:
    """Filter out empty, tiny, or pure non-alphanumeric ASCII-art spam reviews."""
    cleaned = text.strip()
    if len(cleaned) < min_chars:
        return False
    alnum_count = sum(ch.isalnum() for ch in cleaned)
    return alnum_count >= max(10, int(len(cleaned) * 0.4))


def fetch_app_details(app_id: int, timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any] | None:
    """Fetch and normalize store metadata for a Steam app_id."""
    params = {"appids": str(app_id), "cc": "us", "l": "english"}
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(STORE_DETAILS_URL, params=params)
        resp.raise_for_status()
        payload = resp.json()

    entry = payload.get(str(app_id), {})
    if not entry.get("success"):
        return None

    data = entry["data"]
    is_free = bool(data.get("is_free", False))
    price_overview = data.get("price_overview") or {}
    price_usd = 0.0 if is_free else round(price_overview.get("initial", 0) / 100.0, 2)

    release_info = data.get("release_date") or {}
    genres = [g["description"] for g in data.get("genres", []) if "description" in g]
    categories = [c["description"] for c in data.get("categories", []) if "description" in c]

    return {
        "app_id": app_id,
        "name": data.get("name", ""),
        "type": data.get("type", "game"),
        "is_free": is_free,
        "price_usd": price_usd,
        "release_date": release_info.get("date", ""),
        "coming_soon": bool(release_info.get("coming_soon", False)),
        "developers": data.get("developers", []),
        "publishers": data.get("publishers", []),
        "genres": genres,
        "categories": categories,
        "recommendations_total": (data.get("recommendations") or {}).get("total", 0),
        "short_description": data.get("short_description", ""),
    }


def fetch_app_reviews(
    app_id: int,
    max_reviews: int = 100,
    filter_mode: str = "all",
    clean_noise: bool = True,
    delay_seconds: float = 0.5,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[dict[str, Any]]:
    """Fetch paginated English reviews for a Steam app_id with playtime normalization."""
    collected: list[dict[str, Any]] = []
    cursor = "*"
    seen_ids: set[str] = set()

    with httpx.Client(timeout=timeout, headers=DEFAULT_HEADERS, follow_redirects=True) as client:
        while len(collected) < max_reviews:
            per_page = max(20, min(100, max_reviews - len(collected)))
            params = {
                "json": 1,
                "filter": filter_mode,
                "language": "english",
                "purchase_type": "all",
                "num_per_page": per_page,
                "cursor": cursor,
            }
            resp = client.get(APP_REVIEWS_URL.format(app_id=app_id), params=params)
            if resp.status_code != 200 or "application/json" not in resp.headers.get("content-type", ""):
                break
            payload = resp.json()

            if payload.get("success") != 1:
                break

            reviews = payload.get("reviews", [])
            if not reviews:
                break

            for item in reviews:
                rec_id = str(item.get("recommendationid", ""))
                if not rec_id or rec_id in seen_ids:
                    continue
                seen_ids.add(rec_id)

                text = item.get("review", "")
                if clean_noise and not _is_meaningful_review(text):
                    continue

                author = item.get("author") or {}
                playtime_mins = author.get("playtime_at_review") or author.get("playtime_forever") or 0
                playtime_hours = round(playtime_mins / 60.0, 2)
                ts = item.get("timestamp_created", 0)
                created_iso = (
                    datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
                    if ts
                    else ""
                )

                collected.append(
                    {
                        "recommendation_id": rec_id,
                        "app_id": app_id,
                        "review_text": text.strip(),
                        "voted_up": bool(item.get("voted_up", False)),
                        "votes_up": int(item.get("votes_up", 0)),
                        "playtime_hours": playtime_hours,
                        "playtime_bucket": classify_playtime_bucket(playtime_hours),
                        "created_date": created_iso,
                    }
                )
                if len(collected) >= max_reviews:
                    break

            next_cursor = payload.get("cursor")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
            time.sleep(delay_seconds)

    return collected


def fetch_app_news(
    app_id: int,
    count: int = 5,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[dict[str, Any]]:
    """Fetch recent official patch notes / news announcements for a Steam app_id."""
    params = {"appid": app_id, "count": count, "maxlength": 600, "format": "json"}
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(APP_NEWS_URL, params=params)
        resp.raise_for_status()
        payload = resp.json()

    items = (payload.get("appnews") or {}).get("newsitems", [])
    results = []
    for item in items:
        ts = item.get("date", 0)
        date_iso = (
            datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d") if ts else ""
        )
        results.append(
            {
                "gid": str(item.get("gid", "")),
                "title": item.get("title", ""),
                "date": date_iso,
                "feedlabel": item.get("feedlabel", ""),
                "contents": item.get("contents", ""),
            }
        )
    return results


if __name__ == "__main__":
    import json

    sample_id = 1145360  # Hades
    print("=== Fetching App Details (Hades) ===")
    details = fetch_app_details(sample_id)
    print(json.dumps(details, indent=2))

    print("\n=== Fetching 5 Sample Cleaned Reviews ===")
    reviews = fetch_app_reviews(sample_id, max_reviews=5)
    print(json.dumps(reviews, indent=2))

    print("\n=== Fetching 3 Recent Patch Notes / News ===")
    news = fetch_app_news(sample_id, count=3)
    print(json.dumps(news, indent=2))
