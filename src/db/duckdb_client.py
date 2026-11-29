"""DuckDB analytical SQL client for market stats, playtime cliffs, and sentiment shifts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

from src.config import settings


def get_connection(db_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection, ensuring the parent directory exists."""
    path = db_path or settings.duckdb_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path))


def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create the games and reviews tables if they do not exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS games (
            app_id INTEGER PRIMARY KEY,
            name VARCHAR NOT NULL,
            price_usd DOUBLE DEFAULT 0.0,
            release_date VARCHAR DEFAULT '',
            release_year INTEGER,
            positive INTEGER DEFAULT 0,
            negative INTEGER DEFAULT 0,
            total_reviews INTEGER DEFAULT 0,
            positive_ratio DOUBLE DEFAULT 0.0,
            bayesian_score DOUBLE DEFAULT 0.0,
            median_playtime_hours DOUBLE DEFAULT 0.0,
            developers VARCHAR DEFAULT '',
            publishers VARCHAR DEFAULT '',
            genres VARCHAR DEFAULT '',
            tags VARCHAR DEFAULT ''
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reviews (
            recommendation_id VARCHAR PRIMARY KEY,
            app_id INTEGER NOT NULL,
            review_text VARCHAR NOT NULL,
            voted_up BOOLEAN NOT NULL,
            votes_up INTEGER DEFAULT 0,
            playtime_hours DOUBLE DEFAULT 0.0,
            playtime_bucket VARCHAR NOT NULL,
            created_date VARCHAR DEFAULT ''
        );
        """
    )


def find_game_by_name(
    conn: duckdb.DuckDBPyConnection,
    name: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search games by partial case-insensitive name, ranked by review volume."""
    rows = conn.execute(
        """
        SELECT app_id, name, price_usd, release_year, total_reviews,
               ROUND(positive_ratio * 100, 1) AS positive_pct,
               ROUND(bayesian_score * 100, 1) AS bayesian_pct,
               median_playtime_hours, genres, tags
        FROM games
        WHERE name ILIKE ?
        ORDER BY total_reviews DESC
        LIMIT ?
        """,
        [f"%{name}%", limit],
    ).fetchall()
    cols = [
        "app_id",
        "name",
        "price_usd",
        "release_year",
        "total_reviews",
        "positive_pct",
        "bayesian_pct",
        "median_playtime_hours",
        "genres",
        "tags",
    ]
    return [dict(zip(cols, r)) for r in rows]


def get_niche_market_stats(
    conn: duckdb.DuckDBPyConnection,
    app_ids: list[int] | None = None,
    min_reviews: int = 20,
    top_n: int = 10,
) -> dict[str, Any]:
    """Compute aggregate market metrics and top Bayesian-ranked competitors."""
    if app_ids is not None and len(app_ids) == 0:
        return {"game_count": 0, "summary": {}, "top_games": []}

    where_clauses = ["total_reviews >= ?"]
    params: list[Any] = [min_reviews]
    if app_ids is not None:
        placeholders = ",".join(["?"] * len(app_ids))
        where_clauses.append(f"app_id IN ({placeholders})")
        params.extend(app_ids)

    where_sql = " AND ".join(where_clauses)
    summary_row = conn.execute(
        f"""
        SELECT COUNT(*) AS game_count,
               ROUND(MEDIAN(price_usd), 2) AS median_price_usd,
               ROUND(AVG(price_usd), 2) AS avg_price_usd,
               ROUND(AVG(positive_ratio) * 100, 1) AS avg_positive_pct,
               ROUND(MEDIAN(median_playtime_hours), 1) AS median_playtime_hours
        FROM games
        WHERE {where_sql}
        """,
        params,
    ).fetchone()

    top_rows = conn.execute(
        f"""
        SELECT app_id, name, price_usd, release_year, total_reviews,
               ROUND(positive_ratio * 100, 1) AS positive_pct,
               ROUND(bayesian_score * 100, 1) AS bayesian_pct,
               median_playtime_hours
        FROM games
        WHERE {where_sql}
        ORDER BY bayesian_score DESC, total_reviews DESC
        LIMIT ?
        """,
        [*params, top_n],
    ).fetchall()

    top_cols = [
        "app_id",
        "name",
        "price_usd",
        "release_year",
        "total_reviews",
        "positive_pct",
        "bayesian_pct",
        "median_playtime_hours",
    ]
    return {
        "game_count": summary_row[0] if summary_row else 0,
        "summary": {
            "median_price_usd": summary_row[1] if summary_row else None,
            "avg_price_usd": summary_row[2] if summary_row else None,
            "avg_positive_pct": summary_row[3] if summary_row else None,
            "median_playtime_hours": summary_row[4] if summary_row else None,
        },
        "top_games": [dict(zip(top_cols, r)) for r in top_rows],
    }


def get_playtime_cliff(
    conn: duckdb.DuckDBPyConnection,
    app_ids: list[int],
) -> dict[str, Any]:
    """Compute positive review % across playtime buckets and flag steep <2h drops."""
    if not app_ids:
        return {"buckets": [], "anomaly_detected": False, "anomaly_note": ""}

    placeholders = ",".join(["?"] * len(app_ids))
    rows = conn.execute(
        f"""
        SELECT playtime_bucket,
               COUNT(*) AS review_count,
               ROUND(AVG(CASE WHEN voted_up THEN 1.0 ELSE 0.0 END) * 100, 1) AS positive_pct
        FROM reviews
        WHERE app_id IN ({placeholders})
        GROUP BY playtime_bucket
        """,
        app_ids,
    ).fetchall()

    order = {"<2h": 0, "2-10h": 1, "10-30h": 2, "30h+": 3}
    buckets = sorted(
        [
            {"playtime_bucket": r[0], "review_count": r[1], "positive_pct": r[2]}
            for r in rows
        ],
        key=lambda x: order.get(x["playtime_bucket"], 99),
    )

    by_bucket = {b["playtime_bucket"]: b for b in buckets}
    anomaly_detected = False
    anomaly_note = ""

    early = by_bucket.get("<2h")
    veteran_rates = [
        by_bucket[k]["positive_pct"]
        for k in ("10-30h", "30h+")
        if k in by_bucket and by_bucket[k]["review_count"] >= 5
    ]
    if early and early["review_count"] >= 5 and veteran_rates:
        vet_avg = sum(veteran_rates) / len(veteran_rates)
        gap = round(vet_avg - early["positive_pct"], 1)
        if gap >= 15.0:
            anomaly_detected = True
            anomaly_note = (
                f"Early refund/onboarding cliff: <2h positive rate ({early['positive_pct']}%) "
                f"is {gap} points lower than veteran rate ({round(vet_avg, 1)}%)."
            )
        elif -gap >= 15.0:
            anomaly_detected = True
            anomaly_note = (
                f"Endgame churn cliff: veteran positive rate ({round(vet_avg, 1)}%) "
                f"is {abs(gap)} points lower than <2h rate ({early['positive_pct']}%)."
            )

    return {
        "buckets": buckets,
        "anomaly_detected": anomaly_detected,
        "anomaly_note": anomaly_note,
    }


def get_monthly_sentiment_shifts(
    conn: duckdb.DuckDBPyConnection,
    app_id: int,
    min_monthly_reviews: int = 5,
) -> dict[str, Any]:
    """Detect sudden month-over-month sentiment drops (>= 15 percentage points)."""
    rows = conn.execute(
        """
        SELECT substr(created_date, 1, 7) AS month,
               COUNT(*) AS review_count,
               ROUND(AVG(CASE WHEN voted_up THEN 1.0 ELSE 0.0 END) * 100, 1) AS positive_pct
        FROM reviews
        WHERE app_id = ? AND length(created_date) >= 7
        GROUP BY month
        HAVING COUNT(*) >= ?
        ORDER BY month ASC
        """,
        [app_id, min_monthly_reviews],
    ).fetchall()

    timeline = [
        {"month": r[0], "review_count": r[1], "positive_pct": r[2]} for r in rows
    ]
    drops = []
    for i in range(1, len(timeline)):
        prev = timeline[i - 1]
        curr = timeline[i]
        delta = round(curr["positive_pct"] - prev["positive_pct"], 1)
        if delta <= -15.0:
            drops.append(
                {
                    "month": curr["month"],
                    "from_pct": prev["positive_pct"],
                    "to_pct": curr["positive_pct"],
                    "drop_points": abs(delta),
                }
            )
    return {"timeline": timeline, "sharp_drops": drops}
