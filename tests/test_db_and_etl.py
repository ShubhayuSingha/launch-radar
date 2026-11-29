"""Unit tests for DuckDB analytics, anomaly detection, and Kaggle ETL transforms."""

import pandas as pd

from src.db.duckdb_client import (
    get_connection,
    get_monthly_sentiment_shifts,
    get_niche_market_stats,
    get_playtime_cliff,
    init_schema,
)
from src.ingest.clean_kaggle import (
    compute_bayesian_score,
    parse_list_field,
    parse_price,
    transform_games_df,
    transform_recommendations_df,
)


def test_parse_helpers():
    assert parse_price("$19.99") == 19.99
    assert parse_price("Free to Play") == 0.0
    assert parse_price(None) == 0.0
    assert parse_list_field("{'Roguelike': 120, 'Co-op': 80}") == ["Roguelike", "Co-op"]
    assert parse_list_field("Action, Indie") == ["Action", "Indie"]


def test_bayesian_score_weights_small_samples():
    tiny_perfect = compute_bayesian_score(3, 0)
    large_great = compute_bayesian_score(3000, 100)
    assert tiny_perfect < large_great


def test_transform_games_df_cleans_messy_rows():
    raw = pd.DataFrame(
        [
            {
                "AppID": 1145360,
                "Name": "Hades",
                "Price": "$24.99",
                "Release date": "Sep 17, 2020",
                "Positive": 200000,
                "Negative": 4000,
                "Median playtime forever": 1200,
                "Tags": "{'Roguelike': 500, 'Action': 400}",
            },
            {
                "AppID": 999999,
                "Name": "Broken Row",
                "Price": "Free",
                "Release date": None,
                "Positive": 10,
                "Negative": 0,
                "Median playtime forever": 30,
                "Tags": "Indie",
            },
        ]
    )
    clean = transform_games_df(raw)
    assert len(clean) == 2
    assert clean.iloc[0]["name"] == "Hades"
    assert clean.iloc[0]["price_usd"] == 24.99
    assert clean.iloc[0]["release_year"] == 2020
    assert clean.iloc[0]["median_playtime_hours"] == 20.0
    assert "Roguelike" in clean.iloc[0]["tags_list"]


def test_duckdb_playtime_cliff_and_monthly_drops(tmp_path):
    conn = get_connection(tmp_path / "test.duckdb")
    init_schema(conn)

    conn.execute(
        """
        INSERT INTO games (app_id, name, price_usd, total_reviews, positive_ratio, bayesian_score)
        VALUES (1, 'TestGame', 19.99, 100, 0.75, 0.73)
        """
    )

    # 6 negative <2h reviews, 6 positive 10-30h reviews -> triggers <2h cliff anomaly
    rows = []
    for i in range(6):
        rows.append((f"r_early_{i}", 1, "Crashes on launch", False, 5, 0.5, "<2h", "2024-10-05"))
        rows.append((f"r_vet_{i}", 1, "Great endgame loop", True, 10, 20.0, "10-30h", "2024-09-10"))
    conn.executemany(
        "INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )

    stats = get_niche_market_stats(conn, app_ids=[1], min_reviews=10)
    assert stats["game_count"] == 1
    assert stats["summary"]["median_price_usd"] == 19.99

    cliff = get_playtime_cliff(conn, app_ids=[1])
    assert cliff["anomaly_detected"] is True
    assert "Early refund/onboarding cliff" in cliff["anomaly_note"]

    shifts = get_monthly_sentiment_shifts(conn, app_id=1, min_monthly_reviews=5)
    assert len(shifts["sharp_drops"]) == 1
    assert shifts["sharp_drops"][0]["month"] == "2024-10"
    conn.close()


def test_transform_recommendations_df_maps_hours_and_dates():
    raw = pd.DataFrame(
        [
            {
                "app_id": 271590,
                "helpful": 4,
                "date": "2022-10-14",
                "is_recommended": False,
                "hours": 3.8,
                "review_id": 131,
            },
            {
                "app_id": 271590,
                "helpful": 10,
                "date": "2023-01-05",
                "is_recommended": True,
                "hours": 45.2,
                "review_id": 132,
            },
        ]
    )
    clean = transform_recommendations_df(raw, valid_app_ids={271590})
    assert len(clean) == 2
    assert clean.iloc[0]["playtime_bucket"] == "2-10h"
    assert clean.iloc[1]["playtime_bucket"] == "30h+"
    assert clean.iloc[0]["created_date"] == "2022-10-14"
    assert bool(clean.iloc[0]["voted_up"]) is False
