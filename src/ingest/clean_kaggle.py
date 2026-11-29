"""ETL pipeline: Extract Kaggle Steam CSVs -> Transform/Clean -> Load into DuckDB, Neo4j, Chroma."""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import settings
from src.db.chroma_client import get_collection, upsert_reviews
from src.db.duckdb_client import get_connection, init_schema
from src.db.neo4j_client import Neo4jClient
from src.ingest.steam_api import _is_meaningful_review, classify_playtime_bucket


def compute_bayesian_score(
    positive: int,
    negative: int,
    prior_weight: int = 50,
    prior_mean: float = 0.70,
) -> float:
    """Compute Bayesian-smoothed positive ratio to rank small and large games fairly."""
    total = positive + negative
    if total <= 0:
        return 0.0
    raw_ratio = positive / total
    score = (total / (total + prior_weight)) * raw_ratio + (
        prior_weight / (total + prior_weight)
    ) * prior_mean
    return round(score, 4)


def parse_price(value: Any) -> float:
    """Normalize messy price values like '$19.99', 'Free to Play', or NaN."""
    if pd.isna(value):
        return 0.0
    text = str(value).strip().lower()
    if not text or "free" in text:
        return 0.0
    cleaned = re.sub(r"[^0-9.]", "", text)
    try:
        return round(float(cleaned), 2) if cleaned else 0.0
    except ValueError:
        return 0.0


def parse_list_field(value: Any) -> list[str]:
    """Parse tags/genres/developers stored as dict strings, list strings, or CSV strings."""
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text in ("[]", "{}"):
        return []

    if text.startswith("{") or text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, dict):
                return [str(k).strip() for k in parsed.keys() if str(k).strip()]
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (ValueError, SyntaxError):
            pass

    return [part.strip() for part in text.split(",") if part.strip()]


def extract_year(value: Any) -> int | None:
    """Extract 4-digit release year from messy date strings."""
    if pd.isna(value):
        return None
    match = re.search(r"(19\d{2}|20\d{2})", str(value))
    return int(match.group(1)) if match else None


def transform_games_df(raw_df: pd.DataFrame, max_games: int = 5000) -> pd.DataFrame:
    """Clean and normalize raw Kaggle Steam games DataFrame."""
    df = raw_df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    rename_map = {
        "appid": "app_id",
        "median_playtime_forever": "median_playtime_mins",
        "median_playtime_two_weeks": "median_playtime_2w_mins",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    required = ["app_id", "name"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in games CSV.")

    df = df.dropna(subset=["app_id", "name"]).drop_duplicates(subset=["app_id"])
    df["app_id"] = df["app_id"].astype(int)
    df["name"] = df["name"].astype(str).str.strip()
    df["price_usd"] = df["price"].apply(parse_price) if "price" in df.columns else 0.0
    df["release_date"] = (
        df["release_date"].fillna("").astype(str) if "release_date" in df.columns else ""
    )
    df["release_year"] = df["release_date"].apply(extract_year)

    df["positive"] = pd.to_numeric(df.get("positive", 0), errors="coerce").fillna(0).astype(int)
    df["negative"] = pd.to_numeric(df.get("negative", 0), errors="coerce").fillna(0).astype(int)
    df["total_reviews"] = df["positive"] + df["negative"]
    df["positive_ratio"] = (
        (df["positive"] / df["total_reviews"].replace(0, pd.NA)).fillna(0.0).round(4)
    )
    df["bayesian_score"] = df.apply(
        lambda r: compute_bayesian_score(int(r["positive"]), int(r["negative"])), axis=1
    )

    if "median_playtime_mins" in df.columns:
        df["median_playtime_hours"] = (
            pd.to_numeric(df["median_playtime_mins"], errors="coerce").fillna(0) / 60.0
        ).round(2)
    else:
        df["median_playtime_hours"] = 0.0

    for col in ("developers", "publishers", "genres", "tags"):
        if col in df.columns:
            df[f"{col}_list"] = df[col].apply(parse_list_field)
            df[col] = df[f"{col}_list"].apply(lambda items: ", ".join(items[:10]))
        else:
            df[f"{col}_list"] = [[] for _ in range(len(df))]
            df[col] = ""

    # Keep top games by review volume so local/Aura free tiers stay fast
    df = df.sort_values("total_reviews", ascending=False).head(max_games).reset_index(drop=True)
    return df


def transform_reviews_df(
    raw_df: pd.DataFrame,
    valid_app_ids: set[int] | None = None,
    max_reviews: int = 50000,
) -> pd.DataFrame:
    """Clean raw Steam reviews CSV: filter spam/noise, normalize playtime buckets."""
    df = raw_df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    if "appid" in df.columns and "app_id" not in df.columns:
        df = df.rename(columns={"appid": "app_id"})
    if "review" in df.columns and "review_text" not in df.columns:
        df = df.rename(columns={"review": "review_text"})
    if "review_id" in df.columns and "recommendation_id" not in df.columns:
        df = df.rename(columns={"review_id": "recommendation_id"})

    df = df.dropna(subset=["app_id", "review_text"])
    df["app_id"] = pd.to_numeric(df["app_id"], errors="coerce").dropna().astype(int)
    if valid_app_ids:
        df = df[df["app_id"].isin(valid_app_ids)]

    df["review_text"] = df["review_text"].astype(str).str.strip()
    df = df[df["review_text"].apply(_is_meaningful_review)]

    if "recommendation_id" not in df.columns:
        import hashlib

        df["recommendation_id"] = [
            hashlib.md5(f"{aid}:{txt[:120]}".encode("utf-8", errors="ignore")).hexdigest()[:16]
            for aid, txt in zip(df["app_id"].tolist(), df["review_text"].tolist())
        ]
    df["recommendation_id"] = df["recommendation_id"].astype(str)
    df = df.drop_duplicates(subset=["recommendation_id"])

    if "voted_up" in df.columns:
        df["voted_up"] = df["voted_up"].astype(bool)
    elif "review_score" in df.columns:
        df["voted_up"] = pd.to_numeric(df["review_score"], errors="coerce").fillna(1) > 0
    else:
        df["voted_up"] = True

    if "votes_up" in df.columns:
        df["votes_up"] = pd.to_numeric(df["votes_up"], errors="coerce").fillna(0).astype(int)
    elif "review_votes" in df.columns:
        df["votes_up"] = pd.to_numeric(df["review_votes"], errors="coerce").fillna(0).astype(int)
    else:
        df["votes_up"] = 0

    playtime_col = "playtime_at_review" if "playtime_at_review" in df.columns else "playtime_hours"
    if playtime_col in df.columns:
        raw_pt = pd.to_numeric(df[playtime_col], errors="coerce").fillna(0.0)
        df["playtime_hours"] = (
            (raw_pt / 60.0).round(2) if playtime_col == "playtime_at_review" else raw_pt.round(2)
        )
    else:
        df["playtime_hours"] = 0.0
    df["playtime_bucket"] = df["playtime_hours"].apply(classify_playtime_bucket)

    if "unix_timestamp_created" in df.columns:
        df["created_date"] = pd.to_datetime(
            df["unix_timestamp_created"], unit="s", errors="coerce", utc=True
        ).dt.strftime("%Y-%m-%d").fillna("")
    elif "created_date" in df.columns:
        df["created_date"] = df["created_date"].fillna("").astype(str).str[:10]
    else:
        df["created_date"] = ""

    return df.head(max_reviews).reset_index(drop=True)


def transform_recommendations_df(
    raw_df: pd.DataFrame,
    valid_app_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Clean Steam recommendations.csv (hours + date + is_recommended) for DuckDB."""
    df = raw_df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    df = df.dropna(subset=["app_id", "hours"])
    df["app_id"] = pd.to_numeric(df["app_id"], errors="coerce")
    df = df.dropna(subset=["app_id"])
    df["app_id"] = df["app_id"].astype(int)
    if valid_app_ids:
        df = df[df["app_id"].isin(valid_app_ids)]

    if df.empty:
        return df

    rec_ids = df["review_id"] if "review_id" in df.columns else df.index
    df["recommendation_id"] = "rec_" + rec_ids.astype(str)
    df["review_text"] = ""
    df["voted_up"] = df["is_recommended"].astype(bool)
    df["votes_up"] = pd.to_numeric(df.get("helpful", 0), errors="coerce").fillna(0).astype(int)
    df["playtime_hours"] = pd.to_numeric(df["hours"], errors="coerce").fillna(0.0).round(2)
    df["playtime_bucket"] = df["playtime_hours"].apply(classify_playtime_bucket)
    df["created_date"] = df["date"].fillna("").astype(str).str[:10]
    return df[
        [
            "recommendation_id",
            "app_id",
            "review_text",
            "voted_up",
            "votes_up",
            "playtime_hours",
            "playtime_bucket",
            "created_date",
        ]
    ].reset_index(drop=True)


def _read_steam_games_csv(games_csv: Path) -> pd.DataFrame:
    """Read games.csv, handling the known missing-comma header bug ('DiscountDLC count')."""
    with open(games_csv, encoding="utf-8", errors="replace") as f:
        header_line = f.readline().rstrip("\r\n")

    if "DiscountDLC count" in header_line:
        fixed_cols = header_line.replace("DiscountDLC count", "Discount,DLC count").split(",")
        return pd.read_csv(games_csv, skiprows=1, names=fixed_cols, low_memory=False)
    return pd.read_csv(games_csv, low_memory=False)


def run_etl(
    games_csv: Path,
    reviews_csv: Path | None = None,
    recommendations_csv: Path | None = None,
    max_games: int = 5000,
    max_reviews: int = 30000,
    max_recommendations: int = 60000,
    load_neo4j: bool = True,
    load_chroma: bool = True,
) -> None:
    """Run full Extract -> Transform -> Load into DuckDB, Neo4j, and Chroma."""
    print(f"[ETL] Reading games CSV: {games_csv}")
    raw_games = _read_steam_games_csv(games_csv)
    clean_games = transform_games_df(raw_games, max_games=max_games)
    print(f"[ETL] Cleaned {len(clean_games)} games.")

    # 1. Load DuckDB
    conn = get_connection()
    init_schema(conn)
    duck_cols = [
        "app_id",
        "name",
        "price_usd",
        "release_date",
        "release_year",
        "positive",
        "negative",
        "total_reviews",
        "positive_ratio",
        "bayesian_score",
        "median_playtime_hours",
        "developers",
        "publishers",
        "genres",
        "tags",
    ]
    games_for_duck = clean_games[duck_cols]
    conn.register("games_df", games_for_duck)
    conn.execute("INSERT OR REPLACE INTO games SELECT * FROM games_df")
    print("[ETL] Loaded games into DuckDB.")

    # 2. Load Neo4j
    if load_neo4j:
        neo = Neo4jClient()
        neo.init_constraints()
        neo_rows = [
            {
                "app_id": int(r["app_id"]),
                "name": str(r["name"]),
                "price_usd": float(r["price_usd"]),
                "bayesian_score": float(r["bayesian_score"]),
                "total_reviews": int(r["total_reviews"]),
                "tag_list": (r["tags_list"] or r["genres_list"])[:8],
                "studio_list": r["developers_list"][:3],
            }
            for _, r in clean_games.iterrows()
        ]
        neo.upsert_games_batch(neo_rows)
        neo.close()
        print("[ETL] Loaded games, tags, and studios into Neo4j Aura.")

    # 3. Load Reviews (DuckDB + Chroma) with balanced per-game sampling
    if reviews_csv and reviews_csv.exists():
        print(f"[ETL] Streaming reviews CSV: {reviews_csv}")
        valid_ids = set(clean_games["app_id"].tolist())
        sampled_chunks: list[pd.DataFrame] = []
        per_game_counts: dict[int, int] = {}
        total_collected = 0
        max_per_game = 25

        for chunk in pd.read_csv(reviews_csv, chunksize=50000, low_memory=False):
            cleaned_chunk = transform_reviews_df(
                chunk, valid_app_ids=valid_ids, max_reviews=50000
            )
            if cleaned_chunk.empty:
                continue
            keep_rows = []
            for idx, row in cleaned_chunk.iterrows():
                aid = int(row["app_id"])
                if per_game_counts.get(aid, 0) < max_per_game:
                    per_game_counts[aid] = per_game_counts.get(aid, 0) + 1
                    keep_rows.append(idx)
                    total_collected += 1
                    if total_collected >= max_reviews:
                        break
            if keep_rows:
                sampled_chunks.append(cleaned_chunk.loc[keep_rows])
            if total_collected >= max_reviews:
                break

        clean_reviews = (
            pd.concat(sampled_chunks, ignore_index=True)
            if sampled_chunks
            else pd.DataFrame()
        )
        print(
            f"[ETL] Cleaned {len(clean_reviews)} balanced reviews across {len(per_game_counts)} games."
        )

        if len(clean_reviews) > 0:
            rev_cols = [
                "recommendation_id",
                "app_id",
                "review_text",
                "voted_up",
                "votes_up",
                "playtime_hours",
                "playtime_bucket",
                "created_date",
            ]
            conn.register("reviews_df", clean_reviews[rev_cols])
            conn.execute("INSERT OR REPLACE INTO reviews SELECT * FROM reviews_df")
            print("[ETL] Loaded reviews into DuckDB.")

        if load_chroma and len(clean_reviews) > 0:
            collection = get_collection()
            count = upsert_reviews(collection, clean_reviews[rev_cols].to_dict("records"))
            print(f"[ETL] Indexed {count} reviews into ChromaDB.")

    # 4. Load Recommendations (hours + date -> DuckDB reviews table for Playtime Cliffs)
    if recommendations_csv and recommendations_csv.exists():
        print(f"[ETL] Streaming recommendations CSV: {recommendations_csv}")
        valid_ids = set(clean_games["app_id"].tolist())
        rec_chunks: list[pd.DataFrame] = []
        per_game_rec_counts: dict[int, int] = {}
        total_recs = 0
        max_per_game_rec = 50

        for chunk in pd.read_csv(recommendations_csv, chunksize=200000, low_memory=False):
            cleaned = transform_recommendations_df(chunk, valid_app_ids=valid_ids)
            if cleaned.empty:
                continue
            keep_idx = []
            for idx, aid in zip(cleaned.index, cleaned["app_id"].tolist()):
                if per_game_rec_counts.get(aid, 0) < max_per_game_rec:
                    per_game_rec_counts[aid] = per_game_rec_counts.get(aid, 0) + 1
                    keep_idx.append(idx)
                    total_recs += 1
                    if total_recs >= max_recommendations:
                        break
            if keep_idx:
                rec_chunks.append(cleaned.loc[keep_idx])
            if total_recs >= max_recommendations:
                break

        if rec_chunks:
            all_recs = pd.concat(rec_chunks, ignore_index=True)
            conn.execute("DELETE FROM reviews")
            conn.register("recs_df", all_recs)
            conn.execute("INSERT OR REPLACE INTO reviews SELECT * FROM recs_df")
            print(
                f"[ETL] Loaded {len(all_recs)} recommendations with real playtime & dates "
                f"across {len(per_game_rec_counts)} games into DuckDB."
            )

    conn.close()
    print("[ETL] Complete!")


def download_kaggle_games() -> Path:
    """Download fronkongames/steam-games-dataset into data/raw/ and return CSV path."""
    import os
    import shutil
    from dotenv import load_dotenv
    import kagglehub

    load_dotenv()
    os.environ["KAGGLEHUB_CACHE"] = str(settings.raw_data_dir)
    dataset_dir = Path(kagglehub.dataset_download("fronkongames/steam-games-dataset"))
    csvs = list(dataset_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {dataset_dir}")
    target = settings.raw_data_dir / csvs[0].name
    if csvs[0].resolve() != target.resolve():
        shutil.copy2(csvs[0], target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Steam Kaggle ETL pipeline.")
    parser.add_argument("--games-csv", type=Path, default=None)
    parser.add_argument("--reviews-csv", type=Path, default=None)
    parser.add_argument("--recommendations-csv", type=Path, default=None)
    parser.add_argument("--download", action="store_true", help="Download games via kagglehub")
    parser.add_argument("--max-games", type=int, default=3000)
    parser.add_argument("--max-reviews", type=int, default=20000)
    parser.add_argument("--max-recommendations", type=int, default=60000)
    parser.add_argument("--skip-neo4j", action="store_true")
    parser.add_argument("--skip-chroma", action="store_true")
    parser.add_argument("--skip-reviews", action="store_true")
    args = parser.parse_args()

    games_path = args.games_csv
    if args.download and games_path is None:
        games_path = download_kaggle_games()
    elif games_path is None:
        default_csvs = list(settings.raw_data_dir.glob("*games*.csv"))
        if not default_csvs:
            raise SystemExit(
                "No games CSV found in data/raw/. Pass --games-csv <path> or --download."
            )
        games_path = default_csvs[0]

    reviews_path = None if args.skip_reviews else args.reviews_csv
    if not args.skip_reviews and reviews_path is None:
        rev_csvs = list(settings.raw_data_dir.glob("*review*.csv"))
        reviews_path = rev_csvs[0] if rev_csvs else None

    recs_path = args.recommendations_csv
    if recs_path is None:
        rec_csvs = list(settings.raw_data_dir.glob("*recommendation*.csv"))
        recs_path = rec_csvs[0] if rec_csvs else None

    run_etl(
        games_csv=games_path,
        reviews_csv=reviews_path,
        recommendations_csv=recs_path,
        max_games=args.max_games,
        max_reviews=args.max_reviews,
        max_recommendations=args.max_recommendations,
        load_neo4j=not args.skip_neo4j,
        load_chroma=not args.skip_chroma,
    )
