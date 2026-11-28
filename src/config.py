"""Central configuration loaded from environment variables."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "google"
    google_api_key: str = ""
    openai_api_key: str = ""

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"

    duckdb_path: Path = ROOT_DIR / "data" / "processed" / "steam_intelligence.duckdb"
    chroma_path: Path = ROOT_DIR / "data" / "processed" / "chroma_reviews"
    raw_data_dir: Path = ROOT_DIR / "data" / "raw"


settings = Settings()
