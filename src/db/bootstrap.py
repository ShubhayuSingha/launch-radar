"""Startup helper to download pre-processed DuckDB & ChromaDB archive in cloud environments."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import httpx

from src.config import ROOT_DIR, settings


def ensure_processed_data() -> None:
    """Download and extract processed_data.zip if local DuckDB/Chroma files are missing."""
    duck_exists = settings.duckdb_path.exists()
    chroma_exists = settings.chroma_path.exists() and any(settings.chroma_path.iterdir())
    if duck_exists and chroma_exists:
        return

    archive_url = os.getenv("DATA_ARCHIVE_URL", "").strip()
    if not archive_url:
        return

    target_dir = ROOT_DIR / "data" / "processed"
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "processed_data.zip"

    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        with client.stream("GET", archive_url) as resp:
            resp.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    zip_path.unlink(missing_ok=True)
