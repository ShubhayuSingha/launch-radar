"""Unit tests for Steam API normalization and noise filtering."""

from src.ingest.steam_api import _is_meaningful_review, classify_playtime_bucket


def test_classify_playtime_bucket():
    assert classify_playtime_bucket(0.5) == "<2h"
    assert classify_playtime_bucket(1.99) == "<2h"
    assert classify_playtime_bucket(2.0) == "2-10h"
    assert classify_playtime_bucket(9.9) == "2-10h"
    assert classify_playtime_bucket(10.0) == "10-30h"
    assert classify_playtime_bucket(30.0) == "30h+"


def test_is_meaningful_review_filters_noise():
    assert _is_meaningful_review("gg") is False
    assert _is_meaningful_review("⣿⣿⣿⣯⣿⣿⣿⣿⣿⣿⣿⣯⣿⣿⣿⣿") is False
    assert _is_meaningful_review("   ") is False
    assert (
        _is_meaningful_review("Combat feels responsive, but co-op lobbies disconnect often.")
        is True
    )
