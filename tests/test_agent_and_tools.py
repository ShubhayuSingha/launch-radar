"""Unit tests for Pydantic report schemas, grounding verifier, and agent tools."""

from unittest.mock import patch

import pytest

from src.agent.graph import GOOGLE_FALLBACK_MODELS, _is_429_error, invoke_with_429_fallback
from src.agent.schemas import (
    CompetitorBenchmark,
    InvestigationReport,
    verify_report_grounding,
)
from src.tools.market_tools import ALL_TOOLS


def test_all_tools_registered():
    names = {t.name for t in ALL_TOOLS}
    assert "find_niche_games" in names
    assert "get_market_stats" in names
    assert "get_playtime_cliff_stats" in names
    assert "search_player_reviews" in names
    assert "fetch_live_game_info" in names


def test_verify_report_grounding_passes_for_valid_citations():
    report = InvestigationReport(
        feasibility_verdict="Moderate-High",
        competitors_found=1,
        median_price_usd=19.99,
        summary="Strong retention past 10h.",
        competitors=[
            CompetitorBenchmark(
                name="Hades",
                price_usd=24.99,
                total_reviews=200000,
                positive_pct=98.0,
                bayesian_pct=97.9,
            )
        ],
        positive_quotes=["[Hades] Combat is tight and super responsive."],
        negative_quotes=[],
    )
    tool_outputs = '{"name": "Hades", "text": "Combat is tight and super responsive."}'
    assert verify_report_grounding(report, tool_outputs) == []


def test_verify_report_grounding_catches_hallucinations():
    report = InvestigationReport(
        feasibility_verdict="Low",
        competitors_found=1,
        summary="Test",
        competitors=[
            CompetitorBenchmark(
                name="Fake Invented Game",
                price_usd=9.99,
                total_reviews=500,
                positive_pct=80.0,
                bayesian_pct=78.0,
            )
        ],
        negative_quotes=["This quote never existed in any review."],
    )
    issues = verify_report_grounding(report, '{"name": "Hades"}')
    assert len(issues) == 2


def test_is_429_error_detection():
    assert _is_429_error(RuntimeError("429 RESOURCE_EXHAUSTED")) is True
    assert _is_429_error(ValueError("Invalid API key")) is False


def test_invoke_with_429_fallback_retries_and_switches_models():
    calls: list[str] = []

    class FakeRunnable:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def invoke(self, payload):
            calls.append(self.model_name)
            if self.model_name == GOOGLE_FALLBACK_MODELS[0]:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return f"ok:{self.model_name}"

    trace: list[str] = []
    with patch("src.agent.graph._make_llm", side_effect=lambda m: m):
        result = invoke_with_429_fallback(
            lambda m: FakeRunnable(m),
            "hello",
            trace=trace,
            retries_per_model=2,
            retry_delay_sec=0.0,
        )

    assert result == f"ok:{GOOGLE_FALLBACK_MODELS[1]}"
    assert calls == [
        GOOGLE_FALLBACK_MODELS[0],
        GOOGLE_FALLBACK_MODELS[0],
        GOOGLE_FALLBACK_MODELS[1],
    ]
    assert any("Switching from" in line for line in trace)


def test_invoke_with_429_fallback_does_not_swallow_non_429_errors():
    class FailingRunnable:
        def invoke(self, payload):
            raise ValueError("Bad schema")

    with patch("src.agent.graph._make_llm", side_effect=lambda m: m):
        with pytest.raises(ValueError, match="Bad schema"):
            invoke_with_429_fallback(
                lambda m: FailingRunnable(),
                "hello",
                retries_per_model=2,
                retry_delay_sec=0.0,
            )
