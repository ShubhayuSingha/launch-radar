"""Pydantic output schemas and deterministic grounding verification."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PlaytimeBucketStat(BaseModel):
    bucket: str = Field(description="One of '<2h', '2-10h', '10-30h', '30h+'")
    positive_pct: float
    review_count: int


class CompetitorBenchmark(BaseModel):
    name: str
    price_usd: float
    total_reviews: int
    positive_pct: float
    bayesian_pct: float


class InvestigationReport(BaseModel):
    feasibility_verdict: str = Field(
        description="Short verdict like 'High', 'Moderate-High', 'Low', or 'Diagnostic'"
    )
    competitors_found: int = 0
    median_price_usd: float | None = None
    summary: str = Field(description="2-3 sentence executive summary grounded in tool outputs.")
    anomaly_note: str = Field(
        default="",
        description="Plain-English explanation of any playtime cliff or monthly drop detected.",
    )
    dos: list[str] = Field(default_factory=list, description="3-5 concrete Do recommendations.")
    donts: list[str] = Field(default_factory=list, description="3-5 concrete Don't warnings.")
    playtime_cliff: list[PlaytimeBucketStat] = Field(default_factory=list)
    competitors: list[CompetitorBenchmark] = Field(default_factory=list)
    cited_quotes: list[str] = Field(
        default_factory=list,
        description="Exact short quotes from player reviews returned by tools.",
    )
    sample_size_warning: str = Field(
        default="",
        description="Explicit warning if sample size is small (<20 reviews or <10 games).",
    )


def verify_report_grounding(
    report: InvestigationReport,
    tool_outputs_text: str,
) -> list[str]:
    """Check that cited competitors and quotes actually appear in tool outputs."""
    issues: list[str] = []
    corpus = tool_outputs_text.lower()

    for comp in report.competitors:
        if comp.name.lower() not in corpus:
            issues.append(f"Cited competitor '{comp.name}' was not found in tool outputs.")

    for quote in report.cited_quotes:
        snippet = quote.strip().strip('"').strip("'")[:35].lower()
        if snippet and snippet not in corpus:
            issues.append(f"Cited quote starting with '{snippet}' was not found in tool outputs.")

    return issues
