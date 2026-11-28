"""Minimalist dark-mode Streamlit UI for SteamPlay Intelligence."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.agent.graph import run_investigation
from src.agent.schemas import CompetitorBenchmark, InvestigationReport, PlaytimeBucketStat

st.set_page_config(
    page_title="SteamPlay Intelligence",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0d1117;
            color: #e6edf3;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #161b22;
            border-color: #30363d;
            border-radius: 6px;
        }
        h1, h2, h3 {
            color: #f0f6fc;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

PREVIEW_REPORT = InvestigationReport(
    feasibility_verdict="Moderate-High (Preview)",
    competitors_found=42,
    median_price_usd=19.99,
    summary=(
        "Preview mode: showing sample structure until Kaggle data is loaded. "
        "Co-op Roguelikes show strong veteran retention (84%+ positive past 10h) "
        "but suffer a steep <2h refund cliff driven by P2P co-op drops and controller issues."
    ),
    anomaly_note="Anomaly: <2h positive rate (46.0%) is 38.1 points lower than 10-30h veterans (84.1%).",
    dos=[
        "Price between $14.99 - $19.99 (highest review-to-volume sweet spot).",
        "Support solo-viable scaling alongside 2-4 player co-op.",
        "Focus on snappy 20-35 minute run loops.",
    ],
    donts=[
        "Don't launch without mid-run reconnect for P2P co-op.",
        "Don't lock basic controller rebinding or Steam Deck scaling.",
        "Don't ship a sparse 2-biome endgame without meta-progression.",
    ],
    playtime_cliff=[
        PlaytimeBucketStat(bucket="<2h", positive_pct=46.0, review_count=1840),
        PlaytimeBucketStat(bucket="2-10h", positive_pct=78.2, review_count=4120),
        PlaytimeBucketStat(bucket="10-30h", positive_pct=84.1, review_count=3650),
        PlaytimeBucketStat(bucket="30h+", positive_pct=87.5, review_count=2290),
    ],
    competitors=[
        CompetitorBenchmark(name="Risk of Rain 2", price_usd=24.99, total_reviews=215000, positive_pct=93.2, bayesian_pct=93.1),
        CompetitorBenchmark(name="Gunfire Reborn", price_usd=19.99, total_reviews=88400, positive_pct=93.8, bayesian_pct=93.7),
        CompetitorBenchmark(name="Roboquest", price_usd=24.99, total_reviews=14200, positive_pct=95.1, bayesian_pct=94.9),
        CompetitorBenchmark(name="Ravenswatch", price_usd=24.99, total_reviews=8900, positive_pct=79.4, bayesian_pct=79.3),
    ],
    cited_quotes=[
        "Co-op lobby drops every 15 minutes with no reconnect option. Refunded at 1.4h.",
        "Great art, but controller prompts are broken and tutorial soft-locked.",
    ],
)

st.title("SteamPlay Intelligence")
st.caption("Market feasibility, playtime-cliff anomalies, and review root-cause analysis.")

with st.container(border=True):
    query = st.text_input(
        "Investigation Prompt",
        value="We want to build a $20 Co-op Roguelike. Is it feasible, and why do similar games fail?",
        placeholder="Ask about a genre combo, pricing tier, or specific Steam game...",
    )
    col_btn, col_mode = st.columns([1, 3])
    run_clicked = col_btn.button("Run Investigation", type="primary")
    use_live = col_mode.checkbox("Use Live Agent (requires loaded data + API key)", value=False)

report: InvestigationReport | None = None
trace_lines: list[str] = []

if run_clicked and query:
    if use_live:
        with st.spinner("Investigating across Neo4j, DuckDB, and ChromaDB..."):
            try:
                output = run_investigation(query)
                report = output["report"]
                trace_lines = output["trace"]
            except Exception as exc:
                st.error(f"Agent error: {exc}")
    else:
        report = PREVIEW_REPORT
        trace_lines = [
            "1. [Neo4j]   find_niche_games(['Co-op', 'Roguelike']) -> 42 games",
            "2. [DuckDB]  get_market_stats() -> median $19.99",
            "3. [DuckDB]  get_playtime_cliff_stats() -> flagged <2h drop (46.0%)",
            "4. [Chroma]  search_player_reviews(playtime_bucket='<2h', voted_up=False)",
            "5. [Verify]  All cited metrics matched tool outputs.",
        ]
elif not use_live:
    report = PREVIEW_REPORT
    trace_lines = ["Preview mode active. Toggle 'Use Live Agent' after loading Kaggle data."]

if report:
    if report.sample_size_warning:
        st.warning(report.sample_size_warning)

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Feasibility", report.feasibility_verdict)
        c2.metric("Competitors Found", str(report.competitors_found))
        c3.metric(
            "Median Price",
            f"${report.median_price_usd:.2f}" if report.median_price_usd is not None else "N/A",
        )
        early = next((b for b in report.playtime_cliff if b.bucket == "<2h"), None)
        c4.metric("Early (<2h) Positive", f"{early.positive_pct}%" if early else "N/A")
        st.write(report.summary)

    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        with st.container(border=True):
            st.subheader("Playtime Cliff")
            if report.playtime_cliff:
                fig = go.Figure(
                    go.Bar(
                        x=[b.bucket for b in report.playtime_cliff],
                        y=[b.positive_pct for b in report.playtime_cliff],
                        marker_color="#58a6ff",
                        text=[f"{b.positive_pct}%" for b in report.playtime_cliff],
                        textposition="outside",
                    )
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#161b22",
                    plot_bgcolor="#161b22",
                    yaxis=dict(range=[0, 105], title="Positive %", gridcolor="#21262d"),
                    xaxis=dict(title="Playtime at Review"),
                    margin=dict(l=20, r=20, t=20, b=20),
                    height=300,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No playtime-bucket data returned for this query.")
            if report.anomaly_note:
                st.caption(report.anomaly_note)

    with col_right:
        with st.container(border=True):
            st.subheader("Top Competitors")
            if report.competitors:
                rows = [
                    {
                        "Game": c.name,
                        "Price ($)": c.price_usd,
                        "Reviews": c.total_reviews,
                        "Positive %": c.positive_pct,
                        "Bayesian %": c.bayesian_pct,
                    }
                    for c in report.competitors
                ]
                st.dataframe(rows, use_container_width=True, hide_index=True, height=300)
            else:
                st.info("No competitor table returned.")

    with st.container(border=True):
        st.subheader("Strategy Report")
        do_col, dont_col = st.columns(2)
        with do_col:
            st.markdown("**Do**")
            for item in report.dos:
                st.markdown(f"- {item}")
        with dont_col:
            st.markdown("**Don't**")
            for item in report.donts:
                st.markdown(f"- {item}")

        if report.cited_quotes:
            st.divider()
            st.markdown("**Cited Player Quotes**")
            for q in report.cited_quotes:
                st.markdown(f"> *\"{q}\"*")

    with st.expander("Agent Execution Trace"):
        st.code("\n".join(trace_lines), language="text")
