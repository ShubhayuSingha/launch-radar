"""Minimalist dark-mode Streamlit UI for LaunchRadar."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.agent.graph import run_investigation
from src.agent.schemas import InvestigationReport

st.set_page_config(
    page_title="LaunchRadar",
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

st.title("LaunchRadar")
st.caption("Market feasibility, playtime-cliff anomalies, and review root-cause analysis.")

with st.container(border=True):
    query = st.text_input(
        "Investigation Prompt",
        placeholder="e.g. Can I combine Roguelike and Open World? What are the dos and don'ts?",
    )
    run_clicked = st.button("Run Investigation", type="primary")

report: InvestigationReport | None = None
trace_lines: list[str] = []

if run_clicked:
    if not query.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Investigating across Neo4j, DuckDB, and ChromaDB..."):
            try:
                output = run_investigation(query.strip())
                report = output["report"]
                trace_lines = output["trace"]
            except Exception as exc:
                st.error(f"Agent error: {exc}")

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
