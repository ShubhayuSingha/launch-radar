"""Minimalist dark-mode Bento Grid UI for LaunchRadar."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.agent.graph import run_investigation
from src.agent.schemas import InvestigationReport
from src.db.bootstrap import ensure_processed_data

st.set_page_config(page_title="LaunchRadar", layout="wide")


@st.cache_resource
def _init_data() -> bool:
    ensure_processed_data()
    return True


_init_data()

st.markdown(
    """
    <style>
        [data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { display: none; }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1.2rem;
            max-width: 1400px;
        }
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
        h1, h2, h3, h4 {
            color: #f0f6fc;
            font-weight: 600;
            margin-top: 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if "query_text" not in st.session_state:
    st.session_state.query_text = ""
if "last_output" not in st.session_state:
    st.session_state.last_output = None

# Slim header
h_left, h_right = st.columns([3, 2])
with h_left:
    st.markdown("### LaunchRadar &nbsp;·&nbsp; <span style='color:#8b949e;font-size:0.85rem;font-weight:400;'>Steam Market, Playtime-Cliff & Sentiment Agent</span>", unsafe_allow_html=True)
with h_right:
    st.markdown(
        "<div style='text-align:right;color:#8b949e;font-size:0.8rem;padding-top:6px;'>"
        "Neo4j Aura (2k games) &nbsp;|&nbsp; DuckDB (60k playtime rows) &nbsp;|&nbsp; ChromaDB (8k reviews)"
        "</div>",
        unsafe_allow_html=True,
    )

# Single-line search form (Enter OR clicking Run submits) + Help
form_col, help_col = st.columns([7, 0.8])
with form_col:
    with st.form("search_form", border=False):
        s_col, b_col = st.columns([6, 1])
        query_input = s_col.text_input(
            "Prompt",
            value=st.session_state.query_text,
            placeholder="Ask about a genre combo, pricing tier, or specific Steam game...",
            label_visibility="collapsed",
        )
        run_clicked = b_col.form_submit_button("Run", type="primary", use_container_width=True)
with help_col:
    with st.popover("Help", use_container_width=True):
        st.markdown("**How to Use LaunchRadar**")
        st.markdown(
            "Type any question about a Steam genre combination, pricing tier, or specific game "
            "and click **Run**. The agent queries **Neo4j**, **DuckDB**, **ChromaDB**, and the "
            "**Live Steam API** to build a verified report."
        )
        st.markdown("**What Each Section Means**")
        st.markdown(
            "- **Verdict & Median Price:** Feasibility and market benchmarks ranked by **Bayesian Score** "
            "(smooths small-sample games so 3-review titles don't outrank major hits).\n"
            "- **Playtime Cliff (`<2h` to `30h+`):** Compares Steam's `<2h` refund window against `30h+` "
            "veteran retention. Low `<2h` = crashes/onboarding friction; low `30h+` = endgame drop-off.\n"
            "- **Competitor Benchmarks:** Top matching games with review volume and Bayesian %.\n"
            "- **Do / Don't & Cited Quotes:** Actionable guidance backed by real player reviews.\n"
            "- **Agent Execution Trace:** Exact tool calls made and **Grounding Verification** status."
        )
        st.markdown("**Example Prompts (1 per run)**")
        st.code("Can I combine Roguelike and Open World? What are the dos and don'ts?", language="text")
        st.code("Analyze Call of Duty (app_id 1938090): check playtime cliff and sentiment drops.", language="text")
        st.code("Analyze Hades II (app_id 1145350) using live Steam data and compare to Hades.", language="text")

active_query = query_input.strip() if run_clicked else None

if active_query:
    st.session_state.query_text = active_query
    with st.spinner("Running LaunchRadar agent (Neo4j -> DuckDB -> ChromaDB)..."):
        try:
            st.session_state.last_output = run_investigation(active_query)
        except Exception as exc:
            st.error(f"Agent error: {exc}")

output = st.session_state.last_output
if output and output.get("report"):
    report: InvestigationReport = output["report"]
    trace_lines: list[str] = output.get("trace", [])
    issues: list[str] = output.get("verification_issues", [])

    if report.sample_size_warning:
        st.warning(report.sample_size_warning)

    # Row 1: KPIs + Summary (Left) | Playtime Cliff Chart (Right)
    r1_left, r1_right = st.columns([1.15, 1])

    with r1_left:
        with st.container(border=True):
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Verdict",
                report.feasibility_verdict,
                help="Overall market feasibility or diagnostic signal based on competitor ratings, retention, and sample size.",
            )
            k2.metric(
                "Competitors",
                str(report.competitors_found),
                help="Number of matching Steam games found in Neo4j/DuckDB for this query.",
            )
            k3.metric(
                "Median Price",
                f"${report.median_price_usd:.2f}" if report.median_price_usd is not None else "N/A",
                help="Median USD launch/store price across matching games in DuckDB.",
            )
            early = next((b for b in report.playtime_cliff if b.bucket == "<2h"), None)
            k4.metric(
                "<2h Positive",
                f"{early.positive_pct}%" if early else "N/A",
                help="Positive recommendation rate for reviews written within Steam's 2-hour refund window.",
            )

            st.divider()
            st.markdown(
                "**Executive Summary**",
                help="High-level synthesis grounded in Neo4j, DuckDB, ChromaDB, and Steam API outputs.",
            )
            st.write(report.summary)
            if issues:
                st.caption(f"Grounding warnings: {len(issues)}")
            else:
                st.caption("Grounding verified: all cited competitors and quotes matched tool outputs.")

    with r1_right:
        with st.container(border=True):
            st.markdown(
                "**Playtime Cliff (Positive % by Hours Played)**",
                help="Compares positive % across <2h (refund window), 2-10h, 10-30h, and 30h+ (veterans). Labels show % and (review count).",
            )
            if report.playtime_cliff:
                colors = [
                    "#f85149" if b.positive_pct < 60 else "#58a6ff" if b.positive_pct < 80 else "#3fb950"
                    for b in report.playtime_cliff
                ]
                fig = go.Figure(
                    go.Bar(
                        x=[b.bucket for b in report.playtime_cliff],
                        y=[b.positive_pct for b in report.playtime_cliff],
                        marker_color=colors,
                        text=[f"{b.positive_pct}% ({b.review_count})" for b in report.playtime_cliff],
                        textposition="outside",
                    )
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#161b22",
                    plot_bgcolor="#161b22",
                    yaxis=dict(range=[0, 112], title="Positive %", gridcolor="#21262d"),
                    xaxis=dict(title=None),
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=230,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No playtime-bucket data returned for this query.")
            if report.anomaly_note:
                st.caption(report.anomaly_note)

    # Row 2: Do's & Don'ts + Quotes (Left) | Competitor Table + Trace (Right)
    r2_left, r2_right = st.columns([1.15, 1])

    with r2_left:
        with st.container(border=True):
            do_col, dont_col = st.columns(2)
            with do_col:
                st.markdown(
                    "**Do**",
                    help="Recommended product, pricing, or engineering actions backed by the data.",
                )
                for item in report.dos:
                    st.markdown(f"- {item}")
            with dont_col:
                st.markdown(
                    "**Don't**",
                    help="Pitfalls, bugs, or retention traps observed in competitor failures.",
                )
                for item in report.donts:
                    st.markdown(f"- {item}")

            pos_quotes = getattr(report, "positive_quotes", [])
            neg_quotes = getattr(report, "negative_quotes", [])
            if pos_quotes or neg_quotes:
                st.divider()
                pos_col, neg_col = st.columns(2)
                with pos_col:
                    st.markdown(
                        "**Positive Quotes**",
                        help="Substantive positive Steam reviews retrieved from ChromaDB (joke/meme reviews filtered).",
                    )
                    if pos_quotes:
                        for q in pos_quotes:
                            st.markdown(f"> *\"{q}\"*")
                    else:
                        st.caption("No substantive positive quotes retrieved.")
                with neg_col:
                    st.markdown(
                        "**Negative Quotes**",
                        help="Substantive negative Steam reviews retrieved from ChromaDB (joke/meme reviews filtered).",
                    )
                    if neg_quotes:
                        for q in neg_quotes:
                            st.markdown(f"> *\"{q}\"*")
                    else:
                        st.caption("No substantive negative quotes retrieved.")

    with r2_right:
        with st.container(border=True):
            st.markdown(
                "**Competitor Benchmarks**",
                help="Top matching Steam games ranked by Bayesian confidence score.",
            )
            if report.competitors:
                rows = [
                    {
                        "Game": c.name,
                        "Price": f"${c.price_usd:.2f}",
                        "Reviews": c.total_reviews,
                        "Pos %": c.positive_pct,
                        "Bayes %": c.bayesian_pct,
                    }
                    for c in report.competitors
                ]
                st.dataframe(
                    rows,
                    use_container_width=True,
                    hide_index=True,
                    height=210,
                    column_config={
                        "Pos %": st.column_config.NumberColumn(
                            "Pos %",
                            help="Raw percentage of positive Steam recommendations.",
                            format="%.1f%%",
                        ),
                        "Bayes %": st.column_config.NumberColumn(
                            "Bayes %",
                            help="Bayesian-smoothed score (prior: 50 reviews @ 70%) so tiny games don't outrank major hits.",
                            format="%.1f%%",
                        ),
                    },
                )
            else:
                st.info("No competitor table returned.")

            with st.expander("Agent Execution Trace", expanded=True):
                st.code("\n".join(trace_lines), language="text")
