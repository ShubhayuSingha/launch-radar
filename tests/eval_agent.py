"""Automated end-to-end evaluation suite for the SteamPlay Intelligence agent."""

from __future__ import annotations

import time
from dataclasses import dataclass

from src.agent.graph import run_investigation


@dataclass
class EvalCase:
    name: str
    prompt: str
    expected_tools: set[str]


EVAL_CASES = [
    EvalCase(
        name="niche_combo_roguelike_open_world",
        prompt="Can I combine Roguelike and Open World? What are the dos and don'ts?",
        expected_tools={"find_niche_games", "get_market_stats"},
    ),
    EvalCase(
        name="single_game_hades",
        prompt="Analyze Hades and summarize what players praise or complain about.",
        expected_tools={"find_game", "search_player_reviews"},
    ),
    EvalCase(
        name="whitespace_automation_tags",
        prompt="What tag pairs with Automation have high ratings and low competition?",
        expected_tools={"find_tag_opportunities"},
    ),
]


def run_evals() -> None:
    print("=== Running SteamPlay Intelligence Agent Evals ===\n")
    passed = 0

    for case in EVAL_CASES:
        t0 = time.perf_counter()
        result = run_investigation(case.prompt)
        elapsed = round(time.perf_counter() - t0, 2)

        report = result.get("report")
        trace = result.get("trace", [])
        issues = result.get("verification_issues", [])

        trace_blob = "\n".join(trace)
        tools_hit = all(tool in trace_blob for tool in case.expected_tools)
        schema_ok = bool(report and report.summary and (report.dos or report.donts))
        case_passed = tools_hit and schema_ok

        if case_passed:
            passed += 1

        print(f"[{ 'PASS' if case_passed else 'FAIL' }] {case.name} ({elapsed}s)")
        print(f"  Expected tools hit : {tools_hit} {sorted(case.expected_tools)}")
        print(f"  Schema complete    : {schema_ok}")
        print(f"  Grounding warnings : {len(issues)}")
        if report:
            print(f"  Verdict            : {report.feasibility_verdict} | Competitors: {report.competitors_found}")
        print()

    print(f"Summary: {passed}/{len(EVAL_CASES)} eval cases passed.")


if __name__ == "__main__":
    run_evals()
