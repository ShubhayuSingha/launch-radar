"""LangGraph stateful workflow: Agent <-> Tools -> Synthesize -> Verify Grounding."""

from __future__ import annotations

import time
from typing import Annotated, Any, Callable, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.agent.prompts import INVESTIGATOR_SYSTEM_PROMPT, SYNTHESIZER_SYSTEM_PROMPT
from src.agent.schemas import InvestigationReport, verify_report_grounding
from src.config import settings
from src.tools.market_tools import ALL_TOOLS

GOOGLE_FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
]


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    report: InvestigationReport | None
    verification_issues: list[str]
    trace: list[str]


def _is_429_error(exc: Exception) -> bool:
    """Return True only when the exception is an HTTP 429 / RESOURCE_EXHAUSTED rate limit."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def _make_llm(model_name: str | None = None):
    if settings.llm_provider.lower() == "openai" and settings.openai_api_key:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model="gpt-4o-mini", api_key=settings.openai_api_key, temperature=0)

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name or GOOGLE_FALLBACK_MODELS[0],
        google_api_key=settings.google_api_key,
        temperature=0,
    )


def invoke_with_429_fallback(
    runnable_factory: Callable[[Any], Any],
    payload: Any,
    trace: list[str] | None = None,
    models: list[str] | None = None,
    retries_per_model: int = 3,
    retry_delay_sec: float = 1.5,
) -> Any:
    """Invoke an LLM runnable with retries per model; fall back ONLY on 429 errors."""
    if settings.llm_provider.lower() == "openai" and settings.openai_api_key:
        return runnable_factory(_make_llm()).invoke(payload)

    model_chain = models or GOOGLE_FALLBACK_MODELS
    last_exc: Exception | None = None

    for idx, model_name in enumerate(model_chain):
        runnable = runnable_factory(_make_llm(model_name))
        for attempt in range(1, retries_per_model + 1):
            try:
                return runnable.invoke(payload)
            except Exception as exc:
                if not _is_429_error(exc):
                    raise
                last_exc = exc
                if trace is not None:
                    trace.append(
                        f"[RateLimit 429] {model_name} attempt {attempt}/{retries_per_model}"
                    )
                if attempt < retries_per_model:
                    time.sleep(retry_delay_sec * attempt)
        if trace is not None and idx < len(model_chain) - 1:
            trace.append(f"[Fallback] Switching from {model_name} to {model_chain[idx + 1]}")

    assert last_exc is not None
    raise last_exc


def build_graph():
    """Compile the LangGraph investigation + verification state machine."""

    def investigator_node(state: AgentState) -> dict[str, Any]:
        msgs = [SystemMessage(content=INVESTIGATOR_SYSTEM_PROMPT), *state["messages"]]
        trace_entries = list(state.get("trace", []))
        response = invoke_with_429_fallback(
            lambda llm: llm.bind_tools(ALL_TOOLS),
            msgs,
            trace=trace_entries,
        )
        if isinstance(response, AIMessage) and response.tool_calls:
            for tc in response.tool_calls:
                trace_entries.append(f"[Tool Call] {tc['name']}({tc['args']})")
        return {"messages": [response], "trace": trace_entries}

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            tool_turns = sum(1 for m in state["messages"] if isinstance(m, ToolMessage))
            if tool_turns < 10:
                return "tools"
        return "synthesize"

    def synthesize_node(state: AgentState) -> dict[str, Any]:
        tool_texts = "\n".join(
            str(m.content) for m in state["messages"] if isinstance(m, ToolMessage)
        )
        prompt_msgs = [
            SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"User question: {state['messages'][0].content}\n\n"
                    f"Tool outputs:\n{tool_texts}\n\n"
                    f"Analyst notes:\n{state['messages'][-1].content}"
                )
            ),
        ]
        trace_entries = list(state.get("trace", []))
        report = invoke_with_429_fallback(
            lambda llm: llm.with_structured_output(InvestigationReport),
            prompt_msgs,
            trace=trace_entries,
        )
        issues = verify_report_grounding(report, tool_texts)
        if issues:
            trace_entries.append(f"[Verify] Grounding warnings: {issues}")
        else:
            trace_entries.append(
                "[Verify] All cited competitors and quotes verified against tool outputs."
            )
        return {"report": report, "verification_issues": issues, "trace": trace_entries}

    graph = StateGraph(AgentState)
    graph.add_node("investigator", investigator_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("investigator")
    graph.add_conditional_edges(
        "investigator",
        should_continue,
        {"tools": "tools", "synthesize": "synthesize"},
    )
    graph.add_edge("tools", "investigator")
    graph.add_edge("synthesize", END)

    return graph.compile()


def run_investigation(query: str) -> dict[str, Any]:
    """Run an end-to-end investigation for a natural-language user query."""
    app = build_graph()
    result = app.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "report": None,
            "verification_issues": [],
            "trace": [],
        }
    )
    return {
        "report": result.get("report"),
        "trace": result.get("trace", []),
        "verification_issues": result.get("verification_issues", []),
    }
