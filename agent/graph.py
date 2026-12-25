from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Callable

from agent import nodes
from agent.state import SaarthiState, merge_profile
from privacy import mask_sensitive

log = logging.getLogger(__name__)
END = "__end__"

NODES: dict[str, Callable[[SaarthiState], dict[str, Any]]] = {
    "detect_language": nodes.detect_language,
    "extract_profile": nodes.extract_profile,
    "decide_next": nodes.decide_next,
    "ask_question": nodes.ask_question,
    "check_eligibility": nodes.check_eligibility,
    "explain": nodes.explain,
    "answer": nodes.answer,
    "review_profile": nodes.review_profile,
    "generate_readiness_pack": nodes.generate_readiness_pack,
    "decline": nodes.decline,
}

EDGES: dict[str, str | tuple[Callable[[SaarthiState], str], list[str]]] = {
    "detect_language": "extract_profile",
    "extract_profile": (
        nodes.route_after_extract,
        ["generate_readiness_pack", "review_profile", "decline", "answer", "decide_next"],
    ),
    "decide_next": (nodes.route_after_decide, ["ask_question", "check_eligibility"]),
    "check_eligibility": "explain",
    "ask_question": END,
    "explain": END,
    "answer": END,
    "review_profile": END,
    "generate_readiness_pack": END,
    "decline": END,
}
ENTRY = "detect_language"


def _build_langgraph() -> Any:
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END as LG_END, START, StateGraph

    builder = StateGraph(SaarthiState)
    for name, fn in NODES.items():
        builder.add_node(name, fn)
    builder.add_edge(START, ENTRY)
    for name, edge in EDGES.items():
        if isinstance(edge, tuple):
            router, targets = edge
            builder.add_conditional_edges(name, router, {t: t for t in targets})
        else:
            builder.add_edge(name, LG_END if edge == END else edge)
    return builder.compile(checkpointer=MemorySaver())


class MiniGraph:
    """Tiny stand-in with the same nodes, edges and reducers (used only without langgraph)."""

    def __init__(self) -> None:
        self._threads: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _apply(state: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
        out = dict(state)
        for key, value in update.items():
            if key == "messages":
                out[key] = [*out.get(key, []), *value]
            elif key == "profile":
                out[key] = merge_profile(out.get(key), value)
            else:
                out[key] = value
        return out

    def invoke(self, update: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        tid = config["configurable"]["thread_id"]
        state = self._apply(self._threads.get(tid, {}), update)
        node = ENTRY
        while node != END:
            state = self._apply(state, NODES[node](state))  # type: ignore[arg-type]
            edge = EDGES[node]
            node = edge[0](state) if isinstance(edge, tuple) else edge  # type: ignore[arg-type]
        self._threads[tid] = state
        return state

    def get_state_values(self, tid: str) -> dict[str, Any]:
        return dict(self._threads.get(tid, {}))


@lru_cache(maxsize=1)
def get_graph() -> Any:
    try:
        graph = _build_langgraph()
        log.info("Using LangGraph runtime")
        return graph
    except ImportError as exc:
        log.warning("langgraph not installed (%s); using built-in MiniGraph runner", exc)
        return MiniGraph()


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def run_turn(
    thread_id: str,
    text: str,
    ui_language: str = "auto",
    action: str = "",
    profile_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one user turn through the graph and return the full state."""
    redaction = mask_sensitive(text or "")
    if redaction.found:
        log.info("Masked %d sensitive number(s) in user input", len(redaction.findings))
    update: dict[str, Any] = {
        "user_input": redaction.text,
        "ui_language": ui_language,
        "action": action,
        "privacy_findings": redaction.findings,
        "profile_override": profile_override,
    }
    if redaction.text:
        update["messages"] = [{"role": "user", "content": redaction.text}]
    return dict(get_graph().invoke(update, _config(thread_id)))


def get_state(thread_id: str) -> dict[str, Any]:
    graph = get_graph()
    if isinstance(graph, MiniGraph):
        return graph.get_state_values(thread_id)
    snapshot = graph.get_state(_config(thread_id))
    return dict(snapshot.values) if snapshot else {}
