"""
ARGUS Multi-Agent StateGraph powered by LangGraph.
Production-grade multi-agent architecture for the ARGUS Smart Glasses platform
with end-to-end latency profiling and telemetry logging.

Architecture:
               ┌─────────────────────────┐
               │       START NODE        │
               └────────────┬────────────┘
                            │
                            ▼
               ┌─────────────────────────┐
               │    SUPERVISOR NODE      │
               │  (Fast-Path Router)     │
               └────────────┬────────────┘
                            │
                  [Conditional Router]
      ┌───────────┬─────────┼─────────┬───────────┬───────────┬───────────┬───────────┐
      │ (scene)   │ (curr)  │ (ocr)   │ (obj)     │ (browser) │ (general) │ (tools)   │
      ▼           ▼         ▼         ▼           ▼           ▼           ▼           │
 ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐     │
 │ VISION  │ │CURRENCY │ │   OCR   │ │ OBJECT  │ │ BROWSER │ │ CONVERS.│ │  TOOLS  │     │
 │ AGENT   │ │ AGENT   │ │ AGENT   │ │ AGENT   │ │  AGENT  │ │  AGENT  │ │  NODE   │     │
 └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘     │
      │           │           │           │           │           │           │          │
      └───────────┴───────────┴───────────┼───────────┴───────────┴───────────┴──────────┘
                                          ▼
                                 ┌─────────────────┐
                                 │    END NODE     │
                                 └─────────────────┘
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, TypedDict
from langgraph.graph import END, StateGraph


# ── State Schema Definition ──────────────────────────
class ARGUSState(TypedDict):
    user_query: str
    intent: str
    pil_image: Optional[Any]
    response: str
    history: List[Dict[str, Any]]
    error: Optional[str]
    metrics: Dict[str, float]  # Tracks timestamps and node latencies (ms)


def safe_print(msg: str) -> None:
    """Print message safely on Windows/Linux terminals without UnicodeEncodeError."""
    try:
        print(msg)
    except UnicodeEncodeError:
        clean_msg = msg.encode("ascii", "ignore").decode("ascii")
        print(clean_msg)


def build_argus_graph(assistant_engine):
    """
    Builds and compiles the production-grade LangGraph StateGraph for ARGUS.
    Features isolated error handling, precision latency tracking, and structured telemetry.
    """
    builder = StateGraph(ARGUSState)

    # ── Node 1: Supervisor Node (Fast-Path Intent Router) ─────
    def supervisor_node(state: ARGUSState) -> Dict[str, Any]:
        query = state.get("user_query", "").strip()
        metrics: Dict[str, float] = dict(state.get("metrics") or {})

        if not query:
            metrics["router_latency_ms"] = 0.0
            return {"intent": "general", "metrics": metrics, "error": None}

        t0 = time.perf_counter()
        try:
            intent = assistant_engine.classify_intent(query)
            router_ms = (time.perf_counter() - t0) * 1000.0
            metrics["router_latency_ms"] = router_ms
            safe_print(f"  [LangGraph Supervisor] Classified intent -> '{intent}' ({router_ms:.1f}ms)")
            return {"intent": intent, "metrics": metrics, "error": None}
        except Exception as e:
            router_ms = (time.perf_counter() - t0) * 1000.0
            metrics["router_latency_ms"] = router_ms
            safe_print(f"  [LangGraph Supervisor] Router error ({router_ms:.1f}ms): {e}")
            return {"intent": "general", "metrics": metrics, "error": str(e)}

    # ── Telemetry Wrapper for Worker Nodes ───────────────────
    def _execute_worker(
        node_name: str,
        handler: Callable[[str], Any],
        state: ARGUSState,
        fallback_msg: str,
    ) -> Dict[str, Any]:
        query = state.get("user_query", "")
        intent = state.get("intent", "general")
        metrics: Dict[str, float] = dict(state.get("metrics") or {})

        t0 = time.perf_counter()
        try:
            response, ret_intent, extra = handler(query)
            node_ms = (time.perf_counter() - t0) * 1000.0
            router_ms = metrics.get("router_latency_ms", 0.0)
            total_ms = router_ms + node_ms

            metrics["node_latency_ms"] = node_ms
            metrics["total_latency_ms"] = total_ms

            safe_print(
                f"  [Telemetry] Route: {intent} | Router: {router_ms:.1f}ms | "
                f"Node: {node_ms:.1f}ms | Total: {total_ms:.1f}ms"
            )
            return {"response": response, "pil_image": extra, "metrics": metrics, "error": None}
        except Exception as e:
            node_ms = (time.perf_counter() - t0) * 1000.0
            router_ms = metrics.get("router_latency_ms", 0.0)
            total_ms = router_ms + node_ms

            metrics["node_latency_ms"] = node_ms
            metrics["total_latency_ms"] = total_ms

            safe_print(f"  [LangGraph {node_name}] Error: {e}")
            safe_print(
                f"  [Telemetry] Route: {intent} (ERROR) | Router: {router_ms:.1f}ms | "
                f"Node: {node_ms:.1f}ms | Total: {total_ms:.1f}ms"
            )
            return {
                "response": fallback_msg,
                "pil_image": None,
                "metrics": metrics,
                "error": str(e),
            }

    # ── Node 2: Conversational Agent Node ─────────────────────
    def conversational_agent_node(state: ARGUSState) -> Dict[str, Any]:
        safe_print("  [LangGraph Conversational Subagent] Generating response...")
        return _execute_worker(
            "Conversational Subagent",
            assistant_engine._handle_general,
            state,
            "I'm sorry, I encountered an issue processing your request.",
        )

    # ── Node 3: Vision Agent Node (Scene) ────────────────────
    def vision_agent_node(state: ARGUSState) -> Dict[str, Any]:
        safe_print("  [LangGraph Scene Subagent] Analyzing scene description...")
        return _execute_worker(
            "Scene Subagent",
            assistant_engine._handle_scene,
            state,
            "Sorry, I could not capture or analyze the scene right now.",
        )

    # ── Node 4: Currency Subagent Node ───────────────────────
    def currency_agent_node(state: ARGUSState) -> Dict[str, Any]:
        safe_print("  [LangGraph Currency Subagent] Detecting Indian currency notes/coins...")
        return _execute_worker(
            "Currency Subagent",
            assistant_engine._handle_currency,
            state,
            "Sorry, I was unable to detect the currency note or coin.",
        )

    # ── Node 5: OCR Subagent Node ─────────────────────────────
    def ocr_agent_node(state: ARGUSState) -> Dict[str, Any]:
        safe_print("  [LangGraph OCR Subagent] Reading text from frame...")
        return _execute_worker(
            "OCR Subagent",
            assistant_engine._handle_ocr,
            state,
            "Sorry, I was unable to read the text from the image.",
        )

    # ── Node 6: Object Location Subagent Node ─────────────────
    def object_agent_node(state: ARGUSState) -> Dict[str, Any]:
        safe_print("  [LangGraph Object Subagent] Detecting objects & spatial locations...")
        return _execute_worker(
            "Object Subagent",
            assistant_engine._handle_object,
            state,
            "Sorry, I could not identify the objects around you.",
        )

    # ── Node 7: Tools Node (Notes / Time / Date) ──────────────
    def tools_node(state: ARGUSState) -> Dict[str, Any]:
        query = state.get("user_query", "")
        intent = state.get("intent", "general")
        safe_print(f"  [LangGraph Tools Subagent] Executing action -> '{intent}'")

        if intent == "note":
            return _execute_worker(
                "Tools (Note)",
                assistant_engine._handle_note,
                state,
                "Sorry, I encountered an issue updating your notes.",
            )
        elif intent == "time":
            return _execute_worker(
                "Tools (Time)",
                assistant_engine._handle_time,
                state,
                "Sorry, I could not retrieve the current time.",
            )
        elif intent == "date":
            return _execute_worker(
                "Tools (Date)",
                assistant_engine._handle_date,
                state,
                "Sorry, I could not retrieve today's date.",
            )
        else:
            return _execute_worker(
                "Tools (General)",
                lambda q: ("Action completed.", intent, None),
                state,
                "Sorry, I encountered an issue executing this tool.",
            )

    # ── Node 8: Browser Automation Agent Node ─────────────────
    def browser_agent_node(state: ARGUSState) -> Dict[str, Any]:
        query = state.get("user_query", "")
        safe_print("  [LangGraph Browser Subagent] Dispatching browser command...")
        return _execute_worker(
            "Browser Subagent",
            assistant_engine._handle_browser,
            state,
            f"Sorry, could not dispatch browser command: {query}",
        )

    # ── Conditional Router Edge Function ─────────────────────
    def router_edge(state: ARGUSState) -> str:
        intent = state.get("intent", "general")
        if intent == "currency":
            return "currency_agent"
        elif intent == "ocr":
            return "ocr_agent"
        elif intent == "object":
            return "object_agent"
        elif intent == "scene":
            return "vision_agent"
        elif intent == "browser":
            return "browser_agent"
        elif intent in ["note", "time", "date"]:
            return "tools_node"
        else:
            return "conversational_agent"

    # ── Add Nodes ────────────────────────────────────────────
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("conversational_agent", conversational_agent_node)
    builder.add_node("vision_agent", vision_agent_node)
    builder.add_node("currency_agent", currency_agent_node)
    builder.add_node("ocr_agent", ocr_agent_node)
    builder.add_node("object_agent", object_agent_node)
    builder.add_node("browser_agent", browser_agent_node)
    builder.add_node("tools_node", tools_node)

    # ── Add Edges ────────────────────────────────────────────
    builder.set_entry_point("supervisor")

    builder.add_conditional_edges(
        "supervisor",
        router_edge,
        {
            "vision_agent": "vision_agent",
            "currency_agent": "currency_agent",
            "ocr_agent": "ocr_agent",
            "object_agent": "object_agent",
            "browser_agent": "browser_agent",
            "conversational_agent": "conversational_agent",
            "tools_node": "tools_node",
        },
    )

    builder.add_edge("conversational_agent", END)
    builder.add_edge("vision_agent", END)
    builder.add_edge("currency_agent", END)
    builder.add_edge("ocr_agent", END)
    builder.add_edge("object_agent", END)
    builder.add_edge("browser_agent", END)
    builder.add_edge("tools_node", END)

    # Compile StateGraph
    return builder.compile()
