"""
LangGraph workflow — the brain of the war room.

THIS IS THE MOST IMPORTANT FILE. Here's what it does:

1. Defines the GRAPH: which agent runs when, in what order
2. Handles PARALLEL execution: PM, Marketing, SRE run at the same time
3. Implements the DEBATE LOOP: Risk agent can send everyone back for another round
4. Compiles the FINAL DECISION

HOW LANGGRAPH WORKS (simple explanation):
- You create a "StateGraph" — it's like a flowchart
- You add "nodes" — each node is a function (our agent functions)
- You add "edges" — connections between nodes (who runs after whom)
- You can add "conditional edges" — branches based on conditions (if confidence < 60, loop back)
- When you "compile" the graph, it becomes a runnable app

THE FLOW:
    Load Data → Data Analyst → [PM, Marketing, SRE] (parallel) → Risk → Confidence Check
                                                                              ↓
                                                        If < 60% → Loop back to Data Analyst
                                                        If ≥ 60% → Decision Synthesizer → Output
"""

import logging

from langgraph.graph import StateGraph, END

from orchestrator.state import WarRoomState
from agents.data_analyst_agent import run_data_analyst
from agents.pm_agent import run_pm_agent
from agents.marketing_agent import run_marketing_agent
from agents.sre_agent import run_sre_agent
from agents.risk_agent import run_risk_agent
from agents.synthesizer_agent import run_synthesizer_agent
from config import CONFIDENCE_THRESHOLD, MAX_DEBATE_ROUNDS

logger = logging.getLogger("war_room")


def should_loop_or_decide(state: WarRoomState) -> str:
    """
    Conditional edge: decides whether to loop back or proceed to final decision.

    This is the KEY feature that makes our system smart:
    - If the Risk agent says confidence is low (<60%), we go back for another analysis round
    - But we cap it at MAX_DEBATE_ROUNDS (2) to prevent infinite loops
    - This simulates a real war room where someone says "I'm not convinced, let's look again"

    Returns:
        "loop_back" or "synthesize" — LangGraph uses this to pick the next node
    """
    confidence = state.get("confidence_score", 0)
    current_round = state.get("round_number", 1)

    if confidence < CONFIDENCE_THRESHOLD and current_round < MAX_DEBATE_ROUNDS:
        logger.info(
            f"[DECISION] Confidence {confidence}% < {CONFIDENCE_THRESHOLD}% threshold. "
            f"Looping back for round {current_round + 1}."
        )
        return "loop_back"
    else:
        if confidence >= CONFIDENCE_THRESHOLD:
            logger.info(f"[DECISION] Confidence {confidence}% >= {CONFIDENCE_THRESHOLD}%. Proceeding to synthesis.")
        else:
            logger.info(f"[DECISION] Max rounds ({MAX_DEBATE_ROUNDS}) reached. Proceeding to synthesis.")
        return "synthesize"


def increment_round(state: WarRoomState) -> dict:
    """Simple node that bumps the round counter before re-analysis."""
    new_round = state.get("round_number", 1) + 1
    return {
        "round_number": new_round,
        "trace_log": [f"[ROUND {new_round}] Re-analysis triggered due to low confidence"],
    }


def build_war_room_graph() -> StateGraph:
    """
    Build and compile the LangGraph workflow.

    This creates the entire flowchart:
    START → data_analyst → [pm, marketing, sre] → risk → check → synthesizer → END

    Returns:
        Compiled LangGraph application ready to .invoke()
    """
    # Create the graph with our state schema
    # WHY StateGraph? It manages the shared state automatically.
    # Each node function receives the state and returns updates to it.
    workflow = StateGraph(WarRoomState)

    # --- Add nodes (each node = one agent function) ---
    workflow.add_node("data_analyst", run_data_analyst)
    workflow.add_node("pm", run_pm_agent)
    workflow.add_node("marketing", run_marketing_agent)
    workflow.add_node("sre", run_sre_agent)
    workflow.add_node("risk", run_risk_agent)
    workflow.add_node("increment_round", increment_round)
    workflow.add_node("synthesizer", run_synthesizer_agent)

    # --- Define the flow (edges) ---

    # 1. Start with Data Analyst (needs to run first because others depend on its output)
    workflow.set_entry_point("data_analyst")

    # 2. After Data Analyst, run PM, Marketing, and SRE IN PARALLEL
    # HOW: When one node has edges to multiple nodes, LangGraph runs them simultaneously
    # WHY: These 3 agents are independent — they each read data_analyst_report
    # but don't need each other's output. Running in parallel saves ~40 seconds.
    workflow.add_edge("data_analyst", "pm")
    workflow.add_edge("data_analyst", "marketing")
    workflow.add_edge("data_analyst", "sre")

    # 3. After ALL THREE finish, Risk agent reviews everything
    # HOW: When multiple nodes have edges to the same node, LangGraph waits
    # for ALL of them to complete before running the target node.
    # So Risk only runs after PM + Marketing + SRE are ALL done.
    workflow.add_edge("pm", "risk")
    workflow.add_edge("marketing", "risk")
    workflow.add_edge("sre", "risk")

    # 4. After Risk agent, CONDITIONAL: loop back or proceed?
    workflow.add_conditional_edges(
        "risk",                          # Source node
        should_loop_or_decide,           # Function that returns "loop_back" or "synthesize"
        {
            "loop_back": "increment_round",  # If low confidence → bump round → re-analyze
            "synthesize": "synthesizer",      # If confident enough → make final decision
        }
    )

    # 5. After incrementing round, go back to Data Analyst
    workflow.add_edge("increment_round", "data_analyst")

    # 6. After Synthesizer, we're done
    workflow.add_edge("synthesizer", END)

    # Compile the graph into a runnable application
    app = workflow.compile()

    return app
