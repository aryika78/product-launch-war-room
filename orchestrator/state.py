"""
Shared state for the LangGraph workflow.

WHY DO WE NEED A SHARED STATE?
Think of it like a whiteboard in a meeting room. Each agent walks up to the whiteboard,
reads what others have written, and adds their own analysis. The whiteboard IS the state.

In LangGraph, the state is a TypedDict that flows through the graph. Each node (agent)
receives the current state, does its work, and returns an updated state.

HOW IT WORKS:
1. We define the shape of the state (what fields exist)
2. Each agent function takes the state as input
3. Each agent returns a dict with the fields it wants to update
4. LangGraph merges the updates into the state automatically

PARALLEL AGENTS AND REDUCERS:
When PM, Marketing, and SRE run in parallel, they all try to update "agent_votes"
and "trace_log" at the same time. LangGraph doesn't know how to merge these by default.

Solution: We use "Annotated" with a reducer function. A reducer tells LangGraph
HOW to combine multiple updates to the same field.
- For agent_votes: merge dictionaries (combine all votes into one dict)
- For trace_log: concatenate lists (add all log entries together)
"""

from typing import TypedDict, Optional, Annotated
import operator


def merge_dicts(original: dict, update: dict) -> dict:
    """
    Reducer for agent_votes: merges two dictionaries.

    When PM writes {"pm": "Pause"} and Marketing writes {"marketing": "Proceed"}
    at the same time, this function combines them into:
    {"pm": "Pause", "marketing": "Proceed"}
    """
    merged = original.copy() if original else {}
    merged.update(update)
    return merged


def merge_lists(original: list, update: list) -> list:
    """
    Reducer for trace_log: concatenates two lists.

    When PM adds ["PM started..."] and Marketing adds ["Marketing started..."]
    at the same time, this combines them into one list.
    """
    orig = original if original else []
    upd = update if update else []
    return orig + upd


class WarRoomState(TypedDict):
    """
    The shared state that flows through the entire war room workflow.

    Every agent reads from this and writes back to it.
    Think of each field as a section on the shared whiteboard.

    Fields with Annotated[..., reducer] can be updated by parallel agents safely.
    """

    # === INPUTS (set once at the start, never changed) ===
    metrics_data: dict          # Raw metrics loaded from CSV (metric_name -> list of values)
    dates: list[str]            # List of dates corresponding to metric values
    feedback_data: list[dict]   # Raw user feedback loaded from JSON
    release_notes: str          # Feature description and known issues

    # === AGENT REPORTS (each agent fills in their OWN section — no conflict) ===
    data_analyst_report: Optional[dict]
    pm_report: Optional[dict]
    marketing_report: Optional[dict]
    sre_report: Optional[dict]
    risk_report: Optional[dict]
    synthesizer_report: Optional[dict]

    # === CONTROL FLOW ===
    round_number: int
    confidence_score: float

    # These fields use REDUCERS because parallel agents update them simultaneously
    agent_votes: Annotated[dict, merge_dicts]       # Merges votes from parallel agents
    trace_log: Annotated[list[str], merge_lists]    # Concatenates log entries

    # === FINAL OUTPUT ===
    final_decision: Optional[dict]
