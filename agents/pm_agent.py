"""
Product Manager (PM) Agent — the decision framer in the war room.

WHAT IT DOES:
- Reads the release notes (what was launched and why)
- Reads the Data Analyst's findings
- Defines success criteria and checks if they're being met
- Frames the go/no-go question with a clear recommendation

WHY THE PM AGENT MATTERS:
In a real war room, the PM is the one who says "the goal of this feature was X,
and here's whether we're achieving X." They translate raw data into business impact.
"""

import json
import logging

from langchain_core.messages import SystemMessage, HumanMessage

from config import get_llm

logger = logging.getLogger("war_room.pm")


def run_pm_agent(state: dict) -> dict:
    """
    PM agent node. Evaluates launch against success criteria.
    """
    round_num = state.get("round_number", 1)
    trace = [f"[ROUND {round_num}] Product Manager starting evaluation..."]

    llm = get_llm("main")

    # Previous risk feedback if round 2+
    risk_feedback = ""
    if round_num > 1 and state.get("risk_report"):
        risk_feedback = (
            "\n\nRisk Agent concerns from previous round:\n"
            + json.dumps(state["risk_report"].get("challenges", []), indent=2)
            + "\nAddress these in your updated assessment."
        )

    messages = [
        SystemMessage(content="""You are a Senior Product Manager in a product launch war room.
Your role is to:
1. Define what "success" looks like for this launch
2. Evaluate whether the launch is meeting those criteria
3. Assess the user impact (both positive and negative)
4. Frame a clear go/no-go recommendation

You must produce a JSON report:
{
  "success_criteria": [
    {"criterion": "description", "status": "met/partially_met/not_met", "evidence": "..."}
  ],
  "user_impact_assessment": {
    "positive_impacts": ["..."],
    "negative_impacts": ["..."],
    "net_assessment": "positive/negative/mixed"
  },
  "launch_health": "healthy/concerning/critical",
  "recommendation": "Proceed / Pause / Roll Back",
  "reasoning": "2-3 sentence justification referencing specific metrics",
  "conditions_for_proceed": ["what would need to be true to proceed"],
  "vote": "Proceed / Pause / Roll Back",
  "confidence": number (0-100)
}

Think like a PM: balance user value against risk. Don't just look at numbers —
consider the STORY the data tells about user experience."""),
        HumanMessage(content=f"""Evaluate this product launch (Round {round_num}):

RELEASE NOTES:
{state['release_notes']}

DATA ANALYST FINDINGS:
{json.dumps(state.get('data_analyst_report', {}), indent=2, default=str)}
{risk_feedback}

Provide your PM assessment as JSON."""),
    ]

    response = llm.invoke(messages)
    trace.append(f"[ROUND {round_num}] Product Manager completed evaluation")

    try:
        report = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
    except json.JSONDecodeError:
        report = {"raw_response": response.content, "parse_error": True}

    # Only return THIS agent's vote — the reducer merges all votes
    votes = {"pm": report.get("vote", "Pause")}

    logger.info(f"PM report generated (Round {round_num}): vote = {votes['pm']}")

    return {
        "pm_report": report,
        "agent_votes": votes,
        "trace_log": trace,
    }
