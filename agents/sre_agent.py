"""
SRE/Engineering Agent — the technical expert in the war room.

WHAT IT DOES:
- Focuses on system health: crash rate, API latency, error rate
- Assesses hotfix feasibility: "can we fix this fast enough?"
- Evaluates rollback complexity: "how risky is it to undo?"
- Provides infrastructure-level insights

WHY THIS AGENT EXISTS:
In a real war room, when the PM says "should we pause?", the engineer says:
"If we pause, here's what it takes to fix it. If we roll back, it takes 15 minutes
but we lose the database migration. If we proceed, we need a hotfix in 4 hours."
This practical engineering perspective is what makes the decision actionable.

SRE = Site Reliability Engineer — the person responsible for keeping systems running.
"""

import json
import logging

from langchain_core.messages import SystemMessage, HumanMessage

from config import get_llm

logger = logging.getLogger("war_room.sre")


def run_sre_agent(state: dict) -> dict:
    """
    SRE/Engineering agent node. Assesses system health and hotfix feasibility.
    """
    round_num = state.get("round_number", 1)
    trace = [f"[ROUND {round_num}] SRE/Engineering Agent starting assessment..."]

    llm = get_llm("main")

    # Extract technical metrics from the data analyst report
    data_report = state.get("data_analyst_report", {})

    risk_feedback = ""
    if round_num > 1 and state.get("risk_report"):
        risk_feedback = (
            "\n\nRisk Agent concerns from previous round:\n"
            + json.dumps(state["risk_report"].get("challenges", []), indent=2)
            + "\nAddress engineering-related concerns."
        )

    messages = [
        SystemMessage(content="""You are a Senior SRE (Site Reliability Engineer) in a product launch war room.
Your role is to:
1. Assess system stability (crash rate, latency, error rate)
2. Evaluate if metrics breach alerting thresholds
3. Estimate hotfix feasibility and timeline
4. Assess rollback complexity and risks
5. Provide an infrastructure-level recommendation

You must produce a JSON report:
{
  "system_health_score": number (0-100, where 100 is perfectly healthy),
  "threshold_breaches": [
    {"metric": "...", "current": number, "threshold": number, "severity": "warning/critical"}
  ],
  "stability_assessment": "stable/degraded/critical",
  "hotfix_analysis": {
    "feasibility": "straightforward/complex/uncertain",
    "estimated_time": "X hours",
    "required_actions": ["action 1", "action 2"],
    "risks": ["risk of hotfix 1", ...]
  },
  "rollback_analysis": {
    "complexity": "simple/moderate/complex",
    "estimated_time": "X minutes",
    "data_risks": "description of any data migration concerns",
    "side_effects": ["side effect 1", ...]
  },
  "infrastructure_concerns": ["concern 1", ...],
  "recommendation": "Proceed with monitoring / Pause and hotfix / Immediate rollback",
  "vote": "Proceed / Pause / Roll Back",
  "confidence": number (0-100)
}

Think like an engineer: be specific about timelines and technical feasibility.
Reference actual metrics and thresholds from the release notes."""),
        HumanMessage(content=f"""Assess the technical health of this launch (Round {round_num}):

RELEASE NOTES (includes monitoring thresholds):
{state['release_notes']}

DATA ANALYST FINDINGS:
{json.dumps(data_report, indent=2, default=str)}
{risk_feedback}

Provide your SRE assessment as JSON."""),
    ]

    response = llm.invoke(messages)
    trace.append(f"[ROUND {round_num}] SRE/Engineering Agent completed assessment")

    try:
        report = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
    except json.JSONDecodeError:
        report = {"raw_response": response.content, "parse_error": True}

    votes = {"sre": report.get("vote", "Pause")}

    logger.info(f"SRE report generated (Round {round_num}): vote = {votes['sre']}")

    return {
        "sre_report": report,
        "agent_votes": votes,
        "trace_log": trace,
    }
