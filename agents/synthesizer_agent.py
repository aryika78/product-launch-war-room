"""
Decision Synthesizer Agent - the final decision maker in the war room.

WHAT IT DOES:
- Reads ALL agent reports and their individual votes
- Resolves disagreements (e.g., PM says Proceed but Risk says Roll Back)
- Applies weighted voting (Risk and SRE votes carry more weight for safety)
- Produces the final structured JSON output

WHY THIS AGENT EXISTS:
In a real war room, someone has to make the FINAL CALL. Even when agents disagree,
a decision must be made. The Synthesizer doesn't just count votes - it weighs them:
- Risk/Critic and SRE votes count more (safety-critical perspectives)
- It explains WHY it sided with certain agents over others
- It compiles the action plan with specific owners and deadlines

This is the LAST agent to run, and its output IS the final deliverable.
"""

import json
import logging
from datetime import datetime, timezone

from langchain_core.messages import SystemMessage, HumanMessage

from config import get_llm

logger = logging.getLogger("war_room.synthesizer")


def run_synthesizer_agent(state: dict) -> dict:
    """
    Decision Synthesizer agent node. Compiles the final structured decision.
    """
    round_num = state.get("round_number", 1)
    trace = [f"[FINAL] Decision Synthesizer compiling final decision after {round_num} round(s)..."]

    llm = get_llm("main")

    # Gather everything
    all_reports = {
        "data_analyst": state.get("data_analyst_report", {}),
        "pm": state.get("pm_report", {}),
        "marketing": state.get("marketing_report", {}),
        "sre": state.get("sre_report", {}),
        "risk": state.get("risk_report", {}),
    }
    votes = state.get("agent_votes", {})

    messages = [
        SystemMessage(content="""You are the Decision Synthesizer - the final authority in the war room.
Your job is to:
1. Review all agent reports and their votes
2. Resolve disagreements with clear reasoning
3. Apply weighted decision-making (safety-critical votes weigh more)
4. Produce the FINAL structured output

VOTING WEIGHTS:
- Risk/Critic: 1.5x weight (safety perspective)
- SRE: 1.5x weight (technical feasibility)
- Data Analyst: 1.0x weight (data-driven)
- PM: 1.0x weight (product perspective)
- Marketing: 0.8x weight (perception, less critical for safety)

You must produce the EXACT JSON structure below - this is the final deliverable:
{
  "decision": "Proceed / Pause / Roll Back",
  "rationale": {
    "key_drivers": ["driver 1 with evidence", "driver 2 with evidence", ...],
    "metric_evidence": [
      {"metric": "name", "value": "current", "concern": "why it matters"}
    ],
    "feedback_summary": {
      "overall_sentiment": "positive/negative/mixed",
      "key_themes": ["theme 1", "theme 2"],
      "critical_issues": ["issue 1", ...]
    }
  },
  "risk_register": [
    {
      "risk": "description",
      "severity": "high/medium/low",
      "likelihood": "high/medium/low",
      "mitigation": "how to address"
    }
  ],
  "action_plan_48h": [
    {
      "action": "specific action",
      "owner": "Engineering/Product/Marketing/Support",
      "priority": "P0/P1/P2",
      "deadline": "4h/12h/24h/48h"
    }
  ],
  "communication_plan": {
    "internal": "what to tell the team",
    "external": "what to tell users",
    "support_talking_points": ["point 1", "point 2"]
  },
  "confidence": {
    "score": number (0-100),
    "increase_if": ["what would increase confidence"]
  },
  "agent_votes": {
    "data_analyst": "vote",
    "pm": "vote",
    "marketing": "vote",
    "sre": "vote",
    "risk": "vote"
  },
  "dissenting_opinions": ["any agent that strongly disagreed and why"],
  "debate_rounds": number
}

Be decisive. Don't hedge - pick Proceed, Pause, or Roll Back and defend it clearly."""),
        HumanMessage(content=f"""Synthesize the final war room decision:

ALL AGENT REPORTS:
{json.dumps(all_reports, indent=2, default=str)}

AGENT VOTES:
{json.dumps(votes, indent=2)}

TOTAL DEBATE ROUNDS: {round_num}
FINAL CONFIDENCE SCORE FROM RISK AGENT: {state.get('confidence_score', 'N/A')}

Produce the final structured decision as JSON."""),
    ]

    response = llm.invoke(messages)
    trace.append("[FINAL] Decision Synthesizer completed. Final output generated.")

    try:
        final_decision = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
    except json.JSONDecodeError:
        final_decision = {"raw_response": response.content, "parse_error": True}

    # Add metadata
    final_decision["debate_rounds"] = round_num
    final_decision["agent_votes"] = votes
    final_decision["timestamp"] = datetime.now(timezone.utc).isoformat()

    logger.info(f"Final decision: {final_decision.get('decision', 'UNKNOWN')}")

    return {
        "synthesizer_report": final_decision,
        "final_decision": final_decision,
        "trace_log": trace,
    }
