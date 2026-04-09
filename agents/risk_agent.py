"""
Risk/Critic Agent - the skeptic in the war room.

WHAT IT DOES:
- Reads ALL other agents' reports
- Challenges assumptions and pokes holes
- Highlights risks that others might have missed
- Sets the confidence score (which controls the debate loop)

WHY THIS AGENT IS CRITICAL:
This is the agent that prevents groupthink. In a real war room, if everyone says
"it's fine, let's proceed" - the critic says "wait, what about X? You're ignoring Y."
This agent also controls the confidence score, which determines if we loop back for
another round of analysis. If it's not convinced, everyone goes back to the whiteboard.

This is the most powerful agent in the system because it controls the flow.
"""

import json
import logging

from langchain_core.messages import SystemMessage, HumanMessage

from config import get_llm

logger = logging.getLogger("war_room.risk")


def run_risk_agent(state: dict) -> dict:
    """
    Risk/Critic agent node. Challenges all findings and sets confidence score.
    """
    round_num = state.get("round_number", 1)
    trace = [f"[ROUND {round_num}] Risk/Critic Agent starting review..."]

    llm = get_llm("main")

    # Collect all agent reports
    all_reports = {
        "data_analyst": state.get("data_analyst_report", {}),
        "pm": state.get("pm_report", {}),
        "marketing": state.get("marketing_report", {}),
        "sre": state.get("sre_report", {}),
    }

    current_votes = state.get("agent_votes", {})

    round_context = ""
    if round_num > 1:
        round_context = (
            f"\n\nThis is round {round_num}. Your previous concerns should have been addressed. "
            "Evaluate whether agents have adequately responded to your challenges. "
            "If they have addressed your concerns, you may increase your confidence score."
        )

    messages = [
        SystemMessage(content="""You are a Risk Analyst / Critic in a product launch war room.
Your SOLE JOB is to be skeptical and find problems. You are the devil's advocate.

Your responsibilities:
1. Challenge each agent's conclusions - are they backed by evidence?
2. Identify risks that others missed or downplayed
3. Check for logical inconsistencies between agent reports
4. Demand additional evidence where conclusions are weak
5. Set an overall confidence score (0-100) for the collective decision

You must produce a JSON report:
{
  "challenges": [
    {
      "target_agent": "data_analyst/pm/marketing/sre",
      "challenge": "what you're questioning",
      "reasoning": "why this is a concern",
      "evidence_gap": "what data would resolve this"
    }
  ],
  "risk_register": [
    {
      "risk": "description",
      "severity": "low/medium/high/critical",
      "likelihood": "low/medium/high",
      "impact": "what happens if this risk materializes",
      "mitigation": "how to reduce this risk"
    }
  ],
  "inconsistencies": ["any contradictions between agent reports"],
  "missing_data": ["data points that would improve the decision"],
  "overall_assessment": "2-3 sentence summary of risk posture",
  "vote": "Proceed / Pause / Roll Back",
  "confidence": number (0-100)
}

CONFIDENCE SCORING RULES:
- Confidence measures how CERTAIN we are about the decision, NOT whether agents agree
- If metrics are volatile or zigzagging (improving one day, degrading the next) → LOW confidence
- If some metrics say "go" and others say "stop" → LOW confidence
- If there are data gaps, missing context, or too few data points → LOW confidence
- Agent consensus alone does NOT mean high confidence - the DATA must support the conclusion
- Only give confidence above 75 if the data clearly and consistently points in one direction
- If this is round 2+ and agents addressed your challenges with deeper analysis, you may increase confidence"""),
        HumanMessage(content=f"""Review all agent reports and challenge their conclusions (Round {round_num}):

AGENT REPORTS:
{json.dumps(all_reports, indent=2, default=str)}

CURRENT VOTES:
{json.dumps(current_votes, indent=2)}
{round_context}

Provide your risk assessment as JSON."""),
    ]

    response = llm.invoke(messages)
    trace.append(f"[ROUND {round_num}] Risk/Critic Agent completed review")

    try:
        report = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
    except json.JSONDecodeError:
        report = {"raw_response": response.content, "parse_error": True}

    votes = {"risk": report.get("vote", "Roll Back")}

    # Extract confidence score - this controls the debate loop!
    confidence = report.get("confidence", 50)

    logger.info(f"Risk report generated (Round {round_num}): vote = {votes['risk']}, confidence = {confidence}%")

    return {
        "risk_report": report,
        "confidence_score": confidence,
        "agent_votes": votes,
        "trace_log": trace,
    }
