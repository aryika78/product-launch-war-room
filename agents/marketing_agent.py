"""
Marketing/Comms Agent - the perception manager in the war room.

WHAT IT DOES:
- Calls the analyze_sentiment() tool on user feedback
- Assesses public perception and brand risk
- Drafts communication plans (what to tell users, what to tell the team)

WHY THIS AGENT IS UNIQUE:
While the Data Analyst looks at numbers and the PM looks at product success,
the Marketing agent asks: "How do users FEEL about this? What are they saying?
What should WE say in response?" This is the voice-of-the-customer perspective.
"""

import json
import logging

from langchain_core.messages import SystemMessage, HumanMessage

from config import get_llm
from tools.sentiment_tools import analyze_sentiment

logger = logging.getLogger("war_room.marketing")


def run_marketing_agent(state: dict) -> dict:
    """
    Marketing/Comms agent node. Analyzes sentiment and drafts comms plan.
    """
    round_num = state.get("round_number", 1)
    trace = [f"[ROUND {round_num}] Marketing/Comms Agent starting analysis..."]

    # --- Call the sentiment analysis tool ---
    feedback_data = state["feedback_data"]
    sentiment_results = analyze_sentiment.invoke({"feedback_entries": feedback_data})
    trace.append(f"[ROUND {round_num}] Marketing Agent ran analyze_sentiment on {len(feedback_data)} entries")

    llm = get_llm("main")

    # Previous risk feedback if round 2+
    risk_feedback = ""
    if round_num > 1 and state.get("risk_report"):
        risk_feedback = (
            "\n\nRisk Agent concerns from previous round:\n"
            + json.dumps(state["risk_report"].get("challenges", []), indent=2)
            + "\nAddress communication-related concerns."
        )

    messages = [
        SystemMessage(content="""You are a Marketing/Communications Lead in a product launch war room.
Your role is to:
1. Interpret user sentiment and public perception
2. Identify reputation risks
3. Draft communication plans for different scenarios
4. Advise on messaging strategy

You must produce a JSON report:
{
  "sentiment_summary": {
    "overall": "positive/negative/mixed",
    "positive_pct": number,
    "negative_pct": number,
    "trend": "improving/worsening/stable"
  },
  "perception_risks": ["risk 1", "risk 2", ...],
  "recurring_complaints": ["complaint 1 with count", ...],
  "positive_signals": ["positive theme 1", ...],
  "communication_plan": {
    "internal": {
      "audience": "engineering, support, leadership",
      "key_message": "...",
      "tone": "..."
    },
    "external": {
      "audience": "users, social media",
      "key_message": "...",
      "tone": "...",
      "channel": "in-app banner / email / social media"
    },
    "support_talking_points": ["point 1", "point 2", ...]
  },
  "brand_risk_level": "low/medium/high",
  "vote": "Proceed / Pause / Roll Back",
  "confidence": number (0-100)
}

Be specific about messaging. What exactly should we say to users who are complaining?"""),
        HumanMessage(content=f"""Assess the communication landscape for this launch (Round {round_num}):

SENTIMENT ANALYSIS RESULTS (from VADER tool):
{json.dumps(sentiment_results, indent=2, default=str)}

DATA ANALYST CONTEXT:
{json.dumps(state.get('data_analyst_report', {}).get('key_findings', []), indent=2, default=str)}

RAW FEEDBACK SAMPLES (most negative):
{json.dumps(sentiment_results.get('most_negative', []), indent=2, default=str)}

RAW FEEDBACK SAMPLES (most positive):
{json.dumps(sentiment_results.get('most_positive', []), indent=2, default=str)}
{risk_feedback}

Provide your marketing assessment as JSON."""),
    ]

    response = llm.invoke(messages)
    trace.append(f"[ROUND {round_num}] Marketing/Comms Agent completed analysis")

    try:
        report = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
    except json.JSONDecodeError:
        report = {"raw_response": response.content, "parse_error": True}

    # Include raw sentiment data in the report
    report["sentiment_tool_output"] = sentiment_results

    votes = {"marketing": report.get("vote", "Pause")}

    logger.info(f"Marketing report generated (Round {round_num}): vote = {votes['marketing']}")

    return {
        "marketing_report": report,
        "agent_votes": votes,
        "trace_log": trace,
    }
