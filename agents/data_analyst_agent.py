"""
Data Analyst Agent — the numbers person in the war room.

WHAT IT DOES:
- Takes the raw metrics CSV data
- Calls tools: analyze_trends(), detect_anomalies(), find_correlations()
- Sends the tool results to the LLM for interpretation
- Produces a structured report: trends, anomalies, key findings

WHY IT RUNS FIRST:
Other agents need the data analysis before they can do their jobs.
The PM needs to know "is our success criteria met?" — that requires numbers.
The Marketing agent needs to know "how bad is it?" — also needs numbers.
"""

import json
import logging

from langchain_core.messages import SystemMessage, HumanMessage

from config import get_llm
from tools.metric_tools import analyze_trends, detect_anomalies
from tools.correlation_tools import find_correlations

logger = logging.getLogger("war_room.data_analyst")


def run_data_analyst(state: dict) -> dict:
    """
    Data Analyst agent node for the LangGraph workflow.

    This function:
    1. Extracts metrics data from the shared state
    2. Runs tools (analyze_trends, detect_anomalies, find_correlations)
    3. Sends results to LLM for interpretation
    4. Returns the analysis report to be added to the state
    """
    round_num = state.get("round_number", 1)
    # Only collect NEW trace entries — the reducer in state.py handles merging
    trace = [f"[ROUND {round_num}] Data Analyst starting analysis..."]

    metrics_data = state["metrics_data"]
    dates = state["dates"]

    # --- Step 1: Run tools on each metric ---
    # WHY tools and not just asking the LLM?
    # Because tools use REAL MATH. The LLM interprets the results, it doesn't compute them.
    trend_results = {}
    anomaly_results = {}

    for metric_name, values in metrics_data.items():
        # analyze_trends returns: {trend_direction, change_pct, recent_momentum, ...}
        trend_results[metric_name] = analyze_trends.invoke({
            "metric_name": metric_name,
            "values": values,
        })
        # detect_anomalies returns: {anomaly_count, anomalies: [{day, value, z_score, type}, ...]}
        anomaly_results[metric_name] = detect_anomalies.invoke({
            "metric_name": metric_name,
            "values": values,
        })

    # --- Step 2: Run correlation analysis ---
    correlation_results = find_correlations.invoke({
        "metrics_dict": metrics_data,
    })

    trace.append(f"[ROUND {round_num}] Data Analyst ran analyze_trends on {len(metrics_data)} metrics")
    trace.append(f"[ROUND {round_num}] Data Analyst ran detect_anomalies on {len(metrics_data)} metrics")
    trace.append(f"[ROUND {round_num}] Data Analyst ran find_correlations")

    # --- Step 3: Send results to LLM for interpretation ---
    llm = get_llm("main")

    # Build the prompt with tool results
    tool_output_text = json.dumps({
        "trends": trend_results,
        "anomalies": anomaly_results,
        "correlations": correlation_results,
    }, indent=2)

    # Previous risk feedback (if this is round 2+)
    risk_feedback = ""
    if round_num > 1 and state.get("risk_report"):
        risk_feedback = (
            "\n\nIMPORTANT — The Risk Agent had concerns in the previous round:\n"
            + json.dumps(state["risk_report"].get("challenges", []), indent=2)
            + "\nAddress these concerns with deeper analysis."
        )

    messages = [
        SystemMessage(content="""You are a Senior Data Analyst in a product launch war room.
Your job is to analyze quantitative metrics and present findings clearly.

You must produce a JSON report with this structure:
{
  "summary": "2-3 sentence overview of the data picture",
  "metric_analysis": [
    {
      "metric": "metric_name",
      "trend": "increasing/declining/stable",
      "change_pct": number,
      "anomalies_found": number,
      "severity": "healthy/warning/critical",
      "note": "brief interpretation"
    }
  ],
  "key_findings": ["finding 1", "finding 2", ...],
  "correlations_of_concern": ["correlation insight 1", ...],
  "data_quality_notes": ["any data caveats"],
  "vote": "Proceed / Pause / Roll Back",
  "confidence": number (0-100)
}

Be precise. Reference actual numbers. Do not sugarcoat — if metrics are bad, say so clearly."""),
        HumanMessage(content=f"""Analyze these product launch metrics (Round {round_num}):

TOOL RESULTS:
{tool_output_text}
{risk_feedback}

Provide your analysis as JSON."""),
    ]

    response = llm.invoke(messages)
    trace.append(f"[ROUND {round_num}] Data Analyst completed analysis")

    # Parse the LLM response as JSON
    try:
        report = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
    except json.JSONDecodeError:
        report = {"raw_response": response.content, "parse_error": True}

    # Store the raw tool outputs alongside the LLM interpretation
    report["tool_outputs"] = {
        "trends": trend_results,
        "anomalies": anomaly_results,
        "correlations": correlation_results,
    }

    vote = report.get("vote", "Pause")
    logger.info(f"Data Analyst report generated (Round {round_num}): vote = {vote}")

    return {
        "data_analyst_report": report,
        "agent_votes": {"data_analyst": report.get("vote", "Pause")},
        "trace_log": trace,
    }
