"""
Main entry point for the Product Launch War Room system.

HOW TO RUN:
    python main.py                    # Uses default dataset (clear Pause scenario)
    python main.py --scenario ambiguous   # Uses ambiguous dataset (triggers debate loop)

WHAT HAPPENS:
1. Loads mock data (metrics, feedback, release notes)
2. Builds the LangGraph workflow
3. Runs the multi-agent war room (Data Analyst → PM/Marketing/SRE → Risk → maybe loop → Synthesizer)
4. Saves the final decision to output/decision.json
5. Saves the trace log to output/trace.log
6. Generates charts in output/charts/
"""

import argparse
import json
import logging
import sys
import os

import pandas as pd

from config import (
    validate_config, DATA_DIR, RELEASE_NOTES_FILE,
    DECISION_OUTPUT_FILE, TRACE_LOG_FILE, OUTPUT_DIR, CHARTS_DIR,
)
from orchestrator.graph import build_war_room_graph
from tools.chart_tools import generate_metric_chart, generate_sentiment_chart


def setup_logging():
    """
    Set up logging so we can see what each agent is doing.

    WHY: The assessment requires "traceability - logs/traces showing agent steps."
    We log to both the console (so you can see it live) and a file (for the submission).
    """
    logger = logging.getLogger("war_room")
    logger.setLevel(logging.INFO)

    # Console handler - you see this while running
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter("[%(asctime)s] %(name)s | %(message)s", datefmt="%H:%M:%S")
    console_handler.setFormatter(console_fmt)

    # File handler - saved for the submission
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_handler = logging.FileHandler(TRACE_LOG_FILE, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter("[%(asctime)s] %(name)s | %(levelname)s | %(message)s")
    file_handler.setFormatter(file_fmt)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def load_data(scenario: str = "default"):
    """
    Load all input data: metrics CSV, user feedback JSON, release notes markdown.

    Args:
        scenario: "default" for clear Pause scenario, "ambiguous" for debate-triggering data

    Returns a dictionary ready to be used as the initial state for the LangGraph workflow.
    """
    # Pick the right data files based on scenario
    if scenario == "ambiguous":
        metrics_file = os.path.join(DATA_DIR, "metrics_ambiguous.csv")
        feedback_file = os.path.join(DATA_DIR, "user_feedback_ambiguous.json")
    else:
        metrics_file = os.path.join(DATA_DIR, "metrics.csv")
        feedback_file = os.path.join(DATA_DIR, "user_feedback.json")

    # Load metrics CSV into a dictionary of metric_name -> list of values
    df = pd.read_csv(metrics_file)

    # Separate dates from metric columns
    dates = df["date"].tolist()
    metric_columns = [col for col in df.columns if col not in ("day", "date")]

    metrics_data = {}
    for col in metric_columns:
        metrics_data[col] = df[col].tolist()

    # Load user feedback
    with open(feedback_file, "r", encoding="utf-8") as f:
        feedback_data = json.load(f)

    # Load release notes (same for both scenarios)
    with open(RELEASE_NOTES_FILE, "r", encoding="utf-8") as f:
        release_notes = f.read()

    return {
        "metrics_data": metrics_data,
        "dates": dates,
        "feedback_data": feedback_data,
        "release_notes": release_notes,
    }


def generate_charts(state: dict):
    """Generate Plotly charts for the metrics and sentiment."""
    logger = logging.getLogger("war_room")
    logger.info("Generating charts...")

    metrics_data = state["metrics_data"]
    dates = state["dates"]

    for metric_name, values in metrics_data.items():
        generate_metric_chart.invoke({
            "metric_name": metric_name,
            "values": values,
            "dates": dates,
            "launch_day": 5,
        })
        logger.info(f"Chart generated: {metric_name}")

    # Generate sentiment chart from the marketing report
    marketing_report = state.get("marketing_report", {})
    sentiment_data = marketing_report.get("sentiment_tool_output", {})
    if sentiment_data:
        generate_sentiment_chart.invoke({
            "positive_pct": sentiment_data.get("positive_pct", 33),
            "neutral_pct": sentiment_data.get("neutral_pct", 33),
            "negative_pct": sentiment_data.get("negative_pct", 33),
        })
        logger.info("Sentiment chart generated")


def save_trace_log(trace_log: list[str]):
    """Save the agent trace log to file."""
    with open(TRACE_LOG_FILE, "a", encoding="utf-8") as f:
        f.write("\n\n=== AGENT TRACE LOG ===\n")
        for entry in trace_log:
            f.write(f"{entry}\n")


def main():
    """Run the complete war room workflow."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Product Launch War Room")
    parser.add_argument(
        "--scenario", choices=["default", "ambiguous"], default="default",
        help="Which dataset to use: 'default' (clear Pause) or 'ambiguous' (triggers debate loop)"
    )
    args = parser.parse_args()

    logger = setup_logging()

    print("\n" + "=" * 70)
    print("   PRODUCT LAUNCH WAR ROOM - Multi-Agent Decision System")
    print(f"   Scenario: {args.scenario}")
    print("=" * 70 + "\n")

    # Step 1: Validate configuration
    try:
        validate_config()
        logger.info("Configuration validated. API key loaded.")
    except ValueError as e:
        print(f"Configuration Error: {e}")
        sys.exit(1)

    # Step 2: Load data
    logger.info(f"Loading input data (scenario: {args.scenario})...")
    data = load_data(scenario=args.scenario)
    logger.info(
        f"Loaded: {len(data['metrics_data'])} metrics, "
        f"{len(data['feedback_data'])} feedback entries, "
        f"release notes ({len(data['release_notes'])} chars)"
    )

    # Step 3: Build the LangGraph workflow
    logger.info("Building LangGraph workflow...")
    app = build_war_room_graph()
    logger.info("Workflow graph compiled successfully.")

    # Step 4: Create initial state
    initial_state = {
        **data,
        "data_analyst_report": None,
        "pm_report": None,
        "marketing_report": None,
        "sre_report": None,
        "risk_report": None,
        "synthesizer_report": None,
        "round_number": 1,
        "confidence_score": 0.0,
        "agent_votes": {},
        "trace_log": ["[START] War Room session initiated"],
        "final_decision": None,
    }

    # Step 5: Run the workflow
    print("\nStarting war room session...\n")
    logger.info("Invoking LangGraph workflow...")

    final_state = app.invoke(initial_state)

    # Step 6: Save outputs
    final_decision = final_state.get("final_decision", {})
    final_decision["scenario"] = args.scenario

    # Save decision JSON
    with open(DECISION_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(final_decision, f, indent=2, ensure_ascii=False)
    logger.info(f"Final decision saved to: {DECISION_OUTPUT_FILE}")

    # Save trace log
    save_trace_log(final_state.get("trace_log", []))
    logger.info(f"Trace log saved to: {TRACE_LOG_FILE}")

    # Step 7: Generate charts
    generate_charts(final_state)

    # Step 8: Print summary
    print("\n" + "=" * 70)
    print("   WAR ROOM DECISION")
    print("=" * 70)
    print(f"\n   Decision:    {final_decision.get('decision', 'N/A')}")
    print(f"   Confidence:  {final_decision.get('confidence', {}).get('score', 'N/A')}%")
    print(f"   Rounds:      {final_decision.get('debate_rounds', 'N/A')}")
    print(f"\n   Agent Votes: {json.dumps(final_decision.get('agent_votes', {}), indent=2)}")
    print(f"\n   Output:      {DECISION_OUTPUT_FILE}")
    print(f"   Trace:       {TRACE_LOG_FILE}")
    print(f"   Charts:      {CHARTS_DIR}/")
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
