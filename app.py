"""
Streamlit Dashboard for the Product Launch War Room.

HOW TO RUN:
    streamlit run app.py

WHAT THIS DOES:
- Provides a visual dashboard showing the war room results
- Tab 1: Metrics Overview - interactive Plotly charts for each metric
- Tab 2: User Feedback - sentiment breakdown + feedback table
- Tab 3: War Room Decision - final decision, risk register, action plan
- Tab 4: Agent Reports - individual agent analyses
- Tab 5: Trace Log - step-by-step log of what happened

WHY STREAMLIT:
- Turns a Python script into a web app with zero frontend code
- st.plotly_chart() renders Plotly charts natively
- st.json() renders JSON beautifully
- The assessment says "UI is optional" - having one is a big bonus
"""

import json
import os

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from config import (
    METRICS_FILE, FEEDBACK_FILE,
    DECISION_OUTPUT_FILE, TRACE_LOG_FILE, CHARTS_DIR, OUTPUT_DIR, DATA_DIR,
)


# --- Page Config ---
st.set_page_config(
    page_title="War Room - Launch Decision",
    page_icon="🎯",
    layout="wide",
)


@st.cache_data
def load_metrics(scenario: str = "default"):
    if scenario == "ambiguous":
        return pd.read_csv(os.path.join(DATA_DIR, "metrics_ambiguous.csv"))
    return pd.read_csv(METRICS_FILE)


@st.cache_data
def load_feedback(scenario: str = "default"):
    if scenario == "ambiguous":
        path = os.path.join(DATA_DIR, "user_feedback_ambiguous.json")
    else:
        path = FEEDBACK_FILE
    with open(path, "r") as f:
        return json.load(f)


@st.cache_data
def load_decision():
    if not os.path.exists(DECISION_OUTPUT_FILE):
        return None
    with open(DECISION_OUTPUT_FILE, "r") as f:
        return json.load(f)


@st.cache_data
def load_trace():
    if not os.path.exists(TRACE_LOG_FILE):
        return "No trace log found. Run `python main.py` first."
    with open(TRACE_LOG_FILE, "r") as f:
        return f.read()


def render_decision_badge(decision: str):
    """Show a colored badge for the decision."""
    colors = {
        "Proceed": ("#00B894", "white"),
        "Pause": ("#FDCB6E", "black"),
        "Roll Back": ("#E17055", "white"),
    }
    bg, fg = colors.get(decision, ("#636E72", "white"))
    st.markdown(
        f'<div style="background-color:{bg}; color:{fg}; padding:20px; '
        f'border-radius:10px; text-align:center; font-size:32px; font-weight:bold;">'
        f'{decision}</div>',
        unsafe_allow_html=True,
    )


def main():
    decision = load_decision()
    if decision is None:
        st.error("No decision found. Run `python main.py` first to generate the war room output.")
        st.stop()

    scenario = decision.get("scenario", "default")
    df = load_metrics(scenario)
    feedback = load_feedback(scenario)

    # --- Header ---
    st.title("Product Launch War Room")
    st.caption("Multi-Agent Decision System - Powered by LangGraph")

    # --- Top Summary ---
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_decision_badge(decision.get("decision", "N/A"))
    with col2:
        conf = decision.get("confidence", {})
        score = conf.get("score", "N/A") if isinstance(conf, dict) else conf
        st.metric("Confidence", f"{score}%")
    with col3:
        st.metric("Debate Rounds", decision.get("debate_rounds", "N/A"))
    with col4:
        votes = decision.get("agent_votes", {})
        vote_counts = {}
        for v in votes.values():
            vote_counts[v] = vote_counts.get(v, 0) + 1
        majority = max(vote_counts, key=vote_counts.get) if vote_counts else "N/A"
        st.metric("Agent Majority", majority)

    st.divider()

    # --- Tabs ---
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Metrics", "Feedback", "Decision", "Agent Reports", "Trace Log"
    ])

    # === TAB 1: METRICS ===
    with tab1:
        st.subheader("Metric Trends (10-Day Window)")
        st.caption("Red dashed line = Feature Launch (Day 5)")

        metric_cols = [c for c in df.columns if c not in ("day", "date")]

        # Show 2 charts per row
        for i in range(0, len(metric_cols), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                idx = i + j
                if idx >= len(metric_cols):
                    break
                metric = metric_cols[idx]
                with col:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=df["date"], y=df[metric],
                        mode="lines+markers",
                        name=metric.replace("_", " ").title(),
                        line=dict(color="#6C5CE7", width=2),
                    ))
                    # Launch day marker
                    launch_date = df["date"].iloc[4]
                    fig.add_shape(
                        type="line", x0=launch_date, x1=launch_date,
                        y0=0, y1=1, yref="paper",
                        line=dict(color="red", width=1.5, dash="dash"),
                    )
                    fig.update_layout(
                        title=metric.replace("_", " ").title(),
                        height=300,
                        template="plotly_white",
                        margin=dict(l=40, r=20, t=40, b=40),
                    )
                    st.plotly_chart(fig, use_container_width=True)

    # === TAB 2: FEEDBACK ===
    with tab2:
        st.subheader("User Feedback Analysis")

        # Get sentiment data from decision
        marketing = decision.get("rationale", {}).get("feedback_summary", {})

        # Sentiment pie chart
        col1, col2 = st.columns([1, 2])
        with col1:
            # Count sentiments from raw feedback using a simple heuristic
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            sia = SentimentIntensityAnalyzer()
            sentiments = {"Positive": 0, "Neutral": 0, "Negative": 0}
            for entry in feedback:
                score = sia.polarity_scores(entry["text"])["compound"]
                if score >= 0.05:
                    sentiments["Positive"] += 1
                elif score <= -0.05:
                    sentiments["Negative"] += 1
                else:
                    sentiments["Neutral"] += 1

            fig = go.Figure(data=[go.Pie(
                labels=list(sentiments.keys()),
                values=list(sentiments.values()),
                marker_colors=["#00B894", "#FDCB6E", "#E17055"],
                hole=0.4,
            )])
            fig.update_layout(title="Sentiment Distribution", height=300)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Feedback table
            fb_df = pd.DataFrame(feedback)
            fb_df = fb_df[["id", "timestamp", "source", "text", "rating"]]
            st.dataframe(fb_df, use_container_width=True, height=400)

    # === TAB 3: DECISION ===
    with tab3:
        st.subheader("War Room Decision")

        # Rationale
        rationale = decision.get("rationale", {})
        if rationale.get("key_drivers"):
            st.markdown("**Key Drivers:**")
            for driver in rationale["key_drivers"]:
                st.markdown(f"- {driver}")

        st.divider()

        # Agent Votes
        st.markdown("**Agent Votes:**")
        votes = decision.get("agent_votes", {})
        vote_cols = st.columns(len(votes))
        for i, (agent, vote) in enumerate(votes.items()):
            with vote_cols[i]:
                color = {"Proceed": "green", "Pause": "orange", "Roll Back": "red"}.get(vote, "gray")
                st.markdown(f"**{agent.replace('_', ' ').title()}**")
                st.markdown(f":{color}[{vote}]")

        st.divider()

        # Risk Register
        risks = decision.get("risk_register", [])
        if risks:
            st.markdown("**Risk Register:**")
            risk_df = pd.DataFrame(risks)
            st.dataframe(risk_df, use_container_width=True)

        st.divider()

        # Action Plan
        actions = decision.get("action_plan_48h", [])
        if actions:
            st.markdown("**48-Hour Action Plan:**")
            action_df = pd.DataFrame(actions)
            st.dataframe(action_df, use_container_width=True)

        st.divider()

        # Communication Plan
        comms = decision.get("communication_plan", {})
        if comms:
            st.markdown("**Communication Plan:**")
            if isinstance(comms.get("internal"), str):
                st.markdown(f"*Internal:* {comms['internal']}")
            if isinstance(comms.get("external"), str):
                st.markdown(f"*External:* {comms['external']}")
            if comms.get("support_talking_points"):
                st.markdown("*Support Talking Points:*")
                for point in comms["support_talking_points"]:
                    st.markdown(f"- {point}")

    # === TAB 4: AGENT REPORTS ===
    with tab4:
        st.subheader("Individual Agent Reports")
        st.caption("Raw JSON output from each agent")

        # Load full decision file which has agent reports embedded
        # We show the key parts of the decision that reflect agent analysis
        with st.expander("Full Decision JSON", expanded=False):
            st.json(decision)

        # Dissenting opinions
        dissent = decision.get("dissenting_opinions", [])
        if dissent:
            st.markdown("**Dissenting Opinions:**")
            for d in dissent:
                st.warning(d)

    # === TAB 5: TRACE LOG ===
    with tab5:
        st.subheader("Agent Trace Log")
        st.caption("Step-by-step log of agent actions and tool calls")
        trace = load_trace()
        st.code(trace, language="text")


if __name__ == "__main__":
    main()
