"""
Chart generation tools using Plotly.

WHY PLOTLY instead of matplotlib?
- Plotly creates INTERACTIVE charts (hover to see values, zoom, pan)
- Works perfectly with Streamlit (st.plotly_chart)
- Looks more professional than static matplotlib images
- Can export to HTML (shareable without Python)

These charts are used in two places:
1. Saved as HTML files in output/charts/ (for the JSON report)
2. Displayed live in the Streamlit dashboard
"""

import os
import plotly.graph_objects as go

from langchain_core.tools import tool

from config import CHARTS_DIR


@tool
def generate_metric_chart(metric_name: str, values: list[float], dates: list[str],
                          launch_day: int = 5) -> str:
    """
    Generate an interactive line chart for a metric with a launch day marker.

    Args:
        metric_name: Name of the metric for the chart title
        values: List of metric values
        dates: List of date strings corresponding to values
        launch_day: Which day index the feature launched (for vertical line marker)

    Returns:
        File path of the saved chart HTML
    """
    fig = go.Figure()

    # Main metric line
    fig.add_trace(go.Scatter(
        x=dates, y=values,
        mode="lines+markers",
        name=metric_name,
        line=dict(color="#6C5CE7", width=2),
        marker=dict(size=6),
    ))

    # Add vertical line at launch day
    if launch_day < len(dates):
        launch_date = dates[launch_day - 1]
        fig.add_shape(
            type="line",
            x0=launch_date, x1=launch_date,
            y0=0, y1=1,
            yref="paper",
            line=dict(color="red", width=2, dash="dash"),
        )
        fig.add_annotation(
            x=launch_date, y=1, yref="paper",
            text="Feature Launch",
            showarrow=False,
            font=dict(color="red"),
            yshift=10,
        )

    # Styling
    display_name = metric_name.replace("_", " ").title()
    fig.update_layout(
        title=f"{display_name} - 10 Day Trend",
        xaxis_title="Date",
        yaxis_title=display_name,
        template="plotly_white",
        hovermode="x unified",
    )

    # Save to file
    filename = f"{metric_name}_trend.html"
    filepath = os.path.join(CHARTS_DIR, filename)
    fig.write_html(filepath)

    return filepath


@tool
def generate_sentiment_chart(positive_pct: float, neutral_pct: float,
                             negative_pct: float) -> str:
    """
    Generate a pie chart showing sentiment distribution.

    Args:
        positive_pct: Percentage of positive feedback
        neutral_pct: Percentage of neutral feedback
        negative_pct: Percentage of negative feedback

    Returns:
        File path of the saved chart HTML
    """
    fig = go.Figure(data=[go.Pie(
        labels=["Positive", "Neutral", "Negative"],
        values=[positive_pct, neutral_pct, negative_pct],
        marker_colors=["#00B894", "#FDCB6E", "#E17055"],
        hole=0.3,  # Makes it a donut chart (looks cleaner)
    )])

    fig.update_layout(
        title="User Feedback Sentiment Distribution",
        template="plotly_white",
    )

    filepath = os.path.join(CHARTS_DIR, "sentiment_distribution.html")
    fig.write_html(filepath)

    return filepath
