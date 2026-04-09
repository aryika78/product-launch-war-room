"""
Tools module - real Python functions that agents call programmatically.

Agents are the "thinkers" (they reason using LLMs).
Tools are the "doers" (they crunch numbers, analyze data using actual code).
This separation means our analysis is real math, not the LLM guessing numbers.
"""

from tools.metric_tools import analyze_trends, detect_anomalies
from tools.sentiment_tools import analyze_sentiment
from tools.correlation_tools import find_correlations
from tools.chart_tools import generate_metric_chart, generate_sentiment_chart
