"""
Correlation analysis tool — finds relationships between metrics.

WHY THIS IS USEFUL:
If crash_rate goes UP and support_tickets also go UP at the same time,
they're "correlated" — meaning one might be causing the other.
This helps the agents understand cause-and-effect, not just individual metrics.

WHAT'S CORRELATION?
- Correlation ranges from -1 to +1
- +1 = perfect positive correlation (when A goes up, B goes up)
- -1 = perfect negative correlation (when A goes up, B goes down)
- 0 = no relationship
- |correlation| > 0.7 = strong relationship (we flag these)

EXAMPLE:
- crash_rate vs support_tickets = 0.95 → "when crashes increase, support tickets increase"
- This is valuable because it confirms the crashes are causing user complaints
"""

import pandas as pd
import numpy as np
from langchain_core.tools import tool


@tool
def find_correlations(metrics_dict: dict[str, list[float]], threshold: float = 0.7) -> dict:
    """
    Find strongly correlated metric pairs in the dataset.

    Uses Pearson correlation to identify which metrics move together.
    Only returns pairs where |correlation| > threshold.

    Args:
        metrics_dict: Dictionary of metric_name -> list of values
        threshold: Minimum absolute correlation to report (default 0.7)

    Returns:
        Dictionary with correlated pairs and their interpretation
    """
    df = pd.DataFrame(metrics_dict)

    # Calculate the full correlation matrix
    # This computes correlation between every pair of metrics
    corr_matrix = df.corr()

    strong_correlations = []
    seen_pairs = set()

    for col1 in corr_matrix.columns:
        for col2 in corr_matrix.columns:
            if col1 == col2:
                continue

            # Avoid duplicates (A-B is the same as B-A)
            pair_key = tuple(sorted([col1, col2]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            corr_value = corr_matrix.loc[col1, col2]

            if abs(corr_value) >= threshold:
                # Determine the relationship type
                if corr_value > 0:
                    relationship = f"When {col1} increases, {col2} also increases"
                else:
                    relationship = f"When {col1} increases, {col2} decreases"

                strong_correlations.append({
                    "metric_1": col1,
                    "metric_2": col2,
                    "correlation": round(corr_value, 3),
                    "strength": "very strong" if abs(corr_value) > 0.9 else "strong",
                    "direction": "positive" if corr_value > 0 else "negative",
                    "interpretation": relationship,
                })

    # Sort by absolute correlation strength (strongest first)
    strong_correlations.sort(key=lambda x: abs(x["correlation"]), reverse=True)

    return {
        "total_pairs_analyzed": len(seen_pairs),
        "strong_correlations_found": len(strong_correlations),
        "threshold_used": threshold,
        "correlations": strong_correlations,
    }
