"""
utils/statistics.py
Statistical hypothesis tests and effect-size helpers.
"""

import pandas as pd
import numpy as np
from scipy import stats


def mannwhitney_test(group_a: pd.Series, group_b: pd.Series,
                     label_a: str = "Fear", label_b: str = "Greed",
                     metric: str = "metric") -> dict:
    """
    Two-sided Mann-Whitney U test between two groups.
    Returns a results dict with statistic, p-value, and effect size (rank-biserial r).
    """
    a = group_a.dropna()
    b = group_b.dropna()
    stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    n1, n2 = len(a), len(b)
    # Rank-biserial correlation as effect size
    r = 1 - (2 * stat) / (n1 * n2)

    return {
        "metric": metric,
        f"{label_a}_mean": a.mean(),
        f"{label_a}_median": a.median(),
        f"{label_a}_n": n1,
        f"{label_b}_mean": b.mean(),
        f"{label_b}_median": b.median(),
        f"{label_b}_n": n2,
        "mw_statistic": stat,
        "p_value": p,
        "effect_size_r": r,
        "significant": p < 0.05,
    }


def run_sentiment_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run Mann-Whitney U tests for key metrics between Fear and Greed days.
    Returns a formatted summary DataFrame.
    """
    fear = df[df["sentiment"] == "Fear"]
    greed = df[df["sentiment"] == "Greed"]

    metrics = {
        "Closed PnL": ("closed_pnl", fear, greed),
        "Trade Value (USD)": ("trade_value_usd", fear, greed),
    }
    if "leverage" in df.columns:
        metrics["Leverage"] = ("leverage", fear, greed)
    if "is_long" in df.columns:
        metrics["Long Ratio"] = ("is_long", fear.assign(is_long=fear["is_long"].astype(float)),
                                  greed.assign(is_long=greed["is_long"].astype(float)))

    results = []
    for label, (col, f_df, g_df) in metrics.items():
        try:
            res = mannwhitney_test(f_df[col], g_df[col],
                                   label_a="Fear", label_b="Greed", metric=label)
            results.append(res)
        except Exception as e:
            print(f"[WARN] Skipping {label}: {e}")

    return pd.DataFrame(results)


def cohens_d(a: pd.Series, b: pd.Series) -> float:
    """Cohen's d effect size between two groups."""
    a, b = a.dropna(), b.dropna()
    pooled_std = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
    return (a.mean() - b.mean()) / pooled_std if pooled_std != 0 else 0.0


def summary_by_sentiment(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Quick descriptive summary of a column grouped by sentiment."""
    return (
        df.groupby("sentiment")[col]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .rename(columns={"count": "n"})
        .round(4)
    )
