"""
utils/feature_engineering.py
Derive trader-level and daily-level features from the merged dataset.
"""

import pandas as pd
import numpy as np


def engineer_trade_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add trade-level derived columns."""
    df = df.copy()

    # Trade value (USD)
    if "size_usd" in df.columns:
        df["trade_value_usd"] = pd.to_numeric(df["size_usd"], errors="coerce").abs()
    elif "execution_price" in df.columns and "size_tokens" in df.columns:
        df["trade_value_usd"] = (
            pd.to_numeric(df["execution_price"], errors="coerce")
            * pd.to_numeric(df["size_tokens"], errors="coerce").abs()
        )

    # Win / Loss flag
    df["closed_pnl"] = pd.to_numeric(df.get("closed_pnl", 0), errors="coerce").fillna(0)
    df["is_win"] = df["closed_pnl"] > 0

    # Long / Short derived from side or direction
    if "direction" in df.columns:
        df["is_long"] = df["direction"].str.upper().str.contains("LONG|BUY", na=False)
    elif "side" in df.columns:
        df["is_long"] = df["side"].str.upper().str.contains("BUY|LONG", na=False)

    return df


def compute_daily_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute aggregate metrics per (date, sentiment) pair.
    Returns a daily-level summary DataFrame.
    """
    agg = (
        df.groupby(["date", "sentiment"])
        .agg(
            trade_count=("closed_pnl", "count"),
            total_pnl=("closed_pnl", "sum"),
            mean_pnl=("closed_pnl", "mean"),
            median_pnl=("closed_pnl", "median"),
            win_count=("is_win", "sum"),
            unique_traders=("account", "nunique"),
            total_volume=("trade_value_usd", "sum"),
            mean_trade_size=("trade_value_usd", "mean"),
        )
        .reset_index()
    )

    agg["win_rate"] = agg["win_count"] / agg["trade_count"]

    if "leverage" in df.columns:
        lev = (
            df.groupby(["date", "sentiment"])["leverage"]
            .mean()
            .reset_index()
            .rename(columns={"leverage": "mean_leverage"})
        )
        agg = agg.merge(lev, on=["date", "sentiment"], how="left")

    if "is_long" in df.columns:
        ls = (
            df.groupby(["date", "sentiment"])["is_long"]
            .mean()
            .reset_index()
            .rename(columns={"is_long": "long_ratio"})
        )
        agg = agg.merge(ls, on=["date", "sentiment"], how="left")

    return agg.sort_values("date").reset_index(drop=True)


def compute_trader_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-trader lifetime metrics.
    Returns one row per unique account.
    """
    base = (
        df.groupby("account")
        .agg(
            total_trades=("closed_pnl", "count"),
            total_pnl=("closed_pnl", "sum"),
            mean_pnl=("closed_pnl", "mean"),
            median_pnl=("closed_pnl", "median"),
            std_pnl=("closed_pnl", "std"),
            win_count=("is_win", "sum"),
            total_volume=("trade_value_usd", "sum"),
            mean_trade_size=("trade_value_usd", "mean"),
            active_days=("date", "nunique"),
        )
        .reset_index()
    )
    base["win_rate"] = base["win_count"] / base["total_trades"]
    base["trades_per_day"] = base["total_trades"] / base["active_days"].clip(lower=1)

    if "leverage" in df.columns:
        lev = (
            df.groupby("account")["leverage"]
            .mean()
            .reset_index()
            .rename(columns={"leverage": "mean_leverage"})
        )
        base = base.merge(lev, on="account", how="left")

    return base.reset_index(drop=True)


def segment_traders(trader_metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Assign each trader to segments on 3 dimensions:
      1. leverage_segment : High / Low
      2. frequency_segment: Frequent / Occasional
      3. performance_segment: Consistent Winner / Inconsistent
    """
    df = trader_metrics.copy()

    # Segment 1 — Leverage
    if "mean_leverage" in df.columns:
        lev_median = df["mean_leverage"].median()
        df["leverage_segment"] = np.where(
            df["mean_leverage"] >= lev_median, "High Leverage", "Low Leverage"
        )
    else:
        df["leverage_segment"] = "Unknown"

    # Segment 2 — Frequency (trades per day)
    freq_median = df["trades_per_day"].median()
    df["frequency_segment"] = np.where(
        df["trades_per_day"] >= freq_median, "Frequent", "Occasional"
    )

    # Segment 3 — Performance consistency
    # Consistent Winner: win_rate >= 0.55 AND total_pnl > 0
    df["performance_segment"] = "Inconsistent"
    df.loc[
        (df["win_rate"] >= 0.55) & (df["total_pnl"] > 0),
        "performance_segment"
    ] = "Consistent Winner"

    return df
