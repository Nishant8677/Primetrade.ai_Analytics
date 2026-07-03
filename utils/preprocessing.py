"""
utils/preprocessing.py
Data loading, cleaning, and merging utilities.
"""

import pandas as pd
import numpy as np


# ─── Fear & Greed ────────────────────────────────────────────────────────────

def load_fear_greed(path: str) -> pd.DataFrame:
    """Load and clean the Fear & Greed Index dataset."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Prefer 'date' column if present, else parse from 'timestamp'
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    elif "timestamp" in df.columns:
        df["date"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")

    df = df.dropna(subset=["date"])
    df = df.drop_duplicates(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Normalise classification to binary Fear / Greed
    df["classification"] = df["classification"].str.strip().str.title()
    df["sentiment"] = df["classification"].apply(
        lambda x: "Fear" if "Fear" in str(x) else "Greed"
    )

    # Keep numeric value if present
    if "value" in df.columns:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

    return df[["date", "classification", "sentiment", "value"]].copy()


# ─── Trader / Hyperliquid ─────────────────────────────────────────────────────

def load_trader_data(path: str) -> pd.DataFrame:
    """Load and clean the Hyperliquid historical trader dataset."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Rename common column variants
    rename_map = {
        "execution_price": "execution_price",
        "size_tokens": "size_tokens",
        "size_usd": "size_usd",
        "closed_pnl": "closed_pnl",
        "start_position": "start_position",
        "timestamp_ist": "timestamp_ist",
        "account": "account",
        "coin": "coin",
        "side": "side",
        "direction": "direction",
        "fee": "fee",
        "crossed": "crossed",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Parse timestamp
    if "timestamp_ist" in df.columns:
        df["datetime"] = pd.to_datetime(df["timestamp_ist"], dayfirst=True, errors="coerce")
    elif "timestamp" in df.columns:
        # Numeric UNIX milliseconds or seconds
        ts = pd.to_numeric(df["timestamp"], errors="coerce")
        df["datetime"] = pd.to_datetime(ts, unit="ms", errors="coerce")

    df = df.dropna(subset=["datetime"])

    # Numeric coercions
    numeric_cols = ["execution_price", "size_tokens", "size_usd", "closed_pnl", "fee"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with completely missing PnL and price
    df = df.dropna(subset=["execution_price"], how="any")

    # Remove duplicates
    df = df.drop_duplicates()

    # Derive date column for merging
    df["date"] = df["datetime"].dt.normalize()

    # Standardise side column
    if "side" in df.columns:
        df["side"] = df["side"].str.strip().str.upper()

    # Cap extreme leverage if column exists
    if "leverage" in df.columns:
        df["leverage"] = pd.to_numeric(df["leverage"], errors="coerce").clip(upper=100)

    df = df.sort_values("datetime").reset_index(drop=True)
    return df


# ─── Merge ────────────────────────────────────────────────────────────────────

def merge_datasets(trades: pd.DataFrame, fg: pd.DataFrame) -> pd.DataFrame:
    """
    Merge trades with Fear & Greed data on calendar date.
    Returns merged DataFrame and prints alignment statistics.
    """
    trades["date"] = pd.to_datetime(trades["date"]).dt.normalize()
    fg["date"] = pd.to_datetime(fg["date"]).dt.normalize()

    merged = trades.merge(fg[["date", "classification", "sentiment", "value"]],
                          on="date", how="left")

    total = len(merged)
    matched = merged["sentiment"].notna().sum()
    print(f"Total trades     : {total:,}")
    print(f"Matched w/ FG    : {matched:,}  ({matched/total*100:.1f}%)")
    print(f"Unmatched trades : {total - matched:,}")

    return merged
