"""
utils/visualization.py
Reusable plotting helpers used throughout the notebook.
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import pandas as pd
import numpy as np
import os

# Resolve figures/ relative to the project root (parent of utils/)
_UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_UTILS_DIR)

# ─── Global Style ─────────────────────────────────────────────────────────────

PALETTE = {"Fear": "#EF4444", "Greed": "#22C55E"}
BG_COLOR = "#0F172A"
GRID_COLOR = "#1E293B"
TEXT_COLOR = "#F1F5F9"
ACCENT = "#6366F1"

def apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": GRID_COLOR,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": TEXT_COLOR,
        "axes.titlecolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "grid.color": "#1E293B",
        "grid.linestyle": "--",
        "grid.alpha": 0.5,
        "legend.facecolor": "#1E293B",
        "legend.edgecolor": "#334155",
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.dpi": 130,
    })

apply_dark_style()

FIGURES_DIR = os.path.join(_PROJECT_ROOT, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def save_fig(name: str):
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, name), bbox_inches="tight",
                facecolor=BG_COLOR)
    plt.show()


# ─── Individual Plot Functions ────────────────────────────────────────────────

def plot_sentiment_distribution(fg: pd.DataFrame):
    counts = fg["sentiment"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Sentiment Distribution (Fear & Greed Index)", fontweight="bold")

    # Bar chart
    bars = axes[0].bar(counts.index, counts.values,
                       color=[PALETTE.get(s, ACCENT) for s in counts.index],
                       edgecolor="none", width=0.5)
    for bar, v in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                     str(v), ha="center", va="bottom", fontsize=10)
    axes[0].set_title("Fear vs Greed Count")
    axes[0].set_xlabel("Sentiment")
    axes[0].set_ylabel("Days")
    axes[0].grid(axis="y")

    # Timeline
    fg_sorted = fg.sort_values("date")
    color_map = fg_sorted["sentiment"].map(PALETTE)
    axes[1].scatter(fg_sorted["date"], fg_sorted["value"],
                    c=color_map, s=8, alpha=0.7)
    axes[1].set_title("Fear & Greed Value Over Time")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Index Value")
    axes[1].grid(True)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=PALETTE["Fear"], label="Fear"),
                             Patch(color=PALETTE["Greed"], label="Greed")])
    save_fig("sentiment_distribution.png")


def plot_pnl_by_sentiment(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("PnL Distribution by Market Sentiment", fontweight="bold")

    groups = [g for _, g in df.groupby("sentiment")]
    labels = df["sentiment"].unique()

    # Box plot
    data = [df.loc[df["sentiment"] == s, "closed_pnl"].dropna() for s in ["Fear", "Greed"]]
    bp = axes[0].boxplot(data, tick_labels=["Fear", "Greed"], patch_artist=True,
                         showfliers=False, widths=0.4)
    for patch, s in zip(bp["boxes"], ["Fear", "Greed"]):
        patch.set_facecolor(PALETTE[s])
        patch.set_alpha(0.8)
    axes[0].set_title("PnL Boxplot (Fear vs Greed)")
    axes[0].set_ylabel("Closed PnL (USD)")
    axes[0].grid(axis="y")

    # KDE
    for s, color in PALETTE.items():
        sub = df.loc[df["sentiment"] == s, "closed_pnl"].dropna()
        # Clip for visibility
        sub_clipped = sub.clip(-500, 500)
        axes[1].hist(sub_clipped, bins=80, alpha=0.55, color=color, label=s, density=True)
    axes[1].set_title("PnL Distribution (clipped ±500)")
    axes[1].set_xlabel("Closed PnL (USD)")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].grid(True)
    save_fig("pnl_by_sentiment.png")


def plot_daily_metrics(daily: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Daily Trading Metrics by Sentiment", fontweight="bold")

    metrics = [
        ("trade_count", "Trade Count"),
        ("mean_pnl", "Mean PnL (USD)"),
        ("win_rate", "Win Rate"),
        ("total_volume", "Total Volume (USD)"),
    ]

    for ax, (col, label) in zip(axes.flatten(), metrics):
        if col not in daily.columns:
            continue
        for s, color in PALETTE.items():
            sub = daily[daily["sentiment"] == s].sort_values("date")
            ax.plot(sub["date"], sub[col], color=color, alpha=0.8,
                    linewidth=1.2, label=s)
        ax.set_title(label)
        ax.set_xlabel("Date")
        ax.legend()
        ax.grid(True)

    save_fig("daily_metrics.png")


def plot_leverage_distribution(df: pd.DataFrame):
    if "leverage" not in df.columns:
        print("No leverage column found — skipping.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Leverage Distribution by Market Sentiment", fontweight="bold")

    for s, color in PALETTE.items():
        sub = df.loc[df["sentiment"] == s, "leverage"].dropna()
        axes[0].hist(sub, bins=60, alpha=0.55, color=color, label=s, density=True)
    axes[0].set_title("Leverage Histogram")
    axes[0].set_xlabel("Leverage (x)")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].grid(True)

    data_lev = [df.loc[df["sentiment"] == s, "leverage"].dropna() for s in ["Fear", "Greed"]]
    bp = axes[1].boxplot(data_lev, tick_labels=["Fear", "Greed"], patch_artist=True,
                         showfliers=False, widths=0.4)
    for patch, s in zip(bp["boxes"], ["Fear", "Greed"]):
        patch.set_facecolor(PALETTE[s])
        patch.set_alpha(0.8)
    axes[1].set_title("Leverage Boxplot")
    axes[1].set_ylabel("Leverage (x)")
    axes[1].grid(axis="y")
    save_fig("leverage_by_sentiment.png")


def plot_top_symbols(df: pd.DataFrame, n: int = 15):
    top = df.groupby("coin")["closed_pnl"].sum().nlargest(n)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [ACCENT if v >= 0 else "#EF4444" for v in top.values]
    ax.barh(top.index[::-1], top.values[::-1], color=colors[::-1], edgecolor="none")
    ax.set_title(f"Top {n} Symbols by Total PnL", fontweight="bold")
    ax.set_xlabel("Total Closed PnL (USD)")
    ax.grid(axis="x")
    save_fig("top_symbols.png")


def plot_trader_segments(trader_metrics: pd.DataFrame, segment_col: str,
                         metric: str = "total_pnl", title: str = ""):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = sns.color_palette("husl", n_colors=trader_metrics[segment_col].nunique())
    for i, (seg, grp) in enumerate(trader_metrics.groupby(segment_col)):
        ax.hist(grp[metric].clip(-5000, 5000), bins=60, alpha=0.6,
                color=colors[i], label=seg, density=True)
    ax.set_title(title or f"{metric} by {segment_col}", fontweight="bold")
    ax.set_xlabel(metric)
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True)
    fname = f"segment_{segment_col.lower().replace(' ', '_')}.png"
    save_fig(fname)


def plot_correlation_heatmap(df: pd.DataFrame, cols: list):
    avail = [c for c in cols if c in df.columns]
    corr = df[avail].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, ax=ax, linewidths=0.5, square=True,
                annot_kws={"size": 9})
    ax.set_title("Correlation Heatmap — Trader Metrics", fontweight="bold")
    save_fig("correlation_heatmap.png")


def plot_segment_sentiment_comparison(df_merged: pd.DataFrame,
                                      trader_metrics: pd.DataFrame,
                                      segment_col: str):
    """Cross-tabulate segment × sentiment for average PnL and win rate."""
    merged = df_merged.merge(trader_metrics[["account", segment_col]], on="account", how="left")
    pivot_pnl = merged.groupby([segment_col, "sentiment"])["closed_pnl"].mean().unstack()
    pivot_wr = merged.groupby([segment_col, "sentiment"])["is_win"].mean().unstack()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Segment × Sentiment: {segment_col}", fontweight="bold")

    pivot_pnl.plot(kind="bar", color=[PALETTE.get(c, ACCENT) for c in pivot_pnl.columns],
                   ax=axes[0], edgecolor="none", width=0.6)
    axes[0].set_title("Average PnL")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Mean Closed PnL (USD)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(axis="y")
    axes[0].legend(title="Sentiment")

    pivot_wr.plot(kind="bar", color=[PALETTE.get(c, ACCENT) for c in pivot_wr.columns],
                  ax=axes[1], edgecolor="none", width=0.6)
    axes[1].set_title("Win Rate")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Win Rate")
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(axis="y")
    axes[1].legend(title="Sentiment")

    fname = f"segment_sentiment_{segment_col.lower().replace(' ', '_')}.png"
    save_fig(fname)
