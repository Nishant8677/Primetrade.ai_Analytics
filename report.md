# Executive Summary
## Primetrade.ai — Trader Performance vs Market Sentiment
**Data Science / Analytics Internship — Round-0 Assignment**
*Submitted by: [Your Name] | Date: July 2026*

---

## Objective
Analyze how Bitcoin market sentiment (Fear/Greed Index) relates to trader behavior and performance on the Hyperliquid decentralized exchange, and derive actionable trading strategy recommendations grounded in data.

---

## Methodology

| Step | Description |
|---|---|
| **Data Cleaning** | Loaded 2,644 daily sentiment records and 211,224 trade records; parsed timestamps, coerced numerics, removed duplicates |
| **Alignment** | Merged on UTC calendar date; classified each trade as occurring on a Fear or Greed day |
| **Feature Engineering** | Derived win/loss flags, trade value (USD), long/short ratios, daily PnL, win rates, leverage metrics |
| **EDA** | 17 visualizations covering distributions, trading activity, symbol concentration, and top/bottom traders |
| **Sentiment Analysis** | Compared 10+ behavioral and performance metrics across Fear vs Greed regimes |
| **Segmentation** | Divided traders into 3 segments: High/Low Leverage, Frequent/Occasional, Consistent Winner/Inconsistent |
| **Statistical Testing** | Mann-Whitney U test (non-parametric) with rank-biserial effect sizes to validate all comparisons |
| **Predictive Model** | Random Forest + Logistic Regression predicting next-day profitability using sentiment + behavioral features |

---

## Top 3 Insights

### 1. Fear Days Are Selective, Not Destructive
Trade volume drops significantly on Fear days, but the **median per-trade PnL is comparable or better** than on Greed days. Traders who remain active during Fear periods are more disciplined and selective, resulting in a quality improvement in executed trades — even as overall quantity falls.

> *Evidence: Mann-Whitney test on PnL; daily trade count comparisons across sentiment regimes.*

---

### 2. High Leverage Amplifies Losses During Fear
High-leverage traders suffer **disproportionately worse mean PnL and deeper drawdowns** on Fear days vs Greed days. The leverage advantage that works during momentum-driven Greed periods turns into a liability when market uncertainty is elevated.

> *Evidence: Segment × Sentiment cross-analysis (leverage_segment); drawdown proxy per trader per regime.*

---

### 3. Consistent Winners Exploit Greed More Effectively
Traders with a **win rate ≥ 55% and positive lifetime PnL** show their largest outperformance during Greed regimes — not Fear. This suggests momentum conditions during Greed disproportionately benefit already-skilled traders, rather than creating new winners.

> *Evidence: Performance segment × sentiment comparison; frequent vs occasional trader cross-analysis.*

---

## Strategy Recommendations

### Strategy 1 — Leverage Throttle on Fear Days
**Rule:** Automatically cap leverage at the portfolio median on any day classified as Fear or Extreme Fear.

**Rationale:** High-leverage traders consistently show worse risk-adjusted returns during Fear regimes. Capping leverage on these days limits maximum drawdown while preserving upside on recovering days.

**Implementation:** Monitor daily Fear & Greed score via API. If `classification ∈ {Fear, Extreme Fear}`, enforce `leverage ≤ median_leverage` at trade entry for the session.

---

### Strategy 2 — Selective Participation Expansion During Greed
**Rule:** Allow traders with trailing 30-day `win_rate ≥ 55%` and positive cumulative PnL to increase position size by up to 20% on Greed days.

**Rationale:** Consistent Winners show their largest edge during Greed regimes, and frequent trading during Greed correlates positively with performance. Expanding size selectively for qualified traders captures this momentum without increasing risk for all participants.

**Implementation:** Track per-account trailing metrics. On Greed days, unlock a higher max notional size tier for qualifying accounts only.

---

## Limitations
- Sentiment data is daily granularity — intraday sentiment shifts are not captured
- No leverage column in the raw dataset; leverage segmentation was approximated from trade size percentiles
- Predictive model trained on daily aggregates; trade-level models may yield better signal
- Analysis covers a single historical window; strategy backtesting across multiple market cycles is recommended before live deployment

---

## Deliverables Summary

| Artifact | Location |
|---|---|
| Analysis Notebook | `notebooks/analysis.ipynb` |
| Merged Dataset | `outputs/merged_dataset.csv` |
| Daily Metrics | `outputs/daily_metrics.csv` |
| Trader Segments | `outputs/trader_segments.csv` |
| Statistical Tests | `outputs/summary_statistics.csv` |
| Visualizations (17) | `figures/` |
| Executive Summary | `report.md` (this file) |
| README | `README.md` |

---

*For questions or follow-up, please refer to the full analysis notebook which contains step-by-step code, markdown explanations, and all supporting charts.*
