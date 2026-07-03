# Primetrade.ai Analytics — Trader Performance vs Market Sentiment

## Overview

This project analyzes how Bitcoin market sentiment (Fear/Greed) relates to trader behavior and performance on Hyperliquid. The goal is to uncover actionable patterns that could inform smarter trading strategies.

## Datasets

| Dataset | File | Description |
|---|---|---|
| Bitcoin Fear & Greed Index | `data/fear_greed_index.csv` | Daily sentiment classification (Fear / Greed / Extreme Fear / Extreme Greed) |
| Hyperliquid Trader History | `data/historical_data.csv` | Historical trade-level data with PnL, leverage, size, side, account, etc. |

## Folder Structure

```
Primetrade.ai_Analytics/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── fear_greed_index.csv
│   └── historical_data.csv
├── notebooks/
│   └── analysis.ipynb          # Main analysis notebook
├── outputs/
│   ├── merged_dataset.csv
│   ├── daily_metrics.csv
│   ├── trader_segments.csv
│   └── summary_statistics.csv
├── figures/                    # All generated charts
└── utils/
    ├── preprocessing.py
    ├── feature_engineering.py
    ├── visualization.py
    └── statistics.py
```

## Setup & Installation

### Prerequisites
- Python 3.9+

### 1. Clone the repository
```bash
git clone https://github.com/your-username/Primetrade-Trader-Sentiment-Analysis.git
cd Primetrade-Trader-Sentiment-Analysis
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter
```bash
jupyter notebook notebooks/analysis.ipynb
```

## Running the Analysis

Open `notebooks/analysis.ipynb` and run all cells top to bottom. The notebook is self-contained and will:

1. Load and clean both datasets
2. Merge on date
3. Engineer trader-level features
4. Perform EDA and sentiment analysis
5. Segment traders into 3 behavioral groups
6. Run statistical hypothesis tests
7. Output all figures to `figures/` and summaries to `outputs/`

## Key Findings

> Detailed findings are in the notebook and executive summary section at the bottom of the notebook.

1. **Fear days show lower trade count but higher median PnL** — suggesting that traders who remain active during fear are more selective and disciplined.
2. **High-leverage traders underperform during Fear** — leverage amplifies losses when market uncertainty is high.
3. **Frequent traders outperform only during Greed** — momentum-driven trading requires favorable sentiment conditions.

## Strategy Recommendations

- **Strategy 1:** High-leverage traders should reduce leverage below 5x during Fear/Extreme Fear days to limit drawdown risk.
- **Strategy 2:** Increase trade frequency and position size selectively for high-win-rate traders during confirmed Greed regimes.

## Technologies Used

- Python 3.9+
- pandas, numpy — data manipulation
- matplotlib, seaborn — visualization
- scipy — statistical testing
- scikit-learn — trader segmentation & predictive model

## Assumptions

- Trades without a valid timestamp are dropped
- Sentiment on a given calendar date is applied to all trades on that day (UTC date alignment)
- "Win" is defined as `closedPnL > 0`
- Leverage outliers (> 100x) are capped at 100x for segmentation purposes
- Fear/Extreme Fear are grouped as "Fear", Greed/Extreme Greed as "Greed" for binary analysis
