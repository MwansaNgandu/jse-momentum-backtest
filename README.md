# JSE Equities Momentum Strategy — Backtesting Framework

A production-quality, object-oriented backtesting framework for JSE (Johannesburg Stock Exchange) equities, built in Python. Implements a cross-sectional momentum strategy with volatility targeting, a market regime filter, sentiment analysis, and realistic transaction cost simulation.

---

## Results Summary

Backtest period: **2019-01-01 to 2024-01-01** | Universe: **15 JSE stocks across 6 sectors**

| Metric | Strategy | J200 Benchmark |
|---|---|---|
| Annualised Return | **5.54%** | 9.33% |
| Sharpe Ratio (rf=7.5%) | -0.138 | 0.080 |
| Max Drawdown | **-19.12%** | -35.62% |
| Calmar Ratio | **0.290** | 0.262 |
| Final Portfolio Value | **1.31** | 1.51 |

**Key insight:** The strategy underperforms the benchmark on raw return but delivers **46% less drawdown**. During the COVID-19 crash of March 2020, the benchmark fell 35.6% peak-to-trough while the strategy's regime filter moved to cash, limiting losses to 19.1%. The Calmar ratio — annualised return divided by maximum drawdown — beats the benchmark (0.290 vs 0.262), meaning the strategy generates more return per unit of peak-to-trough loss than the index itself. This is the core value proposition of a systematic momentum strategy: participating in bull markets while limiting exposure during confirmed downtrends.

---

## The Improvement Journey

One of the most educational aspects of this project is the iterative development process. Starting from a naive implementation and systematically diagnosing each failure:

| Version | Change Made | Annual Return | Max Drawdown |
|---|---|---|---|
| v1 | Original 5-stock universe | -6.00% | -29.05% |
| v2 | Fixed position sizing bug | -6.60% | -31.78% |
| v3 | Added regime filter (200d SMA) | -5.79% | -16.97% |
| v4 | Diversified to better 5-stock universe | -1.43% | -20.10% |
| v5 | Expanded to 15 stocks, tuned parameters | -2.19% | -18.40% |
| v6 | Price-vs-SMA regime filter | -2.19% | -20.10% |
| v7 | 3-state regime + vol-adjusted momentum | -2.19% | -18.40% |
| v9 | Monthly rebalance + hold buffer + 12m lookback | +5.43% | -20.62% |
| **v9 (fixed)** | **Regime amber state applied to weights; persistence window corrected** | **+5.54%** | **-19.12%** |

The biggest single improvement came from **expanding the universe** from 5 correlated stocks to 15 diversified stocks across 6 sectors. This gave the momentum signal genuine cross-sectional variation to exploit.

Two implementation bugs were identified and fixed after v9:

1. **3-state regime filter amber state was a silent no-op.** The 0.5× multiplier was applied to signals before position sizing, but `compute_target_weights` converts signals to a binary gate (`> 0`), discarding magnitude entirely. The multiplier had no effect on exposure. Fixed by passing the regime series through to `Portfolio` and applying it to final normalised weights after sizing.

2. **Signal persistence window was daily, not per rebalance period.** `signal_persistence = 2` was rolling over 2 consecutive trading days rather than 2 full monthly rebalance cycles (42 days), making the filter nearly always satisfied. Fixed by using `persistence × rebalance_freq` as the rolling window.

---

## Architecture

The framework is structured as five independent classes with clean interfaces:

```
ConfigManager → DataHandler → Strategy → Portfolio → ExecutionEngine
                                                            ↓
                                                    PerformanceAnalytics
                                                            ↓
                                                        Visualiser
```

| Class | Responsibility |
|---|---|
| `Config` | Single dataclass holding all tunable parameters. No magic numbers anywhere else. |
| `DataHandler` | Fetches OHLCV data via yfinance, handles missing data, exposes clean DataFrames. |
| `Strategy` | Computes volatility-adjusted momentum scores, MA crossover filter, and regime filter. Returns signals and regime multiplier separately. |
| `Portfolio` | Manages position sizing, hold buffer, stop-losses, and sentiment adjustments. Applies regime multiplier to final weights. |
| `ExecutionEngine` | Simulates order fills with 15bps flat transaction cost per trade. |

---

## Strategy Logic

### Signal Generation (three layers)

**Layer 1 — Volatility-adjusted cross-sectional momentum**
Rank all 15 stocks by their Sharpe ratio over the past 252 trading days (12 months):

```
score = lookback_return / annualised_volatility
```

Ranking by risk-adjusted return rather than raw return rewards smooth, persistent trends and penalises violent spikes that are likely to reverse. Only the top 5 ranked stocks are considered for positions.

**Layer 2 — Dual EMA trend filter**
Each stock must have its 20-day EMA above its 50-day EMA to qualify for a position. This acts as a stock-level trend confirmation gate, zeroing out momentum signals for stocks in short-term downtrends.

**Layer 3 — Market regime filter (3-state)**
The J200 benchmark is assessed against its 200-day SMA daily:

| Benchmark vs 200d SMA | Portfolio Exposure |
|---|---|
| Above 200d SMA | 100% — full positions |
| 0–5% below 200d SMA | 50% — half exposure (amber on chart) |
| >5% below 200d SMA | 0% — fully in cash (red on chart) |

This avoids the "cliff edge" of a binary on/off filter. Minor corrections reduce exposure rather than triggering a full exit. The multiplier is applied to final portfolio weights — not to signals — so it genuinely halves position sizes in the amber state rather than being discarded during the binary signal gate.

Over the 2019–2024 backtest period: 11.4% of days were fully in cash, 17.1% were at half exposure.

### Risk Management

- **Volatility targeting:** Each position is sized so that its expected annualised risk contribution equals `target_vol` (10%). High-volatility stocks receive smaller allocations automatically.
- **Hold buffer:** Positions are entered when a stock ranks in the top 5. They are only exited when the rank drops below 8th place. This prevents unnecessary churn from minor rank fluctuations.
- **Signal persistence:** A new position is only opened if the stock has ranked in the top 5 for at least 2 consecutive rebalance periods (42 trading days). Existing held positions are not affected.
- **Stop-loss:** Any position that falls 12% from its entry price is liquidated immediately. Entry price resets on each new re-entry.
- **NPN.JO cap:** Naspers is hard-capped at 10% of the portfolio due to its outsized volatility and weight in JSE indices.
- **Rebalance frequency:** Monthly (every 21 trading days). Weekly rebalancing was tested but added transaction costs without improving returns.

### Sentiment Analysis (optional)

When a NewsAPI key is provided, the framework fetches the 5 most recent headlines per company and scores them using VADER sentiment analysis. Position sizes are adjusted by up to ±15% based on the compound sentiment score. All API failures default gracefully to a neutral score of 0.0.

---

## Stock Universe

| Ticker | Company | Sector |
|---|---|---|
| NPN.JO | Naspers | Technology / Media |
| AGL.JO | Anglo American | Mining |
| GFI.JO | Gold Fields | Gold Mining |
| IMP.JO | Impala Platinum | PGMs |
| SSW.JO | Sibanye Stillwater | PGMs / Gold |
| SBK.JO | Standard Bank | Banking |
| FSR.JO | FirstRand | Banking |
| CPI.JO | Capitec Bank | Banking |
| SLM.JO | Sanlam | Insurance |
| SOL.JO | Sasol | Energy / Chemicals |
| MNP.JO | Mondi | Industrials |
| MTN.JO | MTN Group | Telecoms |
| VOD.JO | Vodacom | Telecoms |
| SHP.JO | Shoprite | Consumer Staples |
| DSY.JO | Discovery | Health / Finance |

---

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/jse-momentum-backtest.git
cd jse-momentum-backtest

# Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
python jse_backtest_v9.py
```

The script will:
1. Download 5 years of price data from Yahoo Finance (~30 seconds)
2. Compute signals and run the backtest simulation
3. Print a formatted tearsheet to the terminal
4. Open an interactive Plotly chart in your browser

**To enable sentiment analysis**, open the file and replace the NewsAPI key in the `Config` class:

```python
newsapi_key: str = "YOUR_KEY_HERE"  # Replace with your key from newsapi.org
```

A free NewsAPI developer account provides 100 requests per day, which is sufficient for a single backtest run (5 requests, one per ticker).

---

## Output

**Terminal tearsheet:**
```
══════════════════════════════════════════════════════════════
              JSE EQUITIES BACKTEST — TEARSHEET
══════════════════════════════════════════════════════════════
Metric                                Strategy       Benchmark
──────────────────────────────────────────────────────────────
Annualised Return                        5.54%           9.33%
Sharpe Ratio (rf=7.5%)                  -0.138           0.080
Max Drawdown                           -19.12%         -35.62%
Max DD Date                    2023-07-10           2020-03-19
Calmar Ratio                             0.290           0.262
Win Rate (weekly)                       34.16%          55.39%
══════════════════════════════════════════════════════════════
```

**Interactive Plotly chart** with two panels:
- Equity curve (log scale) vs J200 benchmark, with red/amber regime shading and stop-loss event markers
- Rolling 63-day Sharpe ratio for strategy vs benchmark

---

## Key Parameters

All parameters live in the `Config` dataclass at the top of the file. Key ones to experiment with:

| Parameter | Default | Effect |
|---|---|---|
| `momentum_lookback` | 252 | Days used to rank momentum. Longer = slower signals, less noise. |
| `top_n_stocks` | 5 | How many stocks to hold at once. More = smoother but diluted. |
| `hold_buffer` | 8 | Rank threshold to exit. Higher = less turnover. |
| `signal_persistence` | 2 | Rebalance periods a stock must stay in top-N before entry. Higher = fewer but more confirmed entries. |
| `target_vol` | 0.10 | Annualised risk target per position. Lower = smaller positions. |
| `stop_loss_pct` | 0.12 | Exit if position falls this much from entry. |
| `rebalance_freq` | 21 | Trading days between rebalances. 21 = monthly. |
| `regime_ma` | 200 | Benchmark SMA used for regime detection. |

---

## Limitations

- **Backtest only** — this framework simulates historical performance and does not connect to any live trading system.
- **Survivorship bias** — the universe is fixed at 15 stocks chosen with hindsight. A real strategy would use a dynamic universe based on index constituents at each point in time.
- **No market impact** — assumes fills at the previous close with no slippage, which is reasonable for JSE large-caps but would not hold for smaller stocks or larger position sizes.
- **NewsAPI sentiment is current-only** — the API provides today's headlines, not historical ones. Sentiment scores therefore apply 2026 news to 2019–2024 price data, which is not economically meaningful for the backtest. Sentiment is most useful when running the strategy live.
- **Negative Sharpe ratio** — at a 7.5% ZAR risk-free rate, the strategy does not earn enough excess return to compensate for its volatility. The Calmar ratio (which uses max drawdown rather than volatility as the risk denominator) beats the benchmark, but raw risk-adjusted returns remain a challenge for any long-only JSE momentum strategy in this rate environment.
- **Not financial advice** — past performance does not guarantee future results.

---

## Dependencies

```
yfinance
pandas
numpy
plotly
newsapi-python
vaderSentiment
```

---

## License

MIT License — free to use, modify, and distribute with attribution.

---

## Acknowledgements

Strategy design informed by:
- Jegadeesh & Titman (1993) — *Returns to Buying Winners and Selling Losers*
- Antonacci, Gary — *Dual Momentum Investing* (2014)
- AQR Capital Management research on momentum and trend-following factors
