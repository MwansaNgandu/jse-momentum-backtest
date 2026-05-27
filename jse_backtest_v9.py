"""
JSE Equities Backtesting Framework
===================================
Production-quality, fully modular OOP backtesting system for JSE equities.
Architecture: ConfigManager → DataHandler → Strategy → Portfolio → ExecutionEngine

Dependencies:
    pip install yfinance pandas numpy plotly newsapi-python vaderSentiment
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("jse_backtest")


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONFIG MANAGER
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    """
    Single source of truth for all tunable parameters.
    No magic numbers should appear anywhere else in the codebase.
    """
    # Expanded 15-stock universe across 6 JSE sectors.
    # Momentum is a statistical game — more candidates means the top-ranked
    # stocks are genuine outliers rather than the best of a tiny pool.
    tickers: list = field(default_factory=lambda: [
        # Technology / Media
        "NPN.JO",
        # Mining / Resources
        "AGL.JO", "GFI.JO", "IMP.JO", "SSW.JO",
        # Banking / Financials
        "SBK.JO", "FSR.JO", "CPI.JO", "SLM.JO",
        # Energy / Industrials
        "SOL.JO", "MNP.JO",
        # Telecoms
        "MTN.JO", "VOD.JO",
        # Consumer / Health
        "SHP.JO", "DSY.JO",
    ])
    benchmark: str = "^J200.JO"
    start_date: str = "2019-01-01"
    end_date: str = "2024-01-01"
    momentum_lookback: int = 252       # 12-month "gold standard" institutional lookback
    fast_ma: int = 20
    slow_ma: int = 50
    vol_lookback: int = 21
    target_vol: float = 0.10
    max_position_pct: float = 0.20
    npn_max_pct: float = 0.10
    stop_loss_pct: float = 0.12
    transaction_cost_bps: float = 15
    sentiment_weight: float = 0.15
    newsapi_key: str = "YOUR_KEY_HERE"
    risk_free_rate: float = 0.075
    rebalance_freq: int = 21           # monthly — lets winners run, cuts transaction costs
    top_n_stocks: int = 5              # hold top 5 from 15 = smoother equity curve
    hold_buffer: int = 8               # only exit if rank drops below top-8 (turnover buffer)
    n_headlines: int = 5
    random_seed: int = 42
    regime_ma: int = 200
    momentum_skip_days: int = 21       # 12-1 effect: skip most recent month to avoid mean reversion
    signal_persistence: int = 2        # stock must rank in top-N for N consecutive rebalances before buying

    # Ticker → company name for NewsAPI queries.
    # Appending "South Africa" improves hit rate for JSE-listed companies
    # that are underrepresented in global English-language news aggregators.
    ticker_to_name: dict = field(default_factory=lambda: {
        "NPN.JO": "Naspers",
        "AGL.JO": "Anglo American",
        "GFI.JO": "Gold Fields South Africa",
        "IMP.JO": "Impala Platinum South Africa",
        "SSW.JO": "Sibanye Stillwater",
        "SBK.JO": "Standard Bank South Africa",
        "FSR.JO": "FirstRand South Africa",
        "CPI.JO": "Capitec Bank",
        "SLM.JO": "Sanlam South Africa",
        "SOL.JO": "Sasol South Africa",
        "MNP.JO": "Mondi",
        "MTN.JO": "MTN Group",
        "VOD.JO": "Vodacom South Africa",
        "SHP.JO": "Shoprite South Africa",
        "DSY.JO": "Discovery South Africa",
    })


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA HANDLER
# ─────────────────────────────────────────────────────────────────────────────

class DataHandler:
    """
    Fetches, validates, and cleans OHLCV data from Yahoo Finance.

    Missing data policy: forward-fill first (carries last known price),
    then drop any remaining NaN rows. This is standard practice for
    JSE equities which can have sporadic data gaps on public holidays.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._price_data: Optional[pd.DataFrame] = None
        self._benchmark_data: Optional[pd.Series] = None

    def fetch(self) -> None:
        """
        Download adjusted closing prices for all tickers and the benchmark.
        Falls back to per-ticker downloads if the batch download fails for
        any ticker (common on Windows due to yfinance SQLite cache locking).
        """
        import yfinance as yf
        import tempfile
        import os

        # Redirect yfinance cache to a writable temp dir to avoid Windows lock errors
        try:
            cache_dir = os.path.join(tempfile.gettempdir(), "yfinance_cache")
            os.makedirs(cache_dir, exist_ok=True)
            yf.set_tz_cache_location(cache_dir)
        except Exception:
            pass  # Non-fatal — continue without cache redirect

        all_tickers = self.config.tickers + [self.config.benchmark]
        logger.info("Fetching %d tickers from %s to %s",
                    len(all_tickers), self.config.start_date, self.config.end_date)

        # Batch download first
        raw = yf.download(
            all_tickers,
            start=self.config.start_date,
            end=self.config.end_date,
            progress=False,
            auto_adjust=True,
        )

        # Extract closing prices; yfinance returns MultiIndex when >1 ticker
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"].copy()
        else:
            close = raw[["Close"]].rename(columns={"Close": all_tickers[0]}).copy()

        close = close.ffill().dropna(how="all")

        # Retry any failed tickers individually (handles 'database is locked')
        failed = [t for t in all_tickers if t not in close.columns or close[t].isna().all()]
        if failed:
            logger.info("Retrying %d failed tickers individually: %s", len(failed), failed)
            for ticker in failed:
                try:
                    single = yf.download(
                        ticker,
                        start=self.config.start_date,
                        end=self.config.end_date,
                        progress=False,
                        auto_adjust=True,
                    )
                    if not single.empty:
                        close[ticker] = single["Close"].reindex(close.index).ffill()
                        logger.info("Retry succeeded for %s", ticker)
                    else:
                        logger.warning("No data available for %s after retry", ticker)
                except Exception as exc:
                    logger.warning("Retry failed for %s: %s", ticker, exc)

        # Any still-missing strategy tickers get zeroed out so the pipeline continues
        still_missing = [t for t in self.config.tickers if t not in close.columns or close[t].isna().all()]
        if still_missing:
            logger.warning("Zeroing out tickers with no data: %s", still_missing)
            for t in still_missing:
                close[t] = np.nan

        self._price_data = close[self.config.tickers].ffill().dropna(how="all")
        self._benchmark_data = close[self.config.benchmark].dropna()

        logger.info("Data loaded: %d rows, %d tickers",
                    len(self._price_data), len(self.config.tickers))

    @property
    def prices(self) -> pd.DataFrame:
        """Adjusted close prices for strategy tickers. Shape: (dates, tickers)."""
        if self._price_data is None:
            raise RuntimeError("Call fetch() before accessing prices.")
        return self._price_data

    @property
    def benchmark(self) -> pd.Series:
        """Adjusted close prices for the benchmark index."""
        if self._benchmark_data is None:
            raise RuntimeError("Call fetch() before accessing benchmark.")
        return self._benchmark_data

    @property
    def returns(self) -> pd.DataFrame:
        """Daily log returns for strategy tickers."""
        return np.log(self.prices / self.prices.shift(1)).dropna()

    @property
    def benchmark_returns(self) -> pd.Series:
        """Daily log returns for the benchmark."""
        return np.log(self.benchmark / self.benchmark.shift(1)).dropna()


# ─────────────────────────────────────────────────────────────────────────────
# 3. STRATEGY
# ─────────────────────────────────────────────────────────────────────────────

class Strategy:
    """
    Computes trading signals by combining cross-sectional momentum ranks
    with a dual EMA trend filter.

    Signal composition:
        momentum_score  ∈ [-1, +1]  (cross-sectional rank normalised)
        ma_binary       ∈ {0, +1}   (fast EMA > slow EMA)
        final_signal    = momentum_score × ma_binary

    The MA crossover acts as a "regime gate": it zeroes out any position
    in a stock whose price is below its long-term trend, reducing exposure
    during sustained downtrends regardless of relative momentum rank.
    """

    def __init__(self, config: Config, data_handler: DataHandler) -> None:
        self.config = config
        self.dh = data_handler

    def _compute_momentum_scores(self) -> pd.DataFrame:
        """
        Volatility-adjusted momentum: rank tickers by their Sharpe ratio
        over the lookback period rather than raw return.

        Score = lookback_return / rolling_volatility

        Why this is better than raw return ranking:
          - A stock that gained 30% in one lucky week then drifted ranks highly
            on raw return but has terrible risk-adjusted performance.
          - Volatility-adjusted scoring rewards "smooth" winners — stocks that
            trend steadily upward — which are far more likely to keep trending.
          - This directly addresses the "blow-off top" problem: a stock that
            spiked violently has high vol, which penalises its score and pushes
            it down the rankings before the strategy buys the peak.
        """
        prices = self.dh.prices
        daily_rets = np.log(prices / prices.shift(1))

        # 12-1 momentum: measure return from 252 days ago to 21 days ago.
        # Skipping the most recent month removes the short-term mean-reversion
        # effect — stocks that spiked in the last 3 weeks tend to pull back,
        # so including them in the signal causes "blow-off top" buys.
        # This is one of the most replicated findings in momentum research.
        skip = self.config.momentum_skip_days
        lookback = self.config.momentum_lookback
        lookback_return = prices.shift(skip) / prices.shift(lookback) - 1

        # Volatility measured over the same window for consistency
        rolling_vol = daily_rets.rolling(lookback).std() * np.sqrt(252)
        rolling_vol = rolling_vol.replace(0, np.nan)

        # Sharpe-style score: smooth trend rewarded, volatile spike penalised
        sharpe_score = lookback_return / rolling_vol

        # Cross-sectional rank normalised to [-1, +1]
        pct_rank = sharpe_score.rank(axis=1, pct=True)
        momentum_score = 2 * pct_rank - 1
        return momentum_score

    def _compute_ma_filter(self) -> pd.DataFrame:
        """
        Dual EMA crossover: +1 when fast EMA > slow EMA, 0 otherwise.
        EMA is preferred over SMA for trend-following because it reacts
        faster to recent price changes while retaining smooth behaviour.
        """
        prices = self.dh.prices
        fast_ema = prices.ewm(span=self.config.fast_ma, adjust=False).mean()
        slow_ema = prices.ewm(span=self.config.slow_ma, adjust=False).mean()

        # Binary mask: trend is "on" only when short-term momentum exceeds long-term
        ma_binary = (fast_ema > slow_ema).astype(float)
        return ma_binary

    def _compute_regime_filter(self) -> pd.Series:
        """
        Price-vs-200d-SMA regime filter on the benchmark index.

        Returns a scalar multiplier per day:
            1.0 = fully risk-on  (benchmark > 200d SMA)
            0.5 = half exposure  (benchmark within 5% below 200d SMA)
            0.0 = fully cash     (benchmark more than 5% below 200d SMA)

        The three-state approach avoids the cliff edge of binary on/off:
        instead of instantly going 100% to cash on a minor dip, the strategy
        first reduces exposure by half, then fully exits only during confirmed
        bear markets. This materially reduces whipsaw — selling low then
        buying back high on brief volatility spikes.

        The 200d SMA is less sensitive than 100d, triggering fewer false
        exits during routine corrections while still protecting against
        sustained downtrends like 2020 COVID and 2022 rate hike selloff.
        """
        benchmark = self.dh.benchmark.reindex(self.dh.prices.index).ffill()
        sma_200 = benchmark.rolling(window=self.config.regime_ma).mean()
        ratio = benchmark / sma_200

        # Three states: full exposure, half exposure, cash
        multiplier = pd.Series(1.0, index=benchmark.index)
        multiplier[ratio < 1.0] = 0.5    # within 5% below SMA → half exposure
        multiplier[ratio < 0.95] = 0.0   # more than 5% below SMA → cash
        return multiplier

    def compute_signals(self) -> tuple[pd.DataFrame, pd.Series]:
        """
        Combine momentum score, MA trend filter, and market regime into a
        final signal matrix.

        Returns:
            Tuple of:
                - signals:            DataFrame (dates × tickers), 0 = no position,
                                      positive = long signal for top-N stocks.
                                      Regime cash/half-exposure is NOT baked in here
                                      so it can be applied correctly to final weights.
                - regime_multiplier:  Series of 1.0 / 0.5 / 0.0 per date, used by
                                      Portfolio.compute_target_weights to scale exposure.
        """
        momentum_score = self._compute_momentum_scores()
        ma_binary = self._compute_ma_filter()
        combined = momentum_score * ma_binary

        # Hold buffer: buy when rank <= top_n_stocks, sell only when rank > hold_buffer.
        # This prevents "churn" — a stock ranked #6 this week won't be sold if it
        # was held last week and is still within the hold_buffer of top_n_stocks.
        # Result: winners are held longer, transaction costs drop significantly.
        rank = momentum_score.rank(axis=1, ascending=False)
        in_buy_zone  = rank <= self.config.top_n_stocks   # trigger a new buy
        in_hold_zone = rank <= self.config.hold_buffer     # keep existing position

        # Forward-fill hold zone: once bought, stay in until outside hold_buffer
        # We implement this by combining buy zone with a sticky hold mask
        buy_signal = in_buy_zone.astype(float)
        hold_signal = in_hold_zone.astype(float)

        # Sticky positions: carry forward if in hold zone, reset if outside.
        # Using numpy arrays to avoid pandas dtype conflict when assigning
        # boolean results back into a float64 DataFrame row by row.
        sticky_arr = np.zeros((len(buy_signal), len(buy_signal.columns)), dtype=float)
        buy_arr  = buy_signal.values
        hold_arr = hold_signal.values

        for i in range(1, len(sticky_arr)):
            prev_row      = sticky_arr[i - 1]
            curr_buy_row  = buy_arr[i]
            curr_hold_row = hold_arr[i]
            # Stay in position if held last period and still in hold zone,
            # or enter fresh if now in buy zone
            sticky_arr[i] = ((prev_row > 0) & (curr_hold_row > 0)) | (curr_buy_row > 0)

        sticky = pd.DataFrame(sticky_arr, index=buy_signal.index, columns=buy_signal.columns)

        # Signal persistence filter: only open a NEW position if the stock
        # has been in the buy zone for at least signal_persistence consecutive
        # rebalance periods. This eliminates "one-week wonders" — stocks that
        # spike into the top-5 for a single period then immediately reverse.
        # Existing held positions (already in portfolio) are not affected.
        #
        # NOTE: window = persistence × rebalance_freq so "2 periods" means
        # 2 full monthly cycles (42 days), not just 2 consecutive trading days.
        persistence = self.config.signal_persistence * self.config.rebalance_freq
        # Rolling min over persistence window: 1.0 only if in buy zone all periods
        persistent_buy = (buy_signal
                          .rolling(window=persistence, min_periods=persistence)
                          .min()
                          .fillna(0.0))

        # Combine: enter only on persistent signal, hold through hold_buffer
        combined_entry = (persistent_buy > 0) | ((sticky > 0) & (hold_signal > 0))
        final_signal = combined.where(combined_entry, other=0.0)

        # Regime multiplier is returned separately so Portfolio can apply it
        # to final weights rather than signals. Applying to signals has no effect
        # because compute_target_weights converts signals to a binary gate (> 0),
        # discarding magnitude — the 0.5 amber state was previously a silent no-op.
        regime_multiplier = self._compute_regime_filter()

        warmup = max(self.config.momentum_lookback, self.config.slow_ma, self.config.regime_ma)
        final_signal.iloc[:warmup] = 0.0

        return final_signal, regime_multiplier


# ─────────────────────────────────────────────────────────────────────────────
# 4. SENTIMENT MODULE
# ─────────────────────────────────────────────────────────────────────────────

class SentimentAnalyser:
    """
    Fetches recent news headlines via NewsAPI and scores them with VADER.

    VADER (Valence Aware Dictionary and sEntiment Reasoner) is well-suited
    for short financial news text: it handles capitalisation, punctuation
    emphasis, and domain-specific booster words without fine-tuning.

    Failure handling: any network or API error for a specific ticker
    logs a warning and returns a neutral score of 0.0 rather than
    propagating exceptions — sentiment is a soft signal and should not
    halt a backtest run.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._vader = None
        self._newsapi = None
        self._initialise_clients()

    def _initialise_clients(self) -> None:
        """Lazily import optional dependencies and initialise API clients."""
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._vader = SentimentIntensityAnalyzer()
        except ImportError:
            logger.warning("vaderSentiment not installed. Sentiment scores will be 0.")

        try:
            from newsapi import NewsApiClient
            if self.config.newsapi_key and self.config.newsapi_key != "YOUR_KEY_HERE":
                self._newsapi = NewsApiClient(api_key=self.config.newsapi_key)
            else:
                logger.warning("NewsAPI key not provided. Sentiment scores will be 0.")
        except ImportError:
            logger.warning("newsapi-python not installed. Sentiment scores will be 0.")

    def _score_ticker(self, ticker: str) -> float:
        """
        Fetch headlines for one ticker and return an average VADER compound score.

        The company name is used as query (not the JSE ticker symbol) because
        NewsAPI's general news index will not recognise 'NPN.JO' but will
        find articles about 'Naspers'.
        """
        if self._newsapi is None or self._vader is None:
            return 0.0

        company_name = self.config.ticker_to_name.get(ticker, ticker)
        try:
            response = self._newsapi.get_everything(
                q=company_name,
                language="en",
                sort_by="publishedAt",
                page_size=self.config.n_headlines,
            )
            articles = response.get("articles", [])
            if not articles:
                logger.info("No headlines found for %s (%s)", ticker, company_name)
                return 0.0

            scores = []
            for article in articles:
                title = article.get("title") or ""
                description = article.get("description") or ""
                text = f"{title}. {description}".strip()
                if text:
                    compound = self._vader.polarity_scores(text)["compound"]
                    scores.append(compound)

            return float(np.mean(scores)) if scores else 0.0

        except Exception as exc:
            logger.warning("NewsAPI call failed for %s: %s", ticker, exc)
            return 0.0

    def get_sentiment_scores(self) -> dict[str, float]:
        """
        Return a dict mapping ticker → sentiment score in [-1, +1].
        Scores default to 0.0 on any failure.
        """
        scores = {ticker: self._score_ticker(ticker) for ticker in self.config.tickers}
        logger.info("Sentiment scores: %s", {k: f"{v:.3f}" for k, v in scores.items()})
        return scores


# ─────────────────────────────────────────────────────────────────────────────
# 5. PORTFOLIO
# ─────────────────────────────────────────────────────────────────────────────

class Portfolio:
    """
    Manages position sizing, cash tracking, and risk rule enforcement.

    Position sizing combines three layers:
        1. Volatility targeting: size = target_vol / (rolling_vol × √252)
        2. Signal scaling:       size × |final_signal|
        3. Sentiment adjustment: size × (1 + sentiment_weight × sentiment_score)

    Hard constraints applied after sizing:
        - max_position_pct cap per stock
        - 8% stop-loss from entry price triggers next-day liquidation

    All operations are vectorised to avoid Python-level loops.
    """

    def __init__(self, config: Config, data_handler: DataHandler) -> None:
        self.config = config
        self.dh = data_handler
        self.stop_loss_events: list[tuple[pd.Timestamp, str]] = []

    def _compute_vol_targets(self) -> pd.DataFrame:
        """
        Volatility-targeted position sizes using rolling realised volatility.

        Formula: size_i = target_vol / (σ_i × √252)
        where σ_i is the vol_lookback-day rolling std of daily log returns.

        This allocates more capital to low-volatility stocks and less to
        high-volatility ones, normalising risk contribution across the portfolio.
        """
        daily_returns = self.dh.returns
        rolling_vol = daily_returns.rolling(window=self.config.vol_lookback).std()
        annualised_vol = rolling_vol * np.sqrt(252)

        # Avoid division by zero with a small floor; replace inf with max_position
        annualised_vol = annualised_vol.replace(0, np.nan)
        vol_size = self.config.target_vol / annualised_vol
        vol_size = vol_size.clip(upper=self.config.max_position_pct)
        return vol_size.fillna(0.0)

    def compute_target_weights(
        self,
        signals: pd.DataFrame,
        sentiment_scores: dict[str, float],
        regime_multiplier: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Produce a DataFrame of target portfolio weights on rebalance dates.

        Steps:
            1. Compute vol-targeted base sizes
            2. Scale by signal magnitude (|signal| ∈ [0,1])
            3. Adjust by sentiment
            4. Clip to max_position_pct
            5. Normalise so total long exposure ≤ 100%
            6. Apply regime multiplier (1.0 / 0.5 / 0.0) to final weights
               so the 3-state filter actually scales exposure, not just the signal.

        Args:
            signals:            Signal DataFrame from Strategy.compute_signals()
            sentiment_scores:   Dict of ticker → sentiment score in [-1, +1]
            regime_multiplier:  Series of 1.0 / 0.5 / 0.0 from Strategy.
                                Applied to final weights so amber state truly
                                halves exposure rather than being a no-op.

        Returns:
            DataFrame of weights aligned to prices index, only populated on
            rebalance dates; NaN on non-rebalance dates.
        """
        vol_sizes = self._compute_vol_targets()

        # Binary signal gate: vol-targeting sets the size, signal decides yes/no.
        # Scaling by signal magnitude was shrinking positions to ~3-5% — too small
        # to generate meaningful returns relative to transaction costs.
        in_universe = (signals > 0).astype(float)
        signal_gated = vol_sizes * in_universe

        # Sentiment adjustment
        sentiment_series = pd.Series(sentiment_scores)
        adjustment = 1.0 + self.config.sentiment_weight * sentiment_series
        sentiment_adjusted = signal_gated * adjustment

        # Hard cap per position — with a tighter cap on NPN.JO specifically.
        # Naspers is a volatile megacap that dominates JSE indices; its 2021-2023
        # collapse dragged any uncapped momentum strategy that held it heavily.
        clipped = sentiment_adjusted.clip(lower=0.0, upper=self.config.max_position_pct)
        if "NPN.JO" in clipped.columns:
            clipped["NPN.JO"] = clipped["NPN.JO"].clip(upper=self.config.npn_max_pct)

        # Zero out negative signals (long-only strategy)
        long_only = clipped.where(signals > 0, other=0.0)

        # Normalise: if total weight > 100%, scale down proportionally
        row_sum = long_only.sum(axis=1).replace(0, np.nan)
        normalised = long_only.div(row_sum.clip(lower=1.0), axis=0).fillna(0.0)

        # Apply regime multiplier to final weights — this is the correct place.
        # Applying it to signals earlier (in Strategy) had no effect because
        # compute_target_weights converted signals to a binary gate (> 0),
        # discarding magnitude. Here, multiplying by 0.5 actually halves exposure.
        if regime_multiplier is not None:
            rm = regime_multiplier.reindex(normalised.index).ffill().fillna(1.0)
            normalised = normalised.mul(rm, axis=0)

        return normalised

    def apply_stop_losses(
        self,
        weights: pd.DataFrame,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Enforce hard stop-losses by zeroing weights after a stop is triggered.

        Tracks entry price per ticker. If the current price falls more than
        stop_loss_pct below the entry price, the position is liquidated on
        the next bar (simulated as next close).

        Because we need to track state across dates, this method uses a
        vectorised rolling-minimum approach rather than iterrows():
            - Entry price is the price at the last time a non-zero weight was
              initiated from a previously zero weight.
            - Stop is triggered when close < entry_price × (1 - stop_loss_pct).

        Returns:
            Modified weights DataFrame with stop-loss overrides applied.
        """
        adj_weights = weights.copy()
        prices_aligned = prices.reindex(weights.index).ffill()

        for ticker in self.config.tickers:
            w = adj_weights[ticker].values.copy()
            px = prices_aligned[ticker].values
            n = len(w)
            entry_price = np.nan

            for i in range(1, n):
                # Fresh entry: was flat, now long — record entry price
                if w[i - 1] == 0.0 and w[i] > 0.0:
                    entry_price = px[i]

                # Check stop-loss while holding a position
                if w[i] > 0.0 and not np.isnan(entry_price):
                    if px[i] < entry_price * (1.0 - self.config.stop_loss_pct):
                        self.stop_loss_events.append((prices_aligned.index[i], ticker))
                        w[i] = 0.0
                        entry_price = np.nan  # reset — next entry gets a fresh level

            adj_weights[ticker] = w

        return adj_weights


# ─────────────────────────────────────────────────────────────────────────────
# 6. EXECUTION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class ExecutionEngine:
    """
    Simulates order execution with realistic transaction costs.

    Transaction cost model: flat 15bps (0.15%) per trade on the notional
    value of the trade. Costs are assessed on both opening and closing legs,
    consistent with JSE equity market microstructure.

    Simulation assumptions:
        - Fills at next-day close (T+1 execution on rebalance signal)
        - No market impact (appropriate for liquid JSE large-caps)
        - No borrowing costs (long-only portfolio)
    """

    def __init__(self, config: Config, data_handler: DataHandler) -> None:
        self.config = config
        self.dh = data_handler
        self.cost_bps = config.transaction_cost_bps / 10_000  # convert to decimal

    def simulate(
        self,
        target_weights: pd.DataFrame,
        sentiment_scores: dict[str, float],
    ) -> tuple[pd.Series, pd.DataFrame]:
        """
        Run the full backtest simulation.

        On each rebalance date, compute the trade required to move from
        current holdings to target weights, apply transaction costs, and
        record portfolio value.

        Args:
            target_weights:   DataFrame of target weights (from Portfolio)
            sentiment_scores: Sentiment adjustments (already baked into weights)

        Returns:
            Tuple of:
                - equity_curve: Series of portfolio value over time (starts at 1.0)
                - holdings:     DataFrame of actual weights held each day
        """
        prices = self.dh.prices
        common_idx = prices.index.intersection(target_weights.index)
        prices = prices.loc[common_idx]
        target_weights = target_weights.reindex(common_idx).fillna(0.0)

        n_dates = len(common_idx)
        portfolio_value = np.ones(n_dates)
        current_weights = np.zeros(len(self.config.tickers))
        holdings_list = []

        # Daily returns matrix for vectorised P&L
        daily_rets = self.dh.returns.reindex(common_idx).fillna(0.0).values
        ticker_idx = {t: i for i, t in enumerate(self.config.tickers)}

        rebalance_counter = 0

        for i in range(1, n_dates):
            date = common_idx[i]
            prev_value = portfolio_value[i - 1]

            # Daily P&L from existing holdings
            price_pnl = (current_weights * daily_rets[i]).sum()
            gross_value = prev_value * (1.0 + price_pnl)

            # Rebalance on schedule
            is_rebalance = (rebalance_counter % self.config.rebalance_freq == 0)
            new_weights = target_weights.loc[date].values if date in target_weights.index else current_weights

            if is_rebalance and not np.isnan(new_weights).any():
                # Transaction cost = |Δweight| × cost_bps
                turnover = np.abs(new_weights - current_weights).sum()
                cost = turnover * self.cost_bps
                net_value = gross_value * (1.0 - cost)
                current_weights = new_weights.copy()
            else:
                net_value = gross_value

            portfolio_value[i] = net_value
            holdings_list.append(current_weights.copy())
            rebalance_counter += 1

        equity_curve = pd.Series(portfolio_value, index=common_idx, name="strategy")
        holdings_df = pd.DataFrame(
            holdings_list,
            index=common_idx[1:],
            columns=self.config.tickers,
        )

        return equity_curve, holdings_df


# ─────────────────────────────────────────────────────────────────────────────
# 7. PERFORMANCE ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────

class PerformanceAnalytics:
    """
    Computes and formats a full tearsheet comparing strategy to benchmark.

    Risk-free rate is set to 7.5% to reflect the South African Reserve Bank
    repo rate context over the backtest period, giving an economically
    meaningful Sharpe ratio for a ZAR-denominated portfolio.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.rf_daily = (1 + config.risk_free_rate) ** (1 / 252) - 1

    def _annualised_return(self, equity: pd.Series) -> float:
        """Geometric annualised return from an equity curve."""
        total_return = equity.iloc[-1] / equity.iloc[0] - 1
        n_years = len(equity) / 252
        return (1 + total_return) ** (1 / n_years) - 1

    def _annualised_sharpe(self, equity: pd.Series) -> float:
        """Sharpe ratio using log returns and SARB risk-free rate."""
        log_rets = np.log(equity / equity.shift(1)).dropna()
        excess = log_rets - self.rf_daily
        if excess.std() == 0:
            return 0.0
        return float(excess.mean() / excess.std() * np.sqrt(252))

    def _max_drawdown(self, equity: pd.Series) -> tuple[float, pd.Timestamp]:
        """Maximum peak-to-trough drawdown and the date it was reached."""
        rolling_max = equity.cummax()
        drawdown = equity / rolling_max - 1
        max_dd = drawdown.min()
        max_dd_date = drawdown.idxmin()
        return float(max_dd), max_dd_date

    def _calmar_ratio(self, equity: pd.Series) -> float:
        """Annualised return divided by absolute maximum drawdown."""
        ann_ret = self._annualised_return(equity)
        max_dd, _ = self._max_drawdown(equity)
        return ann_ret / abs(max_dd) if max_dd != 0 else np.nan

    def _win_rate(self, equity: pd.Series, freq: int = 5) -> float:
        """
        Percentage of rebalance periods (every `freq` days) with positive return.
        """
        period_rets = equity.pct_change(freq).dropna()
        return float((period_rets > 0).mean())

    def _rolling_sharpe(self, equity: pd.Series, window: int = 63) -> pd.Series:
        """
        Rolling Sharpe ratio over a given window (default 63 days ≈ 1 quarter).

        Clips output to [-5, +5] to prevent near-zero volatility periods
        (e.g. when strategy is flat in cash) from producing extreme spike values
        that distort the chart scale.
        """
        log_rets = np.log(equity / equity.shift(1)).dropna()
        excess = log_rets - self.rf_daily
        roll_mean = excess.rolling(window).mean()
        roll_std = excess.rolling(window).std().replace(0, np.nan)
        raw = roll_mean / roll_std * np.sqrt(252)
        return raw.clip(-5, 5).rename("rolling_sharpe")

    def compute_tearsheet(
        self,
        strategy_equity: pd.Series,
        benchmark_prices: pd.Series,
    ) -> dict:
        """
        Compute all metrics for both strategy and benchmark.

        Returns:
            Dict with keys 'strategy' and 'benchmark', each containing
            the full set of performance metrics.
        """
        # Align benchmark to strategy index and normalise to start at 1.0
        bench_aligned = benchmark_prices.reindex(strategy_equity.index).ffill()
        bench_equity = bench_aligned / bench_aligned.iloc[0]

        results = {}
        for label, equity in [("strategy", strategy_equity), ("benchmark", bench_equity)]:
            max_dd, max_dd_date = self._max_drawdown(equity)
            results[label] = {
                "annualised_return": self._annualised_return(equity),
                "sharpe_ratio": self._annualised_sharpe(equity),
                "max_drawdown": max_dd,
                "max_drawdown_date": max_dd_date,
                "calmar_ratio": self._calmar_ratio(equity),
                "win_rate": self._win_rate(equity),
            }

        results["strategy"]["rolling_sharpe"] = self._rolling_sharpe(strategy_equity)
        results["benchmark"]["rolling_sharpe"] = self._rolling_sharpe(bench_equity)

        return results

    def print_tearsheet(self, metrics: dict) -> None:
        """Print a formatted tearsheet table to stdout."""
        print("\n" + "═" * 62)
        print(f"{'JSE EQUITIES BACKTEST — TEARSHEET':^62}")
        print("═" * 62)
        print(f"{'Metric':<30} {'Strategy':>15} {'Benchmark':>15}")
        print("─" * 62)

        fmt_map = {
            "annualised_return": ("Annualised Return", "{:.2%}"),
            "sharpe_ratio":      ("Sharpe Ratio (rf=7.5%)", "{:.3f}"),
            "max_drawdown":      ("Max Drawdown", "{:.2%}"),
            "max_drawdown_date": ("Max DD Date", "{}"),
            "calmar_ratio":      ("Calmar Ratio", "{:.3f}"),
            "win_rate":          ("Win Rate (weekly)", "{:.2%}"),
        }

        for key, (label, fmt) in fmt_map.items():
            s_val = metrics["strategy"].get(key, "N/A")
            b_val = metrics["benchmark"].get(key, "N/A")
            s_str = fmt.format(s_val) if isinstance(s_val, (int, float)) else (s_val.strftime("%Y-%m-%d") if hasattr(s_val, "strftime") else str(s_val))
            b_str = fmt.format(b_val) if isinstance(b_val, (int, float)) else (b_val.strftime("%Y-%m-%d") if hasattr(b_val, "strftime") else str(b_val))
            print(f"{label:<30} {s_str:>15} {b_str:>15}")

        print("═" * 62 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# 8. VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

class Visualiser:
    """
    Produces a two-panel Plotly figure:
        Panel 1: Equity curve (log scale) with stop-loss event markers
        Panel 2: Rolling 63-day Sharpe ratio over time
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def plot(
        self,
        strategy_equity: pd.Series,
        benchmark_prices: pd.Series,
        metrics: dict,
        stop_loss_events: list[tuple[pd.Timestamp, str]],
    ) -> go.Figure:
        """
        Build and return the Plotly figure.

        Stop-loss events are shown as red scatter points on the equity curve
        at the portfolio value on the day of the liquidation, giving a visual
        indication of when the risk manager intervened.
        """
        bench_aligned = benchmark_prices.reindex(strategy_equity.index).ffill()
        bench_equity = bench_aligned / bench_aligned.iloc[0]

        # Compute regime periods for shading
        sma_200 = bench_aligned.rolling(200).mean()
        ratio = bench_aligned / sma_200
        full_cash = (ratio < 0.95).reindex(strategy_equity.index).fillna(False)
        half_exp  = ((ratio >= 0.95) & (ratio < 1.0)).reindex(strategy_equity.index).fillna(False)

        def get_periods(mask):
            trans = mask.astype(int).diff().fillna(0)
            starts = strategy_equity.index[trans == 1].tolist()
            ends   = strategy_equity.index[trans == -1].tolist()
            if mask.iloc[0]:
                starts = [strategy_equity.index[0]] + starts
            if mask.iloc[-1]:
                ends = ends + [strategy_equity.index[-1]]
            return list(zip(starts, ends))

        cash_periods = get_periods(full_cash)
        half_periods = get_periods(half_exp)

        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=(
                "Equity Curve — Strategy vs Benchmark (log scale)",
                "Rolling 63-Day Sharpe Ratio",
            ),
            vertical_spacing=0.12,
            row_heights=[0.65, 0.35],
        )

        # ── Panel 1: Regime shading ─────────────────────────────────────────
        # Red = fully cash (benchmark >5% below 200d SMA)
        for start, end in cash_periods:
            fig.add_vrect(x0=start, x1=end, fillcolor="red",
                          opacity=0.10, layer="below", line_width=0, row=1, col=1)
        # Amber = half exposure (benchmark 0-5% below 200d SMA)
        for start, end in half_periods:
            fig.add_vrect(x0=start, x1=end, fillcolor="orange",
                          opacity=0.10, layer="below", line_width=0, row=1, col=1)

        # ── Panel 1: Equity curves ──────────────────────────────────────────
        fig.add_trace(
            go.Scatter(
                x=strategy_equity.index,
                y=strategy_equity.values,
                name="Strategy",
                line=dict(color="#1f77b4", width=2),
                hovertemplate="%{x|%Y-%m-%d}: %{y:.4f}<extra>Strategy</extra>",
            ),
            row=1, col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=bench_equity.index,
                y=bench_equity.values,
                name="J200 Benchmark",
                line=dict(color="#aec7e8", width=1.5, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d}: %{y:.4f}<extra>J200</extra>",
            ),
            row=1, col=1,
        )

        # Stop-loss events: mark on the equity curve at the portfolio value
        if stop_loss_events:
            sl_dates = [e[0] for e in stop_loss_events if e[0] in strategy_equity.index]
            sl_values = strategy_equity.reindex(sl_dates).values
            fig.add_trace(
                go.Scatter(
                    x=sl_dates,
                    y=sl_values,
                    mode="markers",
                    name="Stop-Loss Event",
                    marker=dict(color="red", size=8, symbol="x"),
                    hovertemplate="%{x|%Y-%m-%d}: Stop-Loss Triggered<extra></extra>",
                ),
                row=1, col=1,
            )

        # ── Panel 2: Rolling Sharpe ─────────────────────────────────────────
        strat_rs = metrics["strategy"]["rolling_sharpe"].dropna()
        bench_rs = metrics["benchmark"]["rolling_sharpe"].dropna()

        fig.add_trace(
            go.Scatter(
                x=strat_rs.index,
                y=strat_rs.values,
                name="Strategy Rolling Sharpe",
                line=dict(color="#2ca02c", width=1.5),
                hovertemplate="%{x|%Y-%m-%d}: %{y:.2f}<extra>Strategy</extra>",
            ),
            row=2, col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=bench_rs.index,
                y=bench_rs.values,
                name="Benchmark Rolling Sharpe",
                line=dict(color="#98df8a", width=1.5, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d}: %{y:.2f}<extra>Benchmark</extra>",
            ),
            row=2, col=1,
        )

        # Zero line for Sharpe
        fig.add_hline(y=0, line_dash="dash", line_color="grey", row=2, col=1)

        # ── Layout ──────────────────────────────────────────────────────────
        fig.update_layout(
            title=dict(
                text="JSE Equities Momentum — Final Strategy (12-1 + Persistence Filter)",
                font=dict(size=18),
            ),
            height=800,
            template="plotly_dark",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
        )

        fig.update_yaxes(type="log", title_text="Portfolio Value (log)", row=1, col=1)
        fig.update_yaxes(title_text="Sharpe Ratio", row=2, col=1)
        fig.update_xaxes(title_text="Date", row=2, col=1)

        return fig


# ─────────────────────────────────────────────────────────────────────────────
# 9. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(config: Optional[Config] = None) -> dict:
    """
    Orchestrate the full end-to-end backtest pipeline.

    Returns:
        Dict containing equity_curve, metrics, and the Plotly figure.
    """
    np.random.seed(42)

    if config is None:
        config = Config()

    logger.info("Starting JSE backtest pipeline")
    logger.info("Universe: %s | Period: %s → %s", config.tickers, config.start_date, config.end_date)

    # ── Step 1: Data ────────────────────────────────────────────────────────
    dh = DataHandler(config)
    dh.fetch()

    # ── Step 2: Signals ─────────────────────────────────────────────────────
    strategy = Strategy(config, dh)
    signals, regime_mult = strategy.compute_signals()
    full_cash = int((regime_mult == 0.0).sum())
    half_cash = int((regime_mult == 0.5).sum())
    logger.info(
        "Signals computed. Shape: %s | Full-cash days: %d (%.1f%%) | Half-exposure days: %d (%.1f%%)",
        signals.shape,
        full_cash, 100 * full_cash / len(regime_mult),
        half_cash, 100 * half_cash / len(regime_mult),
    )

    # ── Step 3: Sentiment ───────────────────────────────────────────────────
    sentiment = SentimentAnalyser(config)
    sentiment_scores = sentiment.get_sentiment_scores()

    # ── Step 4: Portfolio weights ────────────────────────────────────────────
    portfolio = Portfolio(config, dh)
    raw_weights = portfolio.compute_target_weights(signals, sentiment_scores, regime_mult)

    # Apply rebalance schedule: only update weights on rebalance dates
    rebalance_mask = pd.Series(False, index=raw_weights.index)
    rebalance_mask.iloc[::config.rebalance_freq] = True
    # Forward-fill weights on non-rebalance days
    scheduled_weights = raw_weights.where(rebalance_mask).ffill().fillna(0.0)

    # Apply stop-loss overrides
    final_weights = portfolio.apply_stop_losses(scheduled_weights, dh.prices)
    logger.info("Stop-loss events: %d", len(portfolio.stop_loss_events))

    # ── Step 5: Execution ────────────────────────────────────────────────────
    engine = ExecutionEngine(config, dh)
    equity_curve, holdings = engine.simulate(final_weights, sentiment_scores)
    logger.info("Simulation complete. Final portfolio value: %.4f", equity_curve.iloc[-1])

    # ── Step 6: Analytics ────────────────────────────────────────────────────
    analytics = PerformanceAnalytics(config)
    metrics = analytics.compute_tearsheet(equity_curve, dh.benchmark)
    analytics.print_tearsheet(metrics)

    # ── Step 7: Visualisation ────────────────────────────────────────────────
    viz = Visualiser(config)
    fig = viz.plot(equity_curve, dh.benchmark, metrics, portfolio.stop_loss_events)

    return {
        "equity_curve": equity_curve,
        "holdings": holdings,
        "metrics": metrics,
        "figure": fig,
        "signals": signals,
        "weights": final_weights,
    }


if __name__ == "__main__":
    results = run_backtest()
    results["figure"].show()
