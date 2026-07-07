"""stockai: a transparent, rule-based stock analysis and signal engine.

Everything lives in this single module. It turns a well-known long-term
investing + short-term trading playbook into code:

* Fundamentals    - P/E, revenue growth, EPS, FCF, D/E, ROE scoring.
* Indicators      - moving averages, RSI, MACD, VWAP, ATR, volume.
* Chart patterns  - cup&handle, triangles, flags, double top/bottom, H&S, S/R.
* Candlesticks    - hammer, engulfing, morning/evening star, shooting star, doji.
* Strategy        - DCA, diversification, risk-managed position sizing.
* Engine          - combines everything into an explainable bias prediction.
* CLI             - `stockai analyze` / `stockai size`.

Nothing here is investment advice; outputs are probabilities, not guarantees.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__version__ = "0.1.0"

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


# ==========================================================================
# data
# ==========================================================================

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass
class Fundamentals:
    """Raw fundamental inputs for a company.

    All fields are optional; metrics that depend on missing inputs are simply
    reported as ``None`` rather than raising.
    """

    ticker: str
    price: float | None = None
    eps: float | None = None
    pe_ratio: float | None = None
    revenue: float | None = None
    revenue_prev: float | None = None
    free_cash_flow: float | None = None
    total_debt: float | None = None
    total_equity: float | None = None
    net_income: float | None = None
    dividend_per_share: float | None = None
    shares_outstanding: float | None = None
    extra: dict[str, float] = field(default_factory=dict)


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a validated, lower-cased OHLCV frame sorted by ascending date."""
    if df is None or len(df) == 0:
        raise ValueError("price history is empty")

    frame = df.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]

    missing = [c for c in OHLCV_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"price history missing required columns: {missing}")

    frame = frame[list(OHLCV_COLUMNS)].astype(float)

    if isinstance(frame.index, pd.DatetimeIndex):
        frame = frame.sort_index()
    frame = frame.dropna(subset=["close"])
    if len(frame) == 0:
        raise ValueError("price history has no usable rows after cleaning")
    return frame


def from_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a user-supplied OHLCV DataFrame."""
    return _normalize_ohlcv(df)


def load_prices(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Load OHLCV price history for ``ticker`` using yfinance.

    Raises ``ImportError`` if the optional ``data`` extra is not installed.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            "yfinance is required for live data. Install with: pip install 'stockai[data]'"
        ) from exc

    raw = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return _normalize_ohlcv(raw)


def load_fundamentals(ticker: str) -> Fundamentals:
    """Load fundamentals for ``ticker`` using yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            "yfinance is required for live data. Install with: pip install 'stockai[data]'"
        ) from exc

    tk = yf.Ticker(ticker)
    info = tk.info or {}

    def g(*keys: str) -> float | None:
        for key in keys:
            val = info.get(key)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                return float(val)
        return None

    revenue = g("totalRevenue")
    growth = g("revenueGrowth")
    revenue_prev = revenue / (1 + growth) if revenue is not None and growth is not None else None

    return Fundamentals(
        ticker=ticker.upper(),
        price=g("currentPrice", "regularMarketPrice"),
        eps=g("trailingEps"),
        pe_ratio=g("trailingPE"),
        revenue=revenue,
        revenue_prev=revenue_prev,
        free_cash_flow=g("freeCashflow"),
        total_debt=g("totalDebt"),
        total_equity=g("totalStockholderEquity", "bookValue"),
        net_income=g("netIncomeToCommon"),
        dividend_per_share=g("dividendRate"),
        shares_outstanding=g("sharesOutstanding"),
    )


def synthetic_prices(
    days: int = 400,
    start_price: float = 100.0,
    drift: float = 0.0004,
    volatility: float = 0.015,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Generate a deterministic synthetic OHLCV series for demos and tests."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, volatility, size=days)
    close = start_price * np.exp(np.cumsum(returns))

    intraday = np.abs(rng.normal(0, volatility, size=days)) * close
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum(open_, close) + intraday
    low = np.minimum(open_, close) - intraday
    volume = rng.integers(1_000_000, 5_000_000, size=days).astype(float)

    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return _normalize_ohlcv(
        pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=idx,
        )
    )


# ==========================================================================
# fundamentals
# ==========================================================================

@dataclass
class FundamentalMetrics:
    pe_ratio: float | None
    revenue_growth: float | None
    eps: float | None
    free_cash_flow: float | None
    debt_to_equity: float | None
    return_on_equity: float | None
    quality_score: float
    notes: list[str]


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))


def score_pe(pe: float | None) -> float | None:
    """Reward reasonable valuations. Negative or absurd P/E scores poorly."""
    if pe is None:
        return None
    if pe <= 0:
        return 10.0  # unprofitable / negative earnings
    if pe <= 15:
        return 90.0
    if pe <= 25:
        return 75.0
    if pe <= 35:
        return 55.0
    if pe <= 50:
        return 35.0
    return 15.0


def score_revenue_growth(growth: float | None) -> float | None:
    """``growth`` is a fraction (0.1 == 10%)."""
    if growth is None:
        return None
    return _clamp(50 + growth * 250)


def score_eps(eps: float | None) -> float | None:
    if eps is None:
        return None
    if eps <= 0:
        return 15.0
    return _clamp(50 + eps * 5)


def score_fcf(fcf: float | None) -> float | None:
    if fcf is None:
        return None
    return 80.0 if fcf > 0 else 20.0


def score_debt_to_equity(de: float | None) -> float | None:
    if de is None:
        return None
    if de < 0:
        return 30.0  # negative equity is a red flag
    if de <= 0.5:
        return 90.0
    if de <= 1.0:
        return 70.0
    if de <= 2.0:
        return 45.0
    return 20.0


def score_roe(roe: float | None) -> float | None:
    """``roe`` is a fraction (0.15 == 15%)."""
    if roe is None:
        return None
    return _clamp(50 + roe * 200)


def compute_debt_to_equity(f: Fundamentals) -> float | None:
    if f.total_debt is None or f.total_equity is None or f.total_equity == 0:
        return None
    return f.total_debt / f.total_equity


def compute_return_on_equity(f: Fundamentals) -> float | None:
    if f.net_income is None or f.total_equity is None or f.total_equity == 0:
        return None
    return f.net_income / f.total_equity


def compute_revenue_growth(f: Fundamentals) -> float | None:
    if f.revenue is None or f.revenue_prev is None or f.revenue_prev == 0:
        return None
    return (f.revenue - f.revenue_prev) / f.revenue_prev


def analyze_fundamentals(f: Fundamentals) -> FundamentalMetrics:
    de = compute_debt_to_equity(f)
    roe = compute_return_on_equity(f)
    growth = compute_revenue_growth(f)

    scores = {
        "P/E": score_pe(f.pe_ratio),
        "revenue growth": score_revenue_growth(growth),
        "EPS": score_eps(f.eps),
        "free cash flow": score_fcf(f.free_cash_flow),
        "debt/equity": score_debt_to_equity(de),
        "ROE": score_roe(roe),
    }

    present = {k: v for k, v in scores.items() if v is not None}
    quality = sum(present.values()) / len(present) if present else 50.0

    notes: list[str] = []
    if f.pe_ratio is not None and f.pe_ratio > 35:
        notes.append("Elevated P/E: priced for high growth expectations.")
    if de is not None and de > 2.0:
        notes.append("High debt-to-equity: balance-sheet risk.")
    if f.free_cash_flow is not None and f.free_cash_flow <= 0:
        notes.append("Negative free cash flow.")
    if growth is not None and growth < 0:
        notes.append("Revenue is contracting year over year.")
    if not present:
        notes.append("No fundamental inputs supplied; quality score defaulted to neutral.")

    return FundamentalMetrics(
        pe_ratio=f.pe_ratio,
        revenue_growth=growth,
        eps=f.eps,
        free_cash_flow=f.free_cash_flow,
        debt_to_equity=de,
        return_on_equity=roe,
        quality_score=round(quality, 1),
        notes=notes,
    )


# ==========================================================================
# indicators
# ==========================================================================

def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, window: int) -> pd.Series:
    return series.ewm(span=window, adjust=False).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100 - (100 / (1 + rs))
    # When there are no losses RSI is 100; when no gains it is 0.
    out = out.where(avg_loss != 0, 100.0)
    out = out.where(avg_gain != 0, out.where(avg_loss == 0, 0.0))
    return out


@dataclass
class MACDResult:
    macd: pd.Series
    signal: pd.Series
    histogram: pd.Series


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> MACDResult:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return MACDResult(macd=macd_line, signal=signal_line, histogram=macd_line - signal_line)


def vwap(df: pd.DataFrame) -> pd.Series:
    """Cumulative volume-weighted average price.

    For intraday data this should be computed per session; for daily data it is
    a rolling cumulative anchor from the start of the series.
    """
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    cum_vol = df["volume"].cumsum().replace(0.0, np.nan)
    return (typical * df["volume"]).cumsum() / cum_vol


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average True Range (Wilder)."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return true_range.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def volume_ratio(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Current volume relative to its rolling average (1.0 == average)."""
    avg = df["volume"].rolling(window=window, min_periods=1).mean()
    return df["volume"] / avg.replace(0.0, np.nan)


@dataclass
class IndicatorSnapshot:
    """Latest values of each indicator, plus derived boolean signals."""

    close: float
    sma20: float | None
    sma50: float | None
    sma200: float | None
    rsi: float | None
    macd: float | None
    macd_signal: float | None
    macd_hist: float | None
    vwap: float | None
    volume_ratio: float | None
    atr: float | None
    golden_cross: bool
    death_cross: bool
    above_200: bool
    overbought: bool
    oversold: bool
    macd_bullish: bool


def _last(series: pd.Series) -> float | None:
    if len(series) == 0:
        return None
    val = series.iloc[-1]
    return None if pd.isna(val) else float(val)


def _crossed_up(fast: pd.Series, slow: pd.Series) -> bool:
    valid = fast.notna() & slow.notna()
    fast, slow = fast[valid], slow[valid]
    if len(fast) < 2:
        return False
    return fast.iloc[-2] <= slow.iloc[-2] and fast.iloc[-1] > slow.iloc[-1]


def _crossed_down(fast: pd.Series, slow: pd.Series) -> bool:
    valid = fast.notna() & slow.notna()
    fast, slow = fast[valid], slow[valid]
    if len(fast) < 2:
        return False
    return fast.iloc[-2] >= slow.iloc[-2] and fast.iloc[-1] < slow.iloc[-1]


def snapshot(df: pd.DataFrame) -> IndicatorSnapshot:
    """Compute a single-point summary of indicators at the latest bar."""
    close = df["close"]
    s20, s50, s200 = sma(close, 20), sma(close, 50), sma(close, 200)
    rsi_series = rsi(close)
    macd_res = macd(close)
    vwap_series = vwap(df)
    vol_series = volume_ratio(df)
    atr_series = atr(df)

    last_close = float(close.iloc[-1])
    last_200 = _last(s200)
    last_rsi = _last(rsi_series)
    last_hist = _last(macd_res.histogram)

    return IndicatorSnapshot(
        close=last_close,
        sma20=_last(s20),
        sma50=_last(s50),
        sma200=last_200,
        rsi=last_rsi,
        macd=_last(macd_res.macd),
        macd_signal=_last(macd_res.signal),
        macd_hist=last_hist,
        vwap=_last(vwap_series),
        volume_ratio=_last(vol_series),
        atr=_last(atr_series),
        golden_cross=_crossed_up(s50, s200),
        death_cross=_crossed_down(s50, s200),
        above_200=last_200 is not None and last_close > last_200,
        overbought=last_rsi is not None and last_rsi > 70,
        oversold=last_rsi is not None and last_rsi < 30,
        macd_bullish=last_hist is not None and last_hist > 0,
    )


# ==========================================================================
# candlesticks
# ==========================================================================

Bias = str  # "bullish" | "bearish" | "neutral"


@dataclass
class CandleSignal:
    name: str
    bias: Bias
    index: int  # positional index into the frame where it was detected


def _body(o: float, c: float) -> float:
    return abs(c - o)


def _range(h: float, low: float) -> float:
    return max(h - low, 1e-9)


def is_doji(o: float, h: float, low: float, c: float, threshold: float = 0.1) -> bool:
    return _body(o, c) <= threshold * _range(h, low)


def is_hammer(o: float, h: float, low: float, c: float) -> bool:
    body = _body(o, c)
    lower_wick = min(o, c) - low
    upper_wick = h - max(o, c)
    rng = _range(h, low)
    return body <= 0.35 * rng and lower_wick >= 2 * body and upper_wick <= 0.25 * rng


def is_shooting_star(o: float, h: float, low: float, c: float) -> bool:
    body = _body(o, c)
    lower_wick = min(o, c) - low
    upper_wick = h - max(o, c)
    rng = _range(h, low)
    return body <= 0.35 * rng and upper_wick >= 2 * body and lower_wick <= 0.25 * rng


def detect(df: pd.DataFrame) -> list[CandleSignal]:
    """Return candlestick signals found in the last few bars."""
    n = len(df)
    signals: list[CandleSignal] = []
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)

    if n == 0:
        return signals

    i = n - 1  # most recent bar

    # Single-bar patterns on the latest candle.
    if is_doji(o[i], h[i], low[i], c[i]):
        signals.append(CandleSignal("Doji", "neutral", i))
    if is_hammer(o[i], h[i], low[i], c[i]):
        signals.append(CandleSignal("Hammer", "bullish", i))
    if is_shooting_star(o[i], h[i], low[i], c[i]):
        signals.append(CandleSignal("Shooting Star", "bearish", i))

    # Two-bar engulfing patterns.
    if n >= 2:
        prev, cur = i - 1, i
        prev_bull = c[prev] > o[prev]
        cur_bull = c[cur] > o[cur]
        if cur_bull and not prev_bull and c[cur] >= o[prev] and o[cur] <= c[prev]:
            signals.append(CandleSignal("Bullish Engulfing", "bullish", cur))
        if not cur_bull and prev_bull and o[cur] >= c[prev] and c[cur] <= o[prev]:
            signals.append(CandleSignal("Bearish Engulfing", "bearish", cur))

    # Three-bar star patterns.
    if n >= 3:
        a, b, d = i - 2, i - 1, i
        small_middle = _body(o[b], c[b]) <= 0.5 * _body(o[a], c[a]) + 1e-9
        # Morning Star: down, small body, strong up closing above midpoint of bar A.
        if (
            c[a] < o[a]
            and small_middle
            and c[d] > o[d]
            and c[d] > (o[a] + c[a]) / 2
        ):
            signals.append(CandleSignal("Morning Star", "bullish", d))
        # Evening Star: up, small body, strong down closing below midpoint of bar A.
        if (
            c[a] > o[a]
            and small_middle
            and c[d] < o[d]
            and c[d] < (o[a] + c[a]) / 2
        ):
            signals.append(CandleSignal("Evening Star", "bearish", d))

    return signals


# ==========================================================================
# patterns
# ==========================================================================


@dataclass
class Pivot:
    index: int
    price: float
    kind: str  # "high" | "low"


@dataclass
class PatternSignal:
    name: str
    bias: Bias
    confidence: float
    detail: str = ""


@dataclass
class SupportResistance:
    supports: list[float] = field(default_factory=list)
    resistances: list[float] = field(default_factory=list)


def find_pivots(df: pd.DataFrame, order: int = 5) -> list[Pivot]:
    """Locate swing highs/lows where a bar is the extreme within +/- ``order``."""
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    n = len(df)
    pivots: list[Pivot] = []
    for i in range(order, n - order):
        window_high = highs[i - order : i + order + 1]
        window_low = lows[i - order : i + order + 1]
        if highs[i] == window_high.max() and (window_high.argmax() == order):
            pivots.append(Pivot(i, highs[i], "high"))
        elif lows[i] == window_low.min() and (window_low.argmin() == order):
            pivots.append(Pivot(i, lows[i], "low"))
    return pivots


def support_resistance(
    df: pd.DataFrame, order: int = 5, tolerance: float = 0.02
) -> SupportResistance:
    """Cluster swing pivots into support and resistance levels.

    A level's significance grows with the number of touches, so clusters are
    ordered by touch count (repeated bounces make a level more meaningful).
    """
    pivots = find_pivots(df, order=order)
    lows = [p.price for p in pivots if p.kind == "low"]
    highs = [p.price for p in pivots if p.kind == "high"]

    def cluster(prices: list[float]) -> list[float]:
        if not prices:
            return []
        prices = sorted(prices)
        clusters: list[list[float]] = [[prices[0]]]
        for price in prices[1:]:
            if abs(price - clusters[-1][-1]) <= tolerance * clusters[-1][-1]:
                clusters[-1].append(price)
            else:
                clusters.append([price])
        # Rank by number of touches, then return the cluster centroids.
        clusters.sort(key=len, reverse=True)
        return [round(float(np.mean(c)), 4) for c in clusters]

    return SupportResistance(supports=cluster(lows), resistances=cluster(highs))


def detect_double_top(pivots: list[Pivot], tol: float = 0.03) -> PatternSignal | None:
    highs = [p for p in pivots if p.kind == "high"]
    if len(highs) < 2:
        return None
    a, b = highs[-2], highs[-1]
    if abs(a.price - b.price) <= tol * a.price and b.index - a.index >= 5:
        return PatternSignal(
            "Double Top", "bearish", 0.6, "Two failed attempts to break higher."
        )
    return None


def detect_double_bottom(pivots: list[Pivot], tol: float = 0.03) -> PatternSignal | None:
    lows = [p for p in pivots if p.kind == "low"]
    if len(lows) < 2:
        return None
    a, b = lows[-2], lows[-1]
    if abs(a.price - b.price) <= tol * a.price and b.index - a.index >= 5:
        return PatternSignal(
            "Double Bottom", "bullish", 0.6, "Tested the same low twice before reversing."
        )
    return None


def detect_head_and_shoulders(pivots: list[Pivot], tol: float = 0.03) -> PatternSignal | None:
    highs = [p for p in pivots if p.kind == "high"]
    if len(highs) < 3:
        return None
    left, head, right = highs[-3], highs[-2], highs[-1]
    if (
        head.price > left.price
        and head.price > right.price
        and abs(left.price - right.price) <= tol * head.price
    ):
        return PatternSignal(
            "Head and Shoulders",
            "bearish",
            0.55,
            "Higher middle peak between two similar shoulders.",
        )
    return None


def _fit_slope(points: list[Pivot]) -> float:
    if len(points) < 2:
        return 0.0
    x = np.array([p.index for p in points], dtype=float)
    y = np.array([p.price for p in points], dtype=float)
    slope = np.polyfit(x, y, 1)[0]
    return float(slope)


def _is_flat(points: list[Pivot], tol: float = 0.02) -> bool:
    if len(points) < 2:
        return False
    prices = np.array([p.price for p in points], dtype=float)
    return float(prices.std() / prices.mean()) <= tol


def detect_ascending_triangle(pivots: list[Pivot]) -> PatternSignal | None:
    highs = [p for p in pivots if p.kind == "high"][-3:]
    lows = [p for p in pivots if p.kind == "low"][-3:]
    if len(highs) >= 2 and len(lows) >= 2 and _is_flat(highs) and _fit_slope(lows) > 0:
        return PatternSignal(
            "Ascending Triangle",
            "bullish",
            0.55,
            "Flat resistance with rising lows; often breaks up.",
        )
    return None


def detect_descending_triangle(pivots: list[Pivot]) -> PatternSignal | None:
    highs = [p for p in pivots if p.kind == "high"][-3:]
    lows = [p for p in pivots if p.kind == "low"][-3:]
    if len(highs) >= 2 and len(lows) >= 2 and _is_flat(lows) and _fit_slope(highs) < 0:
        return PatternSignal(
            "Descending Triangle",
            "bearish",
            0.55,
            "Flat support with lower highs; often breaks down.",
        )
    return None


def detect_bull_flag(df: pd.DataFrame, pivots: list[Pivot]) -> PatternSignal | None:
    """Sharp advance (pole) followed by a shallow downward drift (flag)."""
    close = df["close"].to_numpy(dtype=float)
    n = len(close)
    if n < 30:
        return None
    pole_start, pole_end = n - 30, n - 10
    pole_gain = (close[pole_end] - close[pole_start]) / close[pole_start]
    flag = close[pole_end:]
    flag_slope = _fit_slope(
        [Pivot(i, float(v), "low") for i, v in enumerate(flag)]
    )
    flag_pullback = (flag.max() - flag[-1]) / flag.max()
    if pole_gain > 0.12 and flag_slope < 0 and flag_pullback < 0.5 * pole_gain + 0.05:
        return PatternSignal(
            "Bull Flag",
            "bullish",
            0.5,
            "Sharp rally then shallow consolidation; continuation setup.",
        )
    return None


def detect_cup_and_handle(df: pd.DataFrame) -> PatternSignal | None:
    """Rounded bottom followed by a small pullback (handle) near prior highs."""
    close = df["close"].to_numpy(dtype=float)
    n = len(close)
    if n < 60:
        return None
    window = close[-60:]
    left_rim = window[:10].max()
    right_rim = window[-15:-5].max()
    cup_bottom = window[10:-15].min() if n >= 60 else window.min()
    handle = window[-10:]
    handle_pullback = (handle.max() - handle.min()) / handle.max()

    rims_similar = abs(left_rim - right_rim) <= 0.05 * left_rim
    deep_enough = (min(left_rim, right_rim) - cup_bottom) / min(left_rim, right_rim) >= 0.1
    shallow_handle = handle_pullback <= 0.15
    if rims_similar and deep_enough and shallow_handle:
        return PatternSignal(
            "Cup and Handle",
            "bullish",
            0.5,
            "Rounded base with a shallow handle; continuation setup.",
        )
    return None


def detect_all(df: pd.DataFrame, order: int = 5) -> list[PatternSignal]:
    """Run every chart-pattern detector and return the ones that fire."""
    pivots = find_pivots(df, order=order)
    candidates = [
        detect_double_top(pivots),
        detect_double_bottom(pivots),
        detect_head_and_shoulders(pivots),
        detect_ascending_triangle(pivots),
        detect_descending_triangle(pivots),
        detect_bull_flag(df, pivots),
        detect_cup_and_handle(df),
    ]
    return [c for c in candidates if c is not None]


# ==========================================================================
# strategy
# ==========================================================================

# --------------------------------------------------------------------------- #
# Long-term investing
# --------------------------------------------------------------------------- #
@dataclass
class DCAResult:
    contributions: float
    shares: float
    final_value: float
    avg_cost: float
    total_return_pct: float


def dollar_cost_average(
    prices: list[float],
    contribution: float,
    reinvest_dividends: bool = False,
    dividend_yield_annual: float = 0.0,
    periods_per_year: int = 12,
) -> DCAResult:
    """Simulate investing a fixed ``contribution`` each period.

    Optionally reinvests dividends (a simple per-period yield applied to the
    running share count), mirroring the "reinvest dividends when possible"
    principle.
    """
    if contribution <= 0:
        raise ValueError("contribution must be positive")
    if not prices:
        raise ValueError("prices must be non-empty")

    shares = 0.0
    invested = 0.0
    per_period_div = dividend_yield_annual / periods_per_year

    for price in prices:
        if price <= 0:
            raise ValueError("prices must be positive")
        shares += contribution / price
        invested += contribution
        if reinvest_dividends and per_period_div > 0:
            dividend_cash = shares * price * per_period_div
            shares += dividend_cash / price  # buy more shares with the dividend

    final_price = prices[-1]
    final_value = shares * final_price
    avg_cost = invested / shares if shares else 0.0
    total_return = (final_value - invested) / invested * 100 if invested else 0.0
    return DCAResult(
        contributions=round(invested, 2),
        shares=round(shares, 6),
        final_value=round(final_value, 2),
        avg_cost=round(avg_cost, 4),
        total_return_pct=round(total_return, 2),
    )


@dataclass
class DiversificationCheck:
    ok: bool
    max_weight: float
    warnings: list[str]


def check_diversification(
    weights: dict[str, float], max_single: float = 0.2
) -> DiversificationCheck:
    """Flag portfolios that bet too much on a single position.

    ``weights`` maps ticker -> portfolio weight (fractions summing to ~1).
    """
    warnings: list[str] = []
    total = sum(weights.values())
    if abs(total - 1.0) > 0.02:
        warnings.append(f"Weights sum to {total:.2f}, not 1.0.")
    max_weight = max(weights.values()) if weights else 0.0
    for ticker, w in weights.items():
        if w > max_single:
            warnings.append(f"{ticker} is {w:.0%} of the portfolio (> {max_single:.0%} guideline).")
    if len(weights) < 5:
        warnings.append(
            "Fewer than 5 holdings; consider broader diversification (e.g. an index fund)."
        )
    return DiversificationCheck(ok=not warnings, max_weight=max_weight, warnings=warnings)


# --------------------------------------------------------------------------- #
# Short-term trading risk management
# --------------------------------------------------------------------------- #
@dataclass
class PositionPlan:
    shares: int
    entry: float
    stop: float
    target: float
    risk_amount: float
    risk_per_share: float
    reward_to_risk: float
    warnings: list[str]


def plan_position(
    account_size: float,
    entry: float,
    stop: float,
    risk_pct: float = 0.01,
    reward_to_risk: float = 2.0,
) -> PositionPlan:
    """Size a trade so that hitting the stop loses at most ``risk_pct`` of the account.

    ``risk_pct`` defaults to 1% and is clamped to the playbook's 1-2% band.
    A take-profit target is derived from ``reward_to_risk`` (default 2:1) so the
    plan lets winners run relative to losers.
    """
    if account_size <= 0 or entry <= 0:
        raise ValueError("account_size and entry must be positive")

    warnings: list[str] = []
    if not 0 < risk_pct <= 0.02:
        warnings.append("risk_pct outside the 1-2% guideline; clamping to 2%.")
        risk_pct = min(max(risk_pct, 0.0001), 0.02)

    long = stop < entry
    risk_per_share = abs(entry - stop)
    if risk_per_share == 0:
        raise ValueError("stop must differ from entry")

    risk_amount = account_size * risk_pct
    shares = int(risk_amount // risk_per_share)
    if shares == 0:
        warnings.append("Risk budget too small for even one share at this stop distance.")

    if long:
        target = entry + reward_to_risk * risk_per_share
    else:
        target = entry - reward_to_risk * risk_per_share

    return PositionPlan(
        shares=shares,
        entry=round(entry, 4),
        stop=round(stop, 4),
        target=round(target, 4),
        risk_amount=round(risk_amount, 2),
        risk_per_share=round(risk_per_share, 4),
        reward_to_risk=reward_to_risk,
        warnings=warnings,
    )


# ==========================================================================
# engine
# ==========================================================================

@dataclass
class Contribution:
    source: str
    signal: str
    points: float


@dataclass
class Prediction:
    ticker: str
    horizon: str
    score: float  # -100 (bearish) .. +100 (bullish)
    label: str
    confidence: float  # 0..1
    contributions: list[Contribution] = field(default_factory=list)
    indicators: IndicatorSnapshot | None = None
    fundamentals: FundamentalMetrics | None = None
    support_resistance: SupportResistance | None = None
    notes: list[str] = field(default_factory=list)


def _label(score: float) -> str:
    if score >= 50:
        return "Strong Bullish"
    if score >= 15:
        return "Bullish"
    if score > -15:
        return "Neutral"
    if score > -50:
        return "Bearish"
    return "Strong Bearish"


# Weights per horizon. Long-term leans on fundamentals; short-term leans on
# technicals and patterns.
_WEIGHTS = {
    "long": {
        "fundamental": 0.55, "trend": 0.25, "momentum": 0.10, "pattern": 0.05, "candle": 0.05,
    },
    "short": {
        "fundamental": 0.05, "trend": 0.25, "momentum": 0.30, "pattern": 0.25, "candle": 0.15,
    },
}


def _near_level(price: float, levels: list[float], tol: float = 0.03) -> bool:
    return any(abs(price - lvl) <= tol * lvl for lvl in levels)


def predict(
    df: pd.DataFrame,
    fundamentals: Fundamentals | None = None,
    horizon: str = "long",
    ticker: str = "?",
) -> Prediction:
    """Produce a combined bias prediction for ``df`` (and optional fundamentals)."""
    if horizon not in _WEIGHTS:
        raise ValueError("horizon must be 'long' or 'short'")
    weights = _WEIGHTS[horizon]

    snap = snapshot(df)
    chart = detect_all(df)
    candles = detect(df)
    sr = support_resistance(df)
    fund_metrics = analyze_fundamentals(fundamentals) if fundamentals is not None else None

    contributions: list[Contribution] = []
    notes: list[str] = []

    # --- Trend component (moving averages) -------------------------------- #
    trend = 0.0
    if snap.above_200:
        trend += 60
        contributions.append(
            Contribution("trend", "Price above 200-day MA (long-term uptrend)", 60)
        )
    elif snap.sma200 is not None:
        trend -= 60
        contributions.append(
            Contribution("trend", "Price below 200-day MA (long-term downtrend)", -60)
        )
    if snap.golden_cross:
        trend += 40
        contributions.append(
            Contribution("trend", "Golden cross (50-day crossed above 200-day)", 40)
        )
    if snap.death_cross:
        trend -= 40
        contributions.append(
            Contribution("trend", "Death cross (50-day crossed below 200-day)", -40)
        )
    if snap.sma50 is not None and snap.sma20 is not None:
        if snap.sma20 > snap.sma50:
            trend += 20
        else:
            trend -= 20
    trend = max(-100, min(100, trend))

    # --- Momentum component (RSI + MACD) ---------------------------------- #
    momentum = 0.0
    if snap.macd_bullish:
        momentum += 40
        contributions.append(Contribution("momentum", "MACD histogram positive", 40))
    elif snap.macd_hist is not None:
        momentum -= 40
        contributions.append(Contribution("momentum", "MACD histogram negative", -40))
    if snap.rsi is not None:
        if snap.overbought:
            momentum -= 30
            contributions.append(Contribution("momentum", f"RSI {snap.rsi:.0f} overbought", -30))
        elif snap.oversold:
            momentum += 30
            contributions.append(Contribution("momentum", f"RSI {snap.rsi:.0f} oversold", 30))
        else:
            momentum += (snap.rsi - 50) * 1.0
    momentum = max(-100, min(100, momentum))

    # --- Chart pattern component ------------------------------------------ #
    pattern_score = 0.0
    for p in chart:
        pts = 100 * p.confidence * (1 if p.bias == "bullish" else -1)
        pattern_score += pts
        contributions.append(Contribution("pattern", f"{p.name} ({p.bias})", round(pts, 1)))
    pattern_score = max(-100, min(100, pattern_score))

    # --- Candlestick component (weighted more near S/R) ------------------- #
    candle_score = 0.0
    near_sr = _near_level(snap.close, sr.supports + sr.resistances)
    for cs in candles:
        base = {"bullish": 40.0, "bearish": -40.0, "neutral": 0.0}[cs.bias]
        if near_sr:
            base *= 1.5  # more meaningful near support/resistance
        candle_score += base
        loc = " near S/R" if near_sr else ""
        contributions.append(Contribution("candle", f"{cs.name} ({cs.bias}){loc}", round(base, 1)))
    candle_score = max(-100, min(100, candle_score))

    # --- Fundamental component -------------------------------------------- #
    fundamental_score = 0.0
    if fund_metrics is not None:
        fundamental_score = (fund_metrics.quality_score - 50) * 2  # map 0..100 -> -100..100
        contributions.append(
            Contribution("fundamental", f"Quality score {fund_metrics.quality_score:.0f}/100",
                         round(fundamental_score, 1))
        )
        notes.extend(fund_metrics.notes)
    elif horizon == "long":
        notes.append("No fundamentals supplied; long-term score relies on price action only.")

    components = {
        "fundamental": fundamental_score,
        "trend": trend,
        "momentum": momentum,
        "pattern": pattern_score,
        "candle": candle_score,
    }
    score = sum(weights[k] * components[k] for k in weights)
    score = round(max(-100, min(100, score)), 1)

    # Confidence grows with the amount of corroborating data available.
    have = sum(
        [
            fund_metrics is not None,
            snap.sma200 is not None,
            snap.rsi is not None,
            bool(chart),
            len(df) >= 200,
        ]
    )
    confidence = round(min(1.0, 0.3 + 0.14 * have), 2)

    return Prediction(
        ticker=ticker,
        horizon=horizon,
        score=score,
        label=_label(score),
        confidence=confidence,
        contributions=contributions,
        indicators=snap,
        fundamentals=fund_metrics,
        support_resistance=sr,
        notes=notes,
    )


# ==========================================================================
# cli
# ==========================================================================

def _fmt(value: float | None, spec: str = ".2f") -> str:
    return "n/a" if value is None else format(value, spec)


def _print_prediction(p: Prediction) -> None:
    snap = p.indicators
    print(f"\n=== {p.ticker} | {p.horizon}-term outlook ===")
    print(f"Score: {p.score:+.1f}/100  ->  {p.label}   (confidence {p.confidence:.0%})")

    if snap is not None:
        print("\nIndicators (latest bar):")
        print(f"  close={_fmt(snap.close)}  SMA20={_fmt(snap.sma20)}  "
              f"SMA50={_fmt(snap.sma50)}  SMA200={_fmt(snap.sma200)}")
        print(f"  RSI={_fmt(snap.rsi, '.1f')}  MACD_hist={_fmt(snap.macd_hist, '.3f')}  "
              f"VWAP={_fmt(snap.vwap)}  vol_ratio={_fmt(snap.volume_ratio)}")

    if p.fundamentals is not None:
        f = p.fundamentals
        growth = _fmt(f.revenue_growth, ".1%") if f.revenue_growth is not None else "n/a"
        roe = _fmt(f.return_on_equity, ".1%") if f.return_on_equity is not None else "n/a"
        print("\nFundamentals:")
        print(f"  quality={f.quality_score:.0f}/100  P/E={_fmt(f.pe_ratio)}  "
              f"rev_growth={growth}  D/E={_fmt(f.debt_to_equity)}  ROE={roe}")

    if p.support_resistance is not None:
        sr = p.support_resistance
        print("\nSupport/Resistance:")
        print(f"  supports={sr.supports[:3]}")
        print(f"  resistances={sr.resistances[:3]}")

    if p.contributions:
        print("\nWhy (top signals):")
        top = sorted(p.contributions, key=lambda c: abs(c.points), reverse=True)[:8]
        for c in top:
            print(f"  [{c.source:>11}] {c.points:+6.1f}  {c.signal}")

    if p.notes:
        print("\nNotes:")
        for n in p.notes:
            print(f"  - {n}")
    print("\n(Probabilities, not guarantees. Not investment advice.)\n")


def _cmd_analyze(args: argparse.Namespace) -> int:
    if args.demo or not args.ticker:
        df = synthetic_prices(days=args.days, drift=0.0006 if args.horizon == "long" else 0.0)
        fundamentals = Fundamentals(
            ticker="DEMO", pe_ratio=22, eps=6.5, revenue=1200, revenue_prev=1000,
            free_cash_flow=180, total_debt=300, total_equity=600, net_income=120,
        )
        ticker = args.ticker or "DEMO"
    else:
        try:
            df = load_prices(args.ticker, period=args.period)
            fundamentals = load_fundamentals(args.ticker)
        except ImportError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        ticker = args.ticker.upper()

    pred = predict(df, fundamentals=fundamentals, horizon=args.horizon, ticker=ticker)
    _print_prediction(pred)
    return 0


def _cmd_size(args: argparse.Namespace) -> int:
    plan = plan_position(
        account_size=args.account,
        entry=args.entry,
        stop=args.stop,
        risk_pct=args.risk,
        reward_to_risk=args.rr,
    )
    print(f"\nPosition plan (risking {args.risk:.1%} of ${args.account:,.0f}):")
    print(f"  shares={plan.shares}  entry={plan.entry}  stop={plan.stop}  target={plan.target}")
    print(f"  risk=${plan.risk_amount:,.2f}  risk/share={plan.risk_per_share}  "
          f"R:R={plan.reward_to_risk}")
    for w in plan.warnings:
        print(f"  ! {w}")
    print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stockai", description="Rule-based stock analysis engine."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="Analyze a ticker and produce a bias prediction.")
    a.add_argument("ticker", nargs="?", help="Ticker symbol (omit with --demo).")
    a.add_argument("--horizon", choices=["long", "short"], default="long")
    a.add_argument("--period", default="2y", help="History period for live data (e.g. 1y, 2y, 5y).")
    a.add_argument("--days", type=int, default=400, help="Bars for --demo synthetic series.")
    a.add_argument("--demo", action="store_true", help="Use built-in synthetic data (no network).")
    a.set_defaults(func=_cmd_analyze)

    s = sub.add_parser("size", help="Compute a risk-managed position size.")
    s.add_argument("--account", type=float, required=True)
    s.add_argument("--entry", type=float, required=True)
    s.add_argument("--stop", type=float, required=True)
    s.add_argument(
        "--risk", type=float, default=0.01, help="Fraction of account to risk (0.01 = 1%%)."
    )
    s.add_argument("--rr", type=float, default=2.0, help="Reward-to-risk ratio for the target.")
    s.set_defaults(func=_cmd_size)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
