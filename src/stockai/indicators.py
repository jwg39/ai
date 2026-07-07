"""Technical indicators.

Everything is implemented on top of pandas/numpy so there is no dependency on
native TA libraries. Functions accept an OHLCV DataFrame (see
:mod:`stockai.data`) and return pandas Series aligned to the input index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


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
