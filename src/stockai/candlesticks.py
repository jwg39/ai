"""Candlestick pattern detection.

Patterns are detected on the most recent bar(s). Each detector returns a
:class:`CandleSignal` or ``None``. As the playbook notes, these are most useful
near support/resistance rather than in isolation, so the engine weights them
accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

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
