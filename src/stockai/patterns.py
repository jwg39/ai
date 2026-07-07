"""Chart pattern and support/resistance detection.

These are heuristic detectors operating on swing pivots. As the playbook
stresses, patterns are *probabilities, not guarantees*, so each detection
carries a rough confidence in ``[0, 1]``. Detection is intentionally
conservative: it prefers to miss a pattern rather than hallucinate one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

Bias = str  # "bullish" | "bearish"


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
