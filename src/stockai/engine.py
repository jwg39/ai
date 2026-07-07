"""Scoring / prediction engine.

Combines fundamentals, technical indicators, chart patterns and candlestick
patterns into a single, transparent bias score in ``[-100, +100]`` plus a
human-readable rationale. This is deliberately a weighted rule ensemble, not a
black box: every point of the score is traceable to a contributing signal.

As the playbook repeatedly warns, these are *probabilities, not guarantees*.
The output is a lean, not a promise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import candlesticks, indicators, patterns
from .data import Fundamentals
from .fundamentals import FundamentalMetrics, analyze_fundamentals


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
    indicators: indicators.IndicatorSnapshot | None = None
    fundamentals: FundamentalMetrics | None = None
    support_resistance: patterns.SupportResistance | None = None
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

    snap = indicators.snapshot(df)
    chart = patterns.detect_all(df)
    candles = candlesticks.detect(df)
    sr = patterns.support_resistance(df)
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
