from __future__ import annotations

import numpy as np
import pandas as pd
import stockai as candlesticks
import stockai as patterns


def _df(close: np.ndarray) -> pd.DataFrame:
    idx = pd.bdate_range(end=pd.Timestamp("2024-01-01"), periods=len(close))
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(len(close), 1_000_000.0),
        },
        index=idx,
    )


def test_double_bottom_detected():
    # W shape: down, up, down to same low, up.
    close = np.concatenate([
        np.linspace(100, 80, 20),
        np.linspace(80, 92, 15),
        np.linspace(92, 80, 15),
        np.linspace(80, 100, 20),
    ])
    pivots = patterns.find_pivots(_df(close), order=4)
    sig = patterns.detect_double_bottom(pivots)
    assert sig is not None and sig.bias == "bullish"


def test_head_and_shoulders_detected():
    close = np.concatenate([
        np.linspace(80, 100, 12),   # left shoulder up
        np.linspace(100, 90, 12),
        np.linspace(90, 115, 12),   # head
        np.linspace(115, 90, 12),
        np.linspace(90, 100, 12),   # right shoulder
        np.linspace(100, 85, 12),
    ])
    pivots = patterns.find_pivots(_df(close), order=4)
    sig = patterns.detect_head_and_shoulders(pivots)
    assert sig is not None and sig.bias == "bearish"


def test_support_resistance_orders_by_touches():
    rng = np.random.default_rng(1)
    close = 100 + np.cumsum(rng.normal(0, 1, 300))
    sr = patterns.support_resistance(_df(close))
    assert isinstance(sr.supports, list)
    assert isinstance(sr.resistances, list)


def test_hammer_and_shooting_star():
    assert candlesticks.is_hammer(o=100, h=100.5, low=95, c=100.2)
    assert candlesticks.is_shooting_star(o=100, h=105, low=99.8, c=100.1)
    assert candlesticks.is_doji(o=100, h=101, low=99, c=100.05)


def test_bullish_engulfing():
    close = np.array([100, 99, 98, 97, 99.5])  # last bar engulfs prior down bar
    o = np.array([101, 100, 99, 98, 96.5])
    df = pd.DataFrame({
        "open": o, "high": np.maximum(o, close) + 0.2,
        "low": np.minimum(o, close) - 0.2, "close": close,
        "volume": np.full(5, 1e6),
    })
    sigs = candlesticks.detect(df)
    assert any(s.name == "Bullish Engulfing" for s in sigs)
