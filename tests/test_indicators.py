from __future__ import annotations

import numpy as np
import pandas as pd

from stockai import indicators


def test_sma_ema_basic():
    s = pd.Series([1, 2, 3, 4, 5], dtype=float)
    assert indicators.sma(s, 2).iloc[-1] == 4.5
    assert indicators.ema(s, 2).iloc[-1] > 0


def test_rsi_bounds():
    rng = np.random.default_rng(0)
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, 200)))
    r = indicators.rsi(close).dropna()
    assert (r >= 0).all() and (r <= 100).all()


def test_rsi_all_gains_is_high():
    close = pd.Series(np.arange(1, 60, dtype=float))
    r = indicators.rsi(close).dropna()
    assert r.iloc[-1] > 95


def test_macd_shapes(uptrend_df):
    res = indicators.macd(uptrend_df["close"])
    assert len(res.macd) == len(uptrend_df)
    assert np.isclose((res.macd - res.signal).iloc[-1], res.histogram.iloc[-1])


def test_snapshot_uptrend(uptrend_df):
    snap = indicators.snapshot(uptrend_df)
    assert snap.above_200 is True
    assert snap.sma200 is not None


def test_snapshot_downtrend(downtrend_df):
    snap = indicators.snapshot(downtrend_df)
    assert snap.above_200 is False


def test_vwap_and_atr_positive(uptrend_df):
    assert indicators.vwap(uptrend_df).iloc[-1] > 0
    assert indicators.atr(uptrend_df).dropna().iloc[-1] > 0
