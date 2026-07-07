from __future__ import annotations

import pytest

from stockai import cli
from stockai.data import Fundamentals, synthetic_prices
from stockai.engine import predict


def test_predict_uptrend_is_bullish(uptrend_df):
    pred = predict(uptrend_df, horizon="short", ticker="UP")
    assert pred.score > 0
    assert "Bull" in pred.label or pred.label == "Neutral"
    assert pred.indicators is not None
    assert pred.contributions


def test_predict_downtrend_is_bearish(downtrend_df):
    pred = predict(downtrend_df, horizon="short", ticker="DOWN")
    assert pred.score < 0


def test_predict_long_horizon_uses_fundamentals(uptrend_df):
    strong = Fundamentals(
        ticker="Q", pe_ratio=14, eps=8, revenue=1300, revenue_prev=1000,
        free_cash_flow=300, total_debt=200, total_equity=1000, net_income=250,
    )
    weak = Fundamentals(
        ticker="W", pe_ratio=80, eps=-2, revenue=800, revenue_prev=1000,
        free_cash_flow=-50, total_debt=3000, total_equity=500, net_income=-100,
    )
    hi = predict(uptrend_df, fundamentals=strong, horizon="long", ticker="Q")
    lo = predict(uptrend_df, fundamentals=weak, horizon="long", ticker="W")
    assert hi.score > lo.score


def test_predict_rejects_bad_horizon(uptrend_df):
    with pytest.raises(ValueError):
        predict(uptrend_df, horizon="medium")


def test_confidence_in_range():
    pred = predict(synthetic_prices(days=300), horizon="short")
    assert 0.0 <= pred.confidence <= 1.0


def test_cli_analyze_demo(capsys):
    rc = cli.main(["analyze", "--demo", "--horizon", "short"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "outlook" in out
    assert "Score:" in out


def test_cli_size(capsys):
    rc = cli.main(["size", "--account", "25000", "--entry", "100", "--stop", "96"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "shares=" in out
