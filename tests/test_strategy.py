from __future__ import annotations

import pytest

from stockai.strategy import check_diversification, dollar_cost_average, plan_position


def test_dca_accumulates_shares():
    res = dollar_cost_average([10, 12, 8, 11], contribution=100)
    assert res.contributions == 400
    assert res.shares > 0
    assert res.avg_cost > 0


def test_dca_dividend_reinvestment_adds_shares():
    base = dollar_cost_average([10] * 12, contribution=100)
    with_div = dollar_cost_average(
        [10] * 12, contribution=100, reinvest_dividends=True, dividend_yield_annual=0.04
    )
    assert with_div.shares > base.shares


def test_dca_rejects_bad_inputs():
    with pytest.raises(ValueError):
        dollar_cost_average([], contribution=100)
    with pytest.raises(ValueError):
        dollar_cost_average([10], contribution=0)


def test_position_risk_capped():
    plan = plan_position(account_size=10_000, entry=100, stop=95, risk_pct=0.01)
    # Risk 1% of 10k = $100; risk/share = $5 => 20 shares.
    assert plan.shares == 20
    assert plan.risk_amount == 100.0
    assert plan.target == 110.0  # 2:1 reward-to-risk
    assert plan.risk_per_share == 5.0


def test_position_clamps_excessive_risk():
    plan = plan_position(account_size=10_000, entry=100, stop=95, risk_pct=0.10)
    assert any("guideline" in w for w in plan.warnings)
    # clamped to 2% -> $200 risk / $5 = 40 shares
    assert plan.shares == 40


def test_short_position_target_below_entry():
    plan = plan_position(account_size=10_000, entry=100, stop=104, risk_pct=0.01)
    assert plan.target < plan.entry


def test_diversification_flags_concentration():
    chk = check_diversification({"AAA": 0.5, "BBB": 0.3, "CCC": 0.2})
    assert chk.ok is False
    assert any("AAA" in w for w in chk.warnings)
