from __future__ import annotations

from stockai.data import Fundamentals
from stockai.fundamentals import analyze_fundamentals, score_pe, score_roe


def test_score_pe_monotonic():
    assert score_pe(10) > score_pe(30) > score_pe(80)
    assert score_pe(-5) == 10.0
    assert score_pe(None) is None


def test_score_roe_scales():
    assert score_roe(0.30) > score_roe(0.05)


def test_analyze_computes_derived_metrics():
    f = Fundamentals(
        ticker="X", pe_ratio=18, eps=5, revenue=1100, revenue_prev=1000,
        free_cash_flow=200, total_debt=400, total_equity=800, net_income=160,
    )
    m = analyze_fundamentals(f)
    assert abs(m.debt_to_equity - 0.5) < 1e-9
    assert abs(m.return_on_equity - 0.2) < 1e-9
    assert abs(m.revenue_growth - 0.1) < 1e-9
    assert 0 <= m.quality_score <= 100


def test_analyze_handles_missing_inputs():
    m = analyze_fundamentals(Fundamentals(ticker="EMPTY"))
    assert m.quality_score == 50.0
    assert m.debt_to_equity is None
    assert any("neutral" in n.lower() for n in m.notes)


def test_high_debt_flagged():
    f = Fundamentals(ticker="Y", total_debt=3000, total_equity=1000, free_cash_flow=-10)
    m = analyze_fundamentals(f)
    assert any("debt" in n.lower() for n in m.notes)
    assert any("cash flow" in n.lower() for n in m.notes)
