"""Fundamental metrics for long-term investing.

Implements the metrics from the playbook: P/E ratio, revenue growth, EPS, free
cash flow, debt-to-equity, and return on equity. Each metric is scored on a
0-100 scale where higher means "more attractive for a long-term, quality
oriented investor". Missing inputs yield ``None`` values and are excluded from
the aggregate quality score rather than penalized.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import Fundamentals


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
