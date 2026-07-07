"""Strategy helpers for the two horizons in the playbook.

* Long-term investing: dollar-cost averaging, dividend reinvestment, quality
  and diversification checks.
* Short-term trading: position sizing that risks only 1-2% of the account,
  stop-loss and take-profit placement, and a reward-to-risk check.
"""

from __future__ import annotations

from dataclasses import dataclass


# --------------------------------------------------------------------------- #
# Long-term investing
# --------------------------------------------------------------------------- #
@dataclass
class DCAResult:
    contributions: float
    shares: float
    final_value: float
    avg_cost: float
    total_return_pct: float


def dollar_cost_average(
    prices: list[float],
    contribution: float,
    reinvest_dividends: bool = False,
    dividend_yield_annual: float = 0.0,
    periods_per_year: int = 12,
) -> DCAResult:
    """Simulate investing a fixed ``contribution`` each period.

    Optionally reinvests dividends (a simple per-period yield applied to the
    running share count), mirroring the "reinvest dividends when possible"
    principle.
    """
    if contribution <= 0:
        raise ValueError("contribution must be positive")
    if not prices:
        raise ValueError("prices must be non-empty")

    shares = 0.0
    invested = 0.0
    per_period_div = dividend_yield_annual / periods_per_year

    for price in prices:
        if price <= 0:
            raise ValueError("prices must be positive")
        shares += contribution / price
        invested += contribution
        if reinvest_dividends and per_period_div > 0:
            dividend_cash = shares * price * per_period_div
            shares += dividend_cash / price  # buy more shares with the dividend

    final_price = prices[-1]
    final_value = shares * final_price
    avg_cost = invested / shares if shares else 0.0
    total_return = (final_value - invested) / invested * 100 if invested else 0.0
    return DCAResult(
        contributions=round(invested, 2),
        shares=round(shares, 6),
        final_value=round(final_value, 2),
        avg_cost=round(avg_cost, 4),
        total_return_pct=round(total_return, 2),
    )


@dataclass
class DiversificationCheck:
    ok: bool
    max_weight: float
    warnings: list[str]


def check_diversification(
    weights: dict[str, float], max_single: float = 0.2
) -> DiversificationCheck:
    """Flag portfolios that bet too much on a single position.

    ``weights`` maps ticker -> portfolio weight (fractions summing to ~1).
    """
    warnings: list[str] = []
    total = sum(weights.values())
    if abs(total - 1.0) > 0.02:
        warnings.append(f"Weights sum to {total:.2f}, not 1.0.")
    max_weight = max(weights.values()) if weights else 0.0
    for ticker, w in weights.items():
        if w > max_single:
            warnings.append(f"{ticker} is {w:.0%} of the portfolio (> {max_single:.0%} guideline).")
    if len(weights) < 5:
        warnings.append(
            "Fewer than 5 holdings; consider broader diversification (e.g. an index fund)."
        )
    return DiversificationCheck(ok=not warnings, max_weight=max_weight, warnings=warnings)


# --------------------------------------------------------------------------- #
# Short-term trading risk management
# --------------------------------------------------------------------------- #
@dataclass
class PositionPlan:
    shares: int
    entry: float
    stop: float
    target: float
    risk_amount: float
    risk_per_share: float
    reward_to_risk: float
    warnings: list[str]


def plan_position(
    account_size: float,
    entry: float,
    stop: float,
    risk_pct: float = 0.01,
    reward_to_risk: float = 2.0,
) -> PositionPlan:
    """Size a trade so that hitting the stop loses at most ``risk_pct`` of the account.

    ``risk_pct`` defaults to 1% and is clamped to the playbook's 1-2% band.
    A take-profit target is derived from ``reward_to_risk`` (default 2:1) so the
    plan lets winners run relative to losers.
    """
    if account_size <= 0 or entry <= 0:
        raise ValueError("account_size and entry must be positive")

    warnings: list[str] = []
    if not 0 < risk_pct <= 0.02:
        warnings.append("risk_pct outside the 1-2% guideline; clamping to 2%.")
        risk_pct = min(max(risk_pct, 0.0001), 0.02)

    long = stop < entry
    risk_per_share = abs(entry - stop)
    if risk_per_share == 0:
        raise ValueError("stop must differ from entry")

    risk_amount = account_size * risk_pct
    shares = int(risk_amount // risk_per_share)
    if shares == 0:
        warnings.append("Risk budget too small for even one share at this stop distance.")

    if long:
        target = entry + reward_to_risk * risk_per_share
    else:
        target = entry - reward_to_risk * risk_per_share

    return PositionPlan(
        shares=shares,
        entry=round(entry, 4),
        stop=round(stop, 4),
        target=round(target, 4),
        risk_amount=round(risk_amount, 2),
        risk_per_share=round(risk_per_share, 4),
        reward_to_risk=reward_to_risk,
        warnings=warnings,
    )
