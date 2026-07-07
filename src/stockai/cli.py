"""Command-line interface for stockai.

Examples
--------
Analyze a live ticker (requires the ``data`` extra)::

    stockai analyze AAPL --horizon long

Analyze the built-in synthetic series (no network required)::

    stockai analyze --demo --horizon short

Size a trade::

    stockai size --account 25000 --entry 100 --stop 96 --risk 0.01
"""

from __future__ import annotations

import argparse
import sys

from . import data
from .engine import Prediction, predict
from .strategy import plan_position


def _fmt(value: float | None, spec: str = ".2f") -> str:
    return "n/a" if value is None else format(value, spec)


def _print_prediction(p: Prediction) -> None:
    snap = p.indicators
    print(f"\n=== {p.ticker} | {p.horizon}-term outlook ===")
    print(f"Score: {p.score:+.1f}/100  ->  {p.label}   (confidence {p.confidence:.0%})")

    if snap is not None:
        print("\nIndicators (latest bar):")
        print(f"  close={_fmt(snap.close)}  SMA20={_fmt(snap.sma20)}  "
              f"SMA50={_fmt(snap.sma50)}  SMA200={_fmt(snap.sma200)}")
        print(f"  RSI={_fmt(snap.rsi, '.1f')}  MACD_hist={_fmt(snap.macd_hist, '.3f')}  "
              f"VWAP={_fmt(snap.vwap)}  vol_ratio={_fmt(snap.volume_ratio)}")

    if p.fundamentals is not None:
        f = p.fundamentals
        growth = _fmt(f.revenue_growth, ".1%") if f.revenue_growth is not None else "n/a"
        roe = _fmt(f.return_on_equity, ".1%") if f.return_on_equity is not None else "n/a"
        print("\nFundamentals:")
        print(f"  quality={f.quality_score:.0f}/100  P/E={_fmt(f.pe_ratio)}  "
              f"rev_growth={growth}  D/E={_fmt(f.debt_to_equity)}  ROE={roe}")

    if p.support_resistance is not None:
        sr = p.support_resistance
        print("\nSupport/Resistance:")
        print(f"  supports={sr.supports[:3]}")
        print(f"  resistances={sr.resistances[:3]}")

    if p.contributions:
        print("\nWhy (top signals):")
        top = sorted(p.contributions, key=lambda c: abs(c.points), reverse=True)[:8]
        for c in top:
            print(f"  [{c.source:>11}] {c.points:+6.1f}  {c.signal}")

    if p.notes:
        print("\nNotes:")
        for n in p.notes:
            print(f"  - {n}")
    print("\n(Probabilities, not guarantees. Not investment advice.)\n")


def _cmd_analyze(args: argparse.Namespace) -> int:
    if args.demo or not args.ticker:
        df = data.synthetic_prices(days=args.days, drift=0.0006 if args.horizon == "long" else 0.0)
        fundamentals = data.Fundamentals(
            ticker="DEMO", pe_ratio=22, eps=6.5, revenue=1200, revenue_prev=1000,
            free_cash_flow=180, total_debt=300, total_equity=600, net_income=120,
        )
        ticker = args.ticker or "DEMO"
    else:
        try:
            df = data.load_prices(args.ticker, period=args.period)
            fundamentals = data.load_fundamentals(args.ticker)
        except ImportError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        ticker = args.ticker.upper()

    pred = predict(df, fundamentals=fundamentals, horizon=args.horizon, ticker=ticker)
    _print_prediction(pred)
    return 0


def _cmd_size(args: argparse.Namespace) -> int:
    plan = plan_position(
        account_size=args.account,
        entry=args.entry,
        stop=args.stop,
        risk_pct=args.risk,
        reward_to_risk=args.rr,
    )
    print(f"\nPosition plan (risking {args.risk:.1%} of ${args.account:,.0f}):")
    print(f"  shares={plan.shares}  entry={plan.entry}  stop={plan.stop}  target={plan.target}")
    print(f"  risk=${plan.risk_amount:,.2f}  risk/share={plan.risk_per_share}  "
          f"R:R={plan.reward_to_risk}")
    for w in plan.warnings:
        print(f"  ! {w}")
    print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stockai", description="Rule-based stock analysis engine."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="Analyze a ticker and produce a bias prediction.")
    a.add_argument("ticker", nargs="?", help="Ticker symbol (omit with --demo).")
    a.add_argument("--horizon", choices=["long", "short"], default="long")
    a.add_argument("--period", default="2y", help="History period for live data (e.g. 1y, 2y, 5y).")
    a.add_argument("--days", type=int, default=400, help="Bars for --demo synthetic series.")
    a.add_argument("--demo", action="store_true", help="Use built-in synthetic data (no network).")
    a.set_defaults(func=_cmd_analyze)

    s = sub.add_parser("size", help="Compute a risk-managed position size.")
    s.add_argument("--account", type=float, required=True)
    s.add_argument("--entry", type=float, required=True)
    s.add_argument("--stop", type=float, required=True)
    s.add_argument(
        "--risk", type=float, default=0.01, help="Fraction of account to risk (0.01 = 1%%)."
    )
    s.add_argument("--rr", type=float, default=2.0, help="Reward-to-risk ratio for the target.")
    s.set_defaults(func=_cmd_size)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
