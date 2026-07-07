# stockai

A transparent, rule-based stock analysis and signal engine. It turns a common
long-term investing + short-term trading playbook into working code: fundamental
scoring, technical indicators, chart/candlestick pattern detection,
support/resistance, dollar-cost-averaging, and risk-managed position sizing —
combined into a single explainable bias score.

> **Not investment advice.** Every output is a *probability, not a guarantee*.
> The engine is a decision-support tool that shows its reasoning; it does not
> predict the future.

## Why "AI" here means a transparent model, not a black box

The engine is a **weighted rule ensemble**. Every point of a prediction's score
is traceable to a named signal (e.g. "Golden cross +40", "P/E too high -X"), so
you can audit *why* it leans bullish or bearish. This is a deliberate design
choice for a financial tool: explainability over opacity. The architecture is
also ready to be extended with a learned model later (the feature extractors in
`indicators`, `patterns`, and `fundamentals` produce clean numeric features).

## Install

```bash
pip install -e '.[dev]'          # library + test/lint tooling
pip install -e '.[data]'         # add live market data via yfinance
```

Requires Python 3.10+.

## Quick start

Analyze the built-in synthetic series (no network needed):

```bash
stockai analyze --demo --horizon long
stockai analyze --demo --horizon short
```

Analyze a real ticker (needs the `data` extra):

```bash
stockai analyze AAPL --horizon long --period 5y
```

Size a trade so you risk only 1% of the account, with a 2:1 target:

```bash
stockai size --account 25000 --entry 100 --stop 96 --risk 0.01
```

### Library usage

```python
from stockai import predict, synthetic_prices, Fundamentals

df = synthetic_prices(days=400)
fundamentals = Fundamentals(
    ticker="DEMO", pe_ratio=18, eps=6.5, revenue=1200, revenue_prev=1000,
    free_cash_flow=180, total_debt=300, total_equity=600, net_income=120,
)
pred = predict(df, fundamentals=fundamentals, horizon="long", ticker="DEMO")
print(pred.score, pred.label)
for c in pred.contributions:
    print(c.source, c.points, c.signal)
```

## What the playbook maps to

| Playbook idea | Where it lives |
| --- | --- |
| **Long-term principles** — DCA, reinvest dividends, diversify | `strategy.dollar_cost_average`, `strategy.check_diversification` |
| **Fundamental metrics** — P/E, revenue growth, EPS, FCF, D/E, ROE | `fundamentals` (each scored 0–100 → aggregate quality score) |
| **Short-term rules** — risk 1–2% per trade, always use stops, let winners run | `strategy.plan_position` (risk-capped sizing, stop + R:R target) |
| **Chart patterns** — cup & handle, ascending/descending triangle, bull flag, double top/bottom, head & shoulders | `patterns.detect_all` |
| **Candlestick patterns** — hammer, engulfing, morning/evening star, shooting star, doji | `candlesticks.detect` |
| **Indicators** — MAs (20/50/200) & crossovers, RSI, MACD, VWAP, volume | `indicators` (`snapshot` summarizes the latest bar) |
| **Support & resistance** — repeated bounces = stronger levels | `patterns.support_resistance` (clusters pivots, ranks by touch count) |
| **Combining signals into an outlook** | `engine.predict` |

### How the score is built

`engine.predict` computes five component scores in `[-100, +100]` — `trend`,
`momentum`, `pattern`, `candle`, `fundamental` — then blends them with
horizon-dependent weights:

- **long** horizon leans on fundamentals (55%) plus long-term trend.
- **short** horizon leans on momentum + patterns + candlesticks.

Candlestick signals are amplified when price sits near a support/resistance
level, reflecting the playbook note that candles matter most at those levels.
`confidence` scales with how much corroborating data is available (fundamentals
present, ≥200 bars for the 200-day MA, detected patterns, etc.).

## Layout

Everything lives in a single module, `stockai.py`, organized into clearly
banner-separated sections:

```
stockai.py
  # data          -> OHLCV + fundamentals; pluggable source (yfinance) + offline synthetic data
  # fundamentals  -> P/E, revenue growth, EPS, FCF, D/E, ROE scoring -> quality score
  # indicators    -> SMA/EMA, RSI, MACD, VWAP, ATR, volume ratio, latest-bar snapshot
  # candlesticks  -> single/two/three-bar candlestick detectors
  # patterns      -> swing pivots, support/resistance, chart-pattern detectors
  # strategy      -> DCA, diversification check, risk-managed position sizing
  # engine        -> weighted ensemble -> Prediction with per-signal contributions
  # cli           -> `stockai analyze` / `stockai size`
```

## Development

```bash
ruff check .        # lint
mypy                # type-check
pytest -q           # tests
```

## Limitations & responsible use

- Pattern detectors are heuristic and conservative; they can miss or
  misclassify formations. Treat detections as candidates, not confirmations.
- No look-ahead protection beyond using only past bars per indicator; if you
  build a backtest, be careful about survivorship and data-snooping bias.
- Nothing here forecasts prices or guarantees returns. Markets are adaptive and
  past patterns need not repeat. Use this as one input alongside your own
  research and risk tolerance.
