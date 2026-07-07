"""stockai: a transparent, rule-based stock analysis and signal engine.

The package turns a well-known trading/investing playbook into code:

* :mod:`stockai.fundamentals` - P/E, revenue growth, EPS, FCF, D/E, ROE scoring.
* :mod:`stockai.indicators` - moving averages, RSI, MACD, VWAP, ATR, volume.
* :mod:`stockai.patterns` - chart patterns and support/resistance.
* :mod:`stockai.candlesticks` - hammer, engulfing, star and doji patterns.
* :mod:`stockai.strategy` - DCA, diversification, and risk-managed position sizing.
* :mod:`stockai.engine` - combines everything into a bias prediction.

Nothing here is investment advice; outputs are probabilities, not guarantees.
"""

from __future__ import annotations

from .data import Fundamentals, load_fundamentals, load_prices, synthetic_prices
from .engine import Prediction, predict
from .fundamentals import analyze_fundamentals
from .strategy import check_diversification, dollar_cost_average, plan_position

__version__ = "0.1.0"

__all__ = [
    "Fundamentals",
    "Prediction",
    "predict",
    "analyze_fundamentals",
    "load_prices",
    "load_fundamentals",
    "synthetic_prices",
    "dollar_cost_average",
    "check_diversification",
    "plan_position",
    "__version__",
]
