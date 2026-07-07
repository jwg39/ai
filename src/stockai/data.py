"""Data layer: OHLCV price history and company fundamentals.

The data source is pluggable. By default the package works fully offline using
whatever ``pandas.DataFrame`` you hand it, which keeps the analysis engine
testable and deterministic. If ``yfinance`` is installed (``pip install
'stockai[data]'``) you can pull real market data via :func:`load_prices` and
:func:`load_fundamentals`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass
class Fundamentals:
    """Raw fundamental inputs for a company.

    All fields are optional; metrics that depend on missing inputs are simply
    reported as ``None`` rather than raising.
    """

    ticker: str
    price: float | None = None
    eps: float | None = None
    pe_ratio: float | None = None
    revenue: float | None = None
    revenue_prev: float | None = None
    free_cash_flow: float | None = None
    total_debt: float | None = None
    total_equity: float | None = None
    net_income: float | None = None
    dividend_per_share: float | None = None
    shares_outstanding: float | None = None
    extra: dict[str, float] = field(default_factory=dict)


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a validated, lower-cased OHLCV frame sorted by ascending date."""
    if df is None or len(df) == 0:
        raise ValueError("price history is empty")

    frame = df.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]

    missing = [c for c in OHLCV_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"price history missing required columns: {missing}")

    frame = frame[list(OHLCV_COLUMNS)].astype(float)

    if isinstance(frame.index, pd.DatetimeIndex):
        frame = frame.sort_index()
    frame = frame.dropna(subset=["close"])
    if len(frame) == 0:
        raise ValueError("price history has no usable rows after cleaning")
    return frame


def from_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a user-supplied OHLCV DataFrame."""
    return _normalize_ohlcv(df)


def load_prices(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Load OHLCV price history for ``ticker`` using yfinance.

    Raises ``ImportError`` if the optional ``data`` extra is not installed.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            "yfinance is required for live data. Install with: pip install 'stockai[data]'"
        ) from exc

    raw = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return _normalize_ohlcv(raw)


def load_fundamentals(ticker: str) -> Fundamentals:
    """Load fundamentals for ``ticker`` using yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            "yfinance is required for live data. Install with: pip install 'stockai[data]'"
        ) from exc

    tk = yf.Ticker(ticker)
    info = tk.info or {}

    def g(*keys: str) -> float | None:
        for key in keys:
            val = info.get(key)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                return float(val)
        return None

    revenue = g("totalRevenue")
    growth = g("revenueGrowth")
    revenue_prev = revenue / (1 + growth) if revenue is not None and growth is not None else None

    return Fundamentals(
        ticker=ticker.upper(),
        price=g("currentPrice", "regularMarketPrice"),
        eps=g("trailingEps"),
        pe_ratio=g("trailingPE"),
        revenue=revenue,
        revenue_prev=revenue_prev,
        free_cash_flow=g("freeCashflow"),
        total_debt=g("totalDebt"),
        total_equity=g("totalStockholderEquity", "bookValue"),
        net_income=g("netIncomeToCommon"),
        dividend_per_share=g("dividendRate"),
        shares_outstanding=g("sharesOutstanding"),
    )


def synthetic_prices(
    days: int = 400,
    start_price: float = 100.0,
    drift: float = 0.0004,
    volatility: float = 0.015,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Generate a deterministic synthetic OHLCV series for demos and tests."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, volatility, size=days)
    close = start_price * np.exp(np.cumsum(returns))

    intraday = np.abs(rng.normal(0, volatility, size=days)) * close
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum(open_, close) + intraday
    low = np.minimum(open_, close) - intraday
    volume = rng.integers(1_000_000, 5_000_000, size=days).astype(float)

    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return _normalize_ohlcv(
        pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=idx,
        )
    )
