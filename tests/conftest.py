from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def uptrend_df() -> pd.DataFrame:
    n = 260
    idx = pd.bdate_range(end=pd.Timestamp("2024-01-01"), periods=n)
    close = np.linspace(50, 150, n)
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 1_000_000.0),
        },
        index=idx,
    )


@pytest.fixture
def downtrend_df() -> pd.DataFrame:
    n = 260
    idx = pd.bdate_range(end=pd.Timestamp("2024-01-01"), periods=n)
    close = np.linspace(150, 50, n)
    return pd.DataFrame(
        {
            "open": close + 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 1_000_000.0),
        },
        index=idx,
    )
