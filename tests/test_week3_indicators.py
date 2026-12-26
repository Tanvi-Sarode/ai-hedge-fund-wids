"""Auto-check for week3/indicators.py.   Run:  pytest tests/test_week3_indicators.py -v

The expected numbers were computed with the exact recipe in the docstrings.
If a test fails, read the error: it shows what you got and what was expected.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "week3"))
from indicators import macd, rsi, sma  # noqa: E402


@pytest.fixture
def close():
    i = np.arange(120)
    return pd.Series(100 + 10 * np.sin(i / 7) + 0.3 * i + 3 * np.sin(i * 1.7))


def test_sma_given(close):
    assert sma(close, 5).iloc[4] == pytest.approx(close.iloc[:5].mean())
    assert sma(close, 5).iloc[:4].isna().all()


@pytest.mark.parametrize("idx,expected", [(14, 76.928324), (20, 68.543152), (60, 63.972564), (119, 47.741409)])
def test_rsi_values(close, idx, expected):
    assert rsi(close).iloc[idx] == pytest.approx(expected, abs=1e-4)


def test_rsi_warmup_is_nan(close):
    r = rsi(close)
    assert len(r) == len(close) and r.index.equals(close.index)
    assert r.iloc[:14].isna().all(), "First 14 values should be NaN (not enough history yet)"


def test_rsi_range(close):
    r = rsi(close).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_rsi_only_up_is_100():
    up = pd.Series(np.arange(1, 41, dtype=float))
    assert rsi(up).iloc[-1] == pytest.approx(100.0), "If price only rises, RSI must be 100"


def test_rsi_only_down_is_0():
    down = pd.Series(np.arange(40, 0, -1, dtype=float))
    assert rsi(down).iloc[-1] == pytest.approx(0.0)


@pytest.mark.parametrize("idx,expected", [
    (25, (-0.11825, 1.366297, -1.484547)),
    (60, (5.189566, 5.025956, 0.16361)),
    (119, (-1.085256, 0.266872, -1.352127)),
])
def test_macd_values(close, idx, expected):
    m = macd(close)
    assert list(m.columns) == ["macd", "signal", "hist"]
    got = tuple(m.iloc[idx])
    assert got == pytest.approx(expected, abs=1e-4)


def test_macd_hist_is_difference(close):
    m = macd(close)
    assert np.allclose(m["hist"], m["macd"] - m["signal"])
