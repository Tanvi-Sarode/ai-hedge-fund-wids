"""Week 3: technical indicators, written by hand in pandas.

Some are done for you. RSI and MACD are yours. When you're done, this must pass:
    pytest tests/test_week3_indicators.py
The tests check your numbers against known correct values, so you'll know for sure.
"""
import pandas as pd


def sma(close: pd.Series, window: int) -> pd.Series:
    """Simple moving average: the plain average of the last `window` closes."""
    return close.rolling(window=window, min_periods=window).mean()


def ema(close: pd.Series, span: int) -> pd.Series:
    """Exponential moving average: recent prices count more than old ones."""
    return close.ewm(span=span, adjust=False).mean()


def bollinger(close: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    """Bands n_std standard deviations above and below the 20-day SMA."""
    mid = sma(close, window)
    std = close.rolling(window=window, min_periods=window).std()
    return pd.DataFrame({"mid": mid, "upper": mid + n_std * std, "lower": mid - n_std * std})


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """TODO (Week 3): Relative Strength Index, Wilder's version. Values between 0 and 100.

    Exact recipe (the tests expect exactly this):
      1. delta = change from the previous close
      2. gain = delta where positive, else 0.   loss = -delta where negative, else 0
      3. avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
         avg_loss = the same thing on loss
      4. rs = avg_gain / avg_loss
      5. rsi = 100 - 100 / (1 + rs)
      6. When avg_loss is 0 (price only went up), RSI must be 100, not NaN or an error.
    Return a Series with the same index as `close`.
    """
    raise NotImplementedError("Finish rsi in week3/indicators.py")


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """TODO (Week 3): MACD.

    Exact recipe:
      macd_line   = ema(close, fast) - ema(close, slow)
      signal_line = macd_line.ewm(span=signal, adjust=False).mean()
      hist        = macd_line - signal_line
    Return a DataFrame with columns ["macd", "signal", "hist"] and the same index as `close`.
    """
    raise NotImplementedError("Finish macd in week3/indicators.py")


def technical_snapshot(df: pd.DataFrame) -> dict:
    """Summarise a price history (columns Close and Volume) into numbers an LLM can read.

    We give the LLM a few clean numbers instead of 250 rows of prices. That keeps it cheap
    and stops it from "reading" trends that are not there.
    """
    if df is None or len(df) < 60:
        return {"error": "Need at least 60 trading days of prices."}
    close = df["Close"]
    last = float(close.iloc[-1])
    out = {
        "last_close": round(last, 2),
        "return_1m_pct": round((last / float(close.iloc[-22]) - 1) * 100, 2),
        "return_3m_pct": round((last / float(close.iloc[-63]) - 1) * 100, 2) if len(close) >= 63 else None,
        "sma_50": round(float(sma(close, 50).iloc[-1]), 2),
        "sma_200": round(float(sma(close, 200).iloc[-1]), 2) if len(close) >= 200 else None,
        "high_52w": round(float(close.tail(252).max()), 2),
        "low_52w": round(float(close.tail(252).min()), 2),
    }
    out["above_sma_50"] = last > out["sma_50"]
    if out["sma_200"] is not None:
        out["above_sma_200"] = last > out["sma_200"]
        out["golden_cross"] = out["sma_50"] > out["sma_200"]  # 50-day above 200-day
    bb = bollinger(close).iloc[-1]
    out["bollinger_position"] = (
        "above upper band" if last > bb["upper"] else "below lower band" if last < bb["lower"] else "inside bands"
    )
    try:
        out["rsi_14"] = round(float(rsi(close).iloc[-1]), 2)
        m = macd(close).iloc[-1]
        out["macd"] = round(float(m["macd"]), 3)
        out["macd_signal"] = round(float(m["signal"]), 3)
        out["macd_above_signal"] = bool(m["macd"] > m["signal"])
    except NotImplementedError:
        out["note"] = "RSI and MACD not implemented yet (week3/indicators.py)"
    if "Volume" in df:
        vol = df["Volume"]
        out["volume_vs_20d_avg"] = round(float(vol.iloc[-1] / vol.tail(20).mean()), 2) if vol.tail(20).mean() else None
    return out
