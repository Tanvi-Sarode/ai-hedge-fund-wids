"""Week 1 tools: functions our agent can call instead of guessing."""
import yfinance as yf
from langchain_core.tools import tool


@tool
def get_price(ticker: str) -> dict:
    """Get the latest closing price and 1-month % change for an NSE stock.
    Use tickers like 'TCS.NS' or 'INFY.NS'."""
    hist = yf.Ticker(ticker).history(period="1mo")
    if hist.empty:
        return {"error": f"No data for {ticker}. Did you add .NS?"}
    last = float(hist["Close"].iloc[-1])
    first = float(hist["Close"].iloc[0])
    return {
        "ticker": ticker,
        "last_close": round(last, 2),
        "change_1m_pct": round((last / first - 1) * 100, 2),
    }


@tool
def get_ratios(ticker: str) -> dict:
    """Get key financial ratios for an NSE stock: P/E, profit margin and debt-to-equity."""
    # TODO (Week 1): use yf.Ticker(ticker).info and return a dict like
    # {"ticker": ..., "pe_ratio": ..., "profit_margin_pct": ..., "debt_to_equity": ...}
    # Hint: look for keys like 'trailingPE', 'profitMargins', 'debtToEquity'.
    # Some keys can be missing, so handle that instead of crashing.
    """Get key financial ratios for an NSE stock: P/E, profit margin and debt-to-equity."""
    try:
        info = yf.Ticker(ticker).info
    except Exception as e:
        return {"error": f"Failed to fetch info for {ticker}: {e}"}

    if not info:
        return {"error": f"No ratio data for {ticker}. Did you add .NS?"}

    pe_ratio = info.get("trailingPE")
    profit_margin = info.get("profitMargins")
    de = info.get("debtToEquity")

    # P/E ratio
    if isinstance(pe_ratio, (int, float)):
        pe_ratio = round(pe_ratio, 2)
    else:
        pe_ratio = None

    # Profit margin comes as a fraction (0.15), so convert to a percentage
    if isinstance(profit_margin, (int, float)):
        profit_margin_pct = round(profit_margin * 100, 2)
    else:
        profit_margin_pct = None

    # Debt-to-equity
    if isinstance(de, (int, float)):
        de = round(de, 2)
    else:
        de = None

    return {
        "ticker": ticker,
        "pe_ratio": pe_ratio,
        "profit_margin_pct": profit_margin_pct,
        "debt_to_equity": de,
    }
    raise NotImplementedError("Finish get_ratios in week1/tools.py")


TOOLS = [get_price, get_ratios]
