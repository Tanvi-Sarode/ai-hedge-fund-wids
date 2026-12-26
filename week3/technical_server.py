"""Week 3: the Technical Analyst's tools, served over MCP.

MCP (Model Context Protocol) is a standard way to give tools to any AI app.
You write the tool once here, and any MCP client can use it: our LangChain agent,
Claude Desktop, Cursor, VS Code, and so on.

You normally don't run this file yourself. analysts.py starts it in the background.
To poke at it directly: python week3/try_servers.py

IMPORTANT: an MCP server over stdio talks to the client through stdout.
So never print() in here. A stray print breaks the connection. Use log() instead,
which writes to stderr.
"""
import contextlib
import sys
import time
from pathlib import Path

import yfinance as yf
from mcp.server.fastmcp import FastMCP

sys.path.append(str(Path(__file__).resolve().parent))
from indicators import technical_snapshot  # noqa: E402

mcp = FastMCP("technical")


def log(*args):
    print(*args, file=sys.stderr)


def fetch_prices(ticker: str, period: str = "1y", tries: int = 3):
    """Yahoo sometimes says 'Too Many Requests' or returns nothing for a moment, so we retry."""
    last_error = None
    for attempt in range(tries):
        try:
            with contextlib.redirect_stdout(sys.stderr):  # libraries that print would break MCP
                df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
            if not df.empty:
                return df
        except Exception as e:
            last_error = e
        log(f"[technical] {ticker}: attempt {attempt + 1} failed, retrying...")
        time.sleep(2 * (attempt + 1))
    if last_error:
        raise last_error
    return df


@mcp.tool()
def get_technical_snapshot(ticker: str) -> dict:
    """Get a technical-analysis snapshot of an NSE stock from the last 1 year of prices:
    returns, 50/200-day moving averages, RSI(14), MACD, Bollinger position, 52-week high/low
    and volume vs its 20-day average. Use NSE tickers ending in .NS, e.g. 'TCS.NS'."""
    ticker = ticker.strip().upper()
    if not ticker.endswith(".NS") and not ticker.endswith(".BO"):
        ticker += ".NS"
    try:
        df = fetch_prices(ticker, "1y")
    except Exception as e:
        return {"error": f"Could not download prices for {ticker}: {e}"}
    if df.empty:
        return {"error": f"No price data for {ticker}. Check the ticker spelling."}
    log(f"[technical] {ticker}: {len(df)} days")
    return {"ticker": ticker, "as_of": str(df.index[-1].date()), **technical_snapshot(df)}


# TODO (Week 3, task 3): add ONE more tool here with @mcp.tool(), for example
#   - get_relative_strength(ticker): stock's 3-month return minus NIFTY 50's ('^NSEI')
#   - get_drawdown(ticker): how far the price is below its 1-year peak, in %
# Write a clear docstring. The LLM only sees the docstring, so that's how it decides when to call it.


if __name__ == "__main__":
    mcp.run()  # stdio by default
