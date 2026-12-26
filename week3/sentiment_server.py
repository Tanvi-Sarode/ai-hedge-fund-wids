"""Week 3: the Sentiment Analyst's tools, served over MCP.

Same rules as technical_server.py: no print() in here, use log().
"""
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

sys.path.append(str(Path(__file__).resolve().parent))
from news import fetch_headlines  # noqa: E402

mcp = FastMCP("sentiment")


def log(*args):
    print(*args, file=sys.stderr)


@mcp.tool()
def get_news_headlines(company_name: str, ticker: str = "", days: int = 7) -> dict:
    """Get recent news headlines (max 25, newest first) about a company.
    company_name: the company's full name, e.g. 'Tata Consultancy Services' or 'HDFC Bank'.
    ticker: its NSE ticker, e.g. 'TCS.NS' (used as a backup news source, so pass it if you know it).
    days: how far back to look, between 1 and 30."""
    try:
        items = fetch_headlines(company_name, days=days, ticker=ticker)
    except Exception as e:
        return {"error": f"News fetch failed: {e}. Wait a minute and try again."}
    log(f"[sentiment] {company_name}: {len(items)} headlines")
    if not items:
        return {"company": company_name, "headlines": [],
                "note": "No headlines found. Try a different name, pass the ticker, or use days=14."}
    return {"company": company_name, "days": days, "count": len(items),
            "headlines": [{"date": h["published"], "source": h["source"], "title": h["title"]} for h in items]}


if __name__ == "__main__":
    mcp.run()
