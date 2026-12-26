"""Week 3: free news headlines. No API key needed.

Main source: Google News RSS (searches by company name).
Backup source: Yahoo Finance news through yfinance (needs the ticker), used when
Google returns nothing or blocks us for a bit.
"""
import calendar
import contextlib
import sys
from datetime import datetime, timedelta, timezone
from urllib.parse import quote_plus

import feedparser

RSS = "https://news.google.com/rss/search?q={q}+when:{days}d&hl=en-IN&gl=IN&ceid=IN:en"
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"


def _dedupe_sort(items: list[dict], max_items: int) -> list[dict]:
    seen, out = set(), []
    for h in items:
        key = h["title"].lower()[:80]
        if h["title"] and key not in seen:  # same story from many outlets: keep one
            seen.add(key)
            out.append(h)
    out.sort(key=lambda x: x["published"], reverse=True)
    return out[:max_items]


def fetch_google_news(company: str, days: int = 7, max_items: int = 25) -> list[dict]:
    """Headlines about a company from Google News RSS, newest first.

    Each item: {"title", "source", "published" (YYYY-MM-DD), "link"}.
    Search with the company NAME ("Tata Consultancy Services"), not the ticker.
    """
    days = max(1, min(int(days), 30))
    feed = feedparser.parse(RSS.format(q=quote_plus(f'"{company}"'), days=days), agent=BROWSER_UA)
    if getattr(feed, "bozo", False) and not feed.entries:
        raise ConnectionError(f"Could not read Google News: {getattr(feed, 'bozo_exception', 'unknown error')}")

    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    items = []
    for e in feed.entries:
        title = e.get("title", "")
        src = e.get("source")
        source = src.get("title", "") if isinstance(src, dict) else ""
        if source and title.endswith(" - " + source):  # Google appends " - Source" to titles
            title = title[: -len(" - " + source)]
        published = "unknown"
        if e.get("published_parsed"):
            dt = datetime.fromtimestamp(calendar.timegm(e.get("published_parsed")), tz=timezone.utc)
            if dt < cutoff:
                continue
            published = dt.strftime("%Y-%m-%d")
        items.append({"title": title, "source": source, "published": published, "link": e.get("link", "")})
    return _dedupe_sort(items, max_items)


def fetch_yahoo_news(ticker: str, days: int = 7, max_items: int = 25) -> list[dict]:
    """Backup: headlines from Yahoo Finance for an NSE ticker like 'TCS.NS'.

    yfinance has changed its news format over time, so we handle the old and new shapes.
    """
    import yfinance as yf

    ticker = ticker.strip().upper()
    if "." not in ticker:
        ticker += ".NS"
    with contextlib.redirect_stdout(sys.stderr):  # yfinance can print; never print to stdout in MCP
        raw = yf.Ticker(ticker).news or []
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, min(int(days), 30)))
    items = []
    for n in raw:
        c = n.get("content", n)  # new format nests everything under "content"
        title = c.get("title", "")
        provider = c.get("provider")
        source = provider.get("displayName", "") if isinstance(provider, dict) else n.get("publisher", "")
        dt = None
        if c.get("pubDate"):
            try:
                dt = datetime.fromisoformat(c["pubDate"].replace("Z", "+00:00"))
            except ValueError:
                dt = None
        elif n.get("providerPublishTime"):
            dt = datetime.fromtimestamp(n["providerPublishTime"], tz=timezone.utc)
        if dt and dt < cutoff:
            continue
        link = (c.get("canonicalUrl") or {}).get("url", "") if isinstance(c.get("canonicalUrl"), dict) else n.get("link", "")
        items.append({"title": title, "source": source,
                      "published": dt.strftime("%Y-%m-%d") if dt else "unknown", "link": link})
    return _dedupe_sort(items, max_items)


def fetch_headlines(company: str, days: int = 7, max_items: int = 25, ticker: str = "") -> list[dict]:
    """Google News first. If that fails or finds fewer than 3, top up from Yahoo (needs ticker)."""
    items, google_error = [], None
    try:
        items = fetch_google_news(company, days, max_items)
    except Exception as e:
        google_error = e
    if len(items) < 3 and ticker:
        try:
            items = _dedupe_sort(items + fetch_yahoo_news(ticker, days, max_items), max_items)
        except Exception:
            pass
    if not items and google_error:
        raise google_error
    return items


if __name__ == "__main__":
    sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    from common.console import utf8_console
    utf8_console()
    name = sys.argv[1] if len(sys.argv) > 1 else "Tata Consultancy Services"
    tick = sys.argv[2] if len(sys.argv) > 2 else ""
    for h in fetch_headlines(name, ticker=tick):
        print(f"{h['published']}  {h['source'][:20]:20s}  {h['title']}")
