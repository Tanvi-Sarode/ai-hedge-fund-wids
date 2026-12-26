"""Week 3: the Technical Analyst and the Sentiment Analyst, using tools from MCP servers.

    python week3/analysts.py TCS.NS "Tata Consultancy Services"

Each analyst is its own agent with its own job and its own output format.
In Week 4 the Fundamental (Week 2), Technical and Sentiment analysts get wired
together with a bull vs bear debate.
"""
import asyncio
import json
import sys
from pathlib import Path
from typing import Literal

from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))
sys.path.append(str(REPO_ROOT / "week3"))
from common.agent_loop import arun_agent  # noqa: E402
from common.console import utf8_console  # noqa: E402
from common.llm import get_llm  # noqa: E402
from mcp_config import SERVERS  # noqa: E402


# ---------- output formats ----------

class TechnicalView(BaseModel):
    ticker: str
    trend: Literal["uptrend", "sideways", "downtrend"]
    momentum: Literal["strong", "neutral", "weak"]
    signal: Literal["bullish", "neutral", "bearish"]
    key_numbers: list[str] = Field(description="The exact indicator values the view is based on, e.g. 'RSI(14) = 62.4'")
    reasoning: str = Field(description="2 to 3 sentences")


class HeadlineScore(BaseModel):
    title: str
    score: int = Field(ge=-2, le=2, description="-2 very negative ... 0 neutral ... +2 very positive for the stock")
    why: str = Field(description="A few words")


class SentimentView(BaseModel):
    company: str
    scored_headlines: list[HeadlineScore] = Field(description="Every headline that is actually about this company")
    overall_score: float = Field(ge=-2, le=2, description="Average of the scores above")
    signal: Literal["bullish", "neutral", "bearish"]
    main_themes: list[str] = Field(description="2 to 4 recurring topics in the news")
    reasoning: str = Field(description="2 to 3 sentences")


# ---------- prompts ----------

TECH_SYSTEM = """You are a technical analyst for Indian equities.
Call get_technical_snapshot for the ticker, then judge trend (price vs the 50 and 200-day averages),
momentum (RSI: above 70 is overbought, below 30 is oversold; MACD above its signal line is positive),
and give a signal. Use only the numbers the tool returned. If a value is missing, say so."""

SENT_SYSTEM = """You are a news-sentiment analyst for Indian equities.
Call get_news_headlines with the company's full name and its NSE ticker. Then score every headline that is
actually about this company from -2 to +2 for how it affects the STOCK (not how nice it sounds).
Skip headlines that only mention the company in passing, and ignore market-wide news unless it
names the company. If there are fewer than 3 relevant headlines, the signal must be neutral."""


def check_sentiment(view: SentimentView, trace: list) -> list[str]:
    """Catch the two classic LLM mistakes: invented headlines and bad arithmetic."""
    problems = []
    blob = " ".join(str(step["result"]) for step in trace).lower()
    for h in view.scored_headlines:
        if h.title.lower()[:40] not in blob:
            problems.append(f"Headline not found in tool output (invented?): '{h.title[:70]}'")
    if view.scored_headlines:
        avg = sum(h.score for h in view.scored_headlines) / len(view.scored_headlines)
        if abs(avg - view.overall_score) > 0.15:
            problems.append(f"overall_score {view.overall_score} but the real average is {avg:.2f}")
    return problems


async def main(ticker: str, company: str):
    client = MultiServerMCPClient(SERVERS)
    tech_tools = await client.get_tools(server_name="technical")
    sent_tools = await client.get_tools(server_name="sentiment")
    llm = get_llm()

    print("== Technical Analyst ==")
    tech, _ = await arun_agent(llm, tech_tools, TECH_SYSTEM,
                               f"Give your technical view on {ticker}.", TechnicalView)
    print(tech.model_dump_json(indent=2))

    print("\n== Sentiment Analyst ==")
    sent, trace = await arun_agent(llm, sent_tools, SENT_SYSTEM,
                                   f"What is the news sentiment on {company} (ticker {ticker}) over the last 7 days?",
                                   SentimentView)
    print(sent.model_dump_json(indent=2))
    problems = check_sentiment(sent, trace)
    for p in problems:
        print("  CHECK:", p)

    out_dir = REPO_ROOT / "week3" / "outputs"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{ticker.upper().replace('.', '_')}.json"
    out.write_text(json.dumps({"technical": tech.model_dump(), "sentiment": sent.model_dump(),
                               "sentiment_problems": problems}, indent=2), encoding="utf-8")
    print(f"\nSaved to {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    utf8_console()
    t = sys.argv[1] if len(sys.argv) > 1 else "TCS.NS"
    c = sys.argv[2] if len(sys.argv) > 2 else "Tata Consultancy Services"
    asyncio.run(main(t, c))
    # In Jupyter/Colab use:  await main("TCS.NS", "Tata Consultancy Services")
