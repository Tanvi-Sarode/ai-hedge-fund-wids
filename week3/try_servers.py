"""Talk to the MCP servers directly, with no LLM involved.

    python week3/try_servers.py                     (lists tools, calls them for TCS)
    python week3/try_servers.py INFY.NS Infosys

Run this first. If it works, your servers are fine and any later problem is in the agent.
"""
import asyncio
import sys
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient

sys.path.append(str(Path(__file__).resolve().parent))
from mcp_config import SERVERS  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.console import utf8_console  # noqa: E402


async def main(ticker: str, company: str):
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()
    print("Tools the servers expose:")
    for t in tools:
        print(f"  - {t.name}: {t.description.splitlines()[0]}")
    by_name = {t.name: t for t in tools}

    print(f"\nget_technical_snapshot({ticker}):")
    print(await by_name["get_technical_snapshot"].ainvoke({"ticker": ticker}))

    print(f"\nget_news_headlines({company}):")
    res = await by_name["get_news_headlines"].ainvoke({"company_name": company, "ticker": ticker, "days": 7})
    print(str(res)[:1500])


if __name__ == "__main__":
    utf8_console()
    t = sys.argv[1] if len(sys.argv) > 1 else "TCS.NS"
    c = sys.argv[2] if len(sys.argv) > 2 else "Tata Consultancy Services"
    asyncio.run(main(t, c))
    # In Jupyter/Colab use:  await main("TCS.NS", "Tata Consultancy Services")
