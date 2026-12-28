"""Week 2, step 3: the Fundamental Analyst.

An agent that reads a company's annual report through a search tool
(this is "agentic RAG": the agent decides what to search for, and can
search again if the first results are not enough) and writes a short
equity-research view with page citations.

Usage (from the repo root):
    python week2/fundamental_agent.py TCS
    python week2/fundamental_agent.py TCS --retriever dense
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))
sys.path.append(str(REPO_ROOT / "week2"))
from common.agent_loop import run_agent  # noqa: E402
from common.console import utf8_console  # noqa: E402
from common.llm import get_llm  # noqa: E402
from retriever import get_retriever  # noqa: E402


# ---------- the output format ----------

class Finding(BaseModel):
    claim: str = Field(description="One fact from the report, with the number if there is one")
    page: int = Field(description="Page number of the chunk this claim came from")


class FundamentalReport(BaseModel):
    ticker: str
    stance: Literal["bullish", "neutral", "bearish"]
    confidence: float = Field(ge=0, le=1, description="0 = pure guess, 1 = very sure")
    strengths: list[Finding] = Field(description="2 to 4 positives, each with a page")
    risks: list[Finding] = Field(description="2 to 4 negatives or risks, each with a page")
    summary: str = Field(description="3 to 4 sentences, like an analyst's note")


# ---------- the tool ----------

def make_tools(kind: str = "bm25"):
    retrievers = {}  # build each company's index once, not on every search

    @tool
    def search_annual_report(ticker: str, query: str) -> list[dict]:
        """Search a company's latest annual report and return the 4 most relevant passages
        with their page numbers. Use specific queries, e.g. 'revenue growth FY26',
        'operating margin', 'attrition', 'key risks', 'order book', 'outlook'.
        ticker is the short name used when the report was ingested, e.g. 'TCS'."""
        t = ticker.upper().replace(".NS", "")
        if t not in retrievers:
            retrievers[t] = get_retriever(t, kind)
        hits = retrievers[t].search(query, k=4)
        # cut each passage so 4 of them stay small (free-tier token limits)
        return [{"page": h["page"], "text": h["text"][:900]} for h in hits]

    return [search_annual_report]


SYSTEM = """You are a sell-side equity research analyst covering Indian companies.
You can only learn about the company through the search_annual_report tool.

Rules:
- Search 4 to 6 times with different queries before you decide. Cover: revenue growth,
  profitability or margins, balance sheet or debt, cash flow, key risks, and management's outlook.
- Every number and claim you use must come from a passage the tool returned, and you must
  give that passage's page number. If you could not find something, say so. Never fill gaps
  from memory.
- Annual reports are written by management, so they sound positive. Look for the risks section
  and be balanced.
-Run at most 3–4 focused searches before producing the final FundamentalReport. Do not repeat similar queries."""


# ---------- checking the agent's homework ----------

def check_citations(report: FundamentalReport, trace: list) -> list[str]:
    """Flag any cited page that the agent never actually retrieved.

    If a claim cites page 88 but no search ever returned page 88, the model made it up.
    """
    seen_pages = set()
    for step in trace:
        if isinstance(step["result"], list):
            seen_pages |= {r.get("page") for r in step["result"] if isinstance(r, dict)}
    problems = []
    for f in report.strengths + report.risks:
        if f.page not in seen_pages:
            problems.append(f"Page {f.page} was never retrieved: '{f.claim[:80]}'")
    return problems


def analyse(ticker: str, kind: str = "bm25", verbose: bool = True):
    question = (f"Write a fundamental analysis of {ticker.upper()} based on its annual report. "
                f"Use ticker '{ticker.upper()}' when you call the tool.")
    report, trace = run_agent(get_llm(), make_tools(kind), SYSTEM, question,
                              FundamentalReport, max_steps=6, verbose=verbose)
    return report, trace


if __name__ == "__main__":
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker", nargs="?", default="TCS")
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid"])
    args = ap.parse_args()

    print(f"Analysing {args.ticker} with {args.retriever} retrieval...\n")
    report, trace = analyse(args.ticker, args.retriever)
    print("\n" + report.model_dump_json(indent=2))

    problems = check_citations(report, trace)
    print(f"\n{len(trace)} searches made.")
    if problems:
        print("CITATION PROBLEMS (the model cited pages it never saw):")
        for p in problems:
            print("  -", p)
    else:
        print("All cited pages were actually retrieved. Still open the PDF and check 5 of them yourself.")

    out_dir = REPO_ROOT / "week2" / "outputs"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{args.ticker.upper()}_{args.retriever}.json"
    out.write_text(json.dumps({"report": report.model_dump(), "citation_problems": problems,
                               "searches": [s["args"] for s in trace]}, indent=2), encoding="utf-8")
    print(f"Saved to {out.relative_to(REPO_ROOT)}")
