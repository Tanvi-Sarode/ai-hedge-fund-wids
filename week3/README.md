# Week 3 Assignment: Technical and Sentiment Analysts, as MCP servers

Read [`resources/week3.md`](../resources/week3.md) first. **Deadline: Sat 2 Jan 2027.**

Two more analysts join the firm. This time their tools live in **MCP servers**: small programs that expose tools in a standard format, so *any* AI app can use them (our agent today, Claude Desktop or Cursor tomorrow). This is how agent tools are built in industry right now.

```
technical_server.py (MCP)  --> get_technical_snapshot  --+
                                                         +--> analysts.py --> TechnicalView
sentiment_server.py (MCP)  --> get_news_headlines     --+                --> SentimentView
```

## 0. Update
```bash
git pull
pip install -r requirements.txt
```

## Tasks

### 1. Write the indicators yourself (~1.5 hrs)
- In `week3/indicators.py`, SMA, EMA and Bollinger Bands are done. **RSI and MACD are yours.** The docstrings give the exact recipe.
- Done when this passes with no failures:
  ```bash
  pytest tests/test_week3_indicators.py -v
  ```
  The tests compare your numbers with known correct values, so if they pass, your indicators are right.
- No `ta`, `pandas_ta` or `talib`. The point is to know what the number means.

### 2. Check the servers work, without any LLM (~30 min)
```bash
python week3/try_servers.py                                  # TCS by default
python week3/try_servers.py RELIANCE.NS "Reliance Industries"
```
You should see the tool list, a technical snapshot, and a list of headlines. If this works, your servers are fine.

Optional, if you have Node.js: open the official MCP Inspector and click around your server:
```bash
npx @modelcontextprotocol/inspector python week3/technical_server.py
```

### 3. Add your own tool (~1 hr)
- In `technical_server.py`, add **one** new tool with `@mcp.tool()` (ideas are in the TODO comment there).
- Write a clear docstring. The LLM only sees the name and docstring, and that's how it decides when to call it.
- Run `try_servers.py` again. Your tool appears in the list **without changing anything in `analysts.py`**. That's the point of MCP.
- Add one line to `TECH_SYSTEM` in `analysts.py` telling the analyst about the new signal.

### 4. Run both analysts on 3 stocks (~1 hr)
```bash
python week3/analysts.py TCS.NS "Tata Consultancy Services"
```
- Use your Week 2 company plus two others (try one bank and one non-IT company).
- The script checks the Sentiment Analyst for **invented headlines** and **wrong averages**. Note anything it flags.
- Outputs are saved in `week3/outputs/`. Commit them.

### 5. Break it on purpose (~30 min)
- A ticker that doesn't exist. A small company with almost no news. A company with a common-word name (try "Titan").
- Does the agent admit it doesn't know, or does it make up a view? Write down what happened.

### 6. Write `week3/notes.md` (half to one page)
- For your 3 stocks: technical signal vs sentiment signal. Do they agree? Which would you trust more for a 1-month view, and why?
- What the checker flagged, and what broke in task 5
- **Look-ahead bias** (read the Glasserman and Lin abstract in the resources): if we later backtest this on 2023 news with an LLM that was trained on data up to 2025, why are the results too good to be true? How could we avoid it in Week 5?

## Stretch (pick any)
- **FinBERT vs LLM:** score the same headlines with `ProsusAI/finbert` (Hugging Face) and compare with the LLM's scores. Where do they disagree?
- **Anonymise:** replace the company name in headlines with "Company X" before scoring (the trick from the Glasserman paper). Do the scores change?
- **Use your server elsewhere:** connect `technical_server.py` to any MCP client you use (Claude Desktop, Cursor, VS Code) and ask it about a stock.

## If something breaks
| Problem | Fix |
|---|---|
| `NotImplementedError: Finish rsi` | Task 1 isn't done yet. The snapshot still works, just without RSI/MACD. |
| Server hangs or "connection closed" | You added a `print()` inside a server file. Servers talk over stdout, so use `log()` instead. |
| `asyncio.run() cannot be called from a running event loop` | You're in Jupyter/Colab. Use `await main("TCS.NS", "Tata Consultancy Services")` instead. |
| `No price data for X.NS` | Check the ticker on finance.yahoo.com (e.g. `M&M.NS`, `BAJAJ-AUTO.NS`). |
| 0 headlines | Use the full company name and pass the ticker (it falls back to Yahoo news), or try `days=14`. Google News sometimes blocks very fast repeated calls, so wait a minute. |
| `UnicodeEncodeError` on Windows | Shouldn't happen any more (we force UTF-8). If it does, run `set PYTHONIOENCODING=utf-8` first. |
| Groq rate limit | Same as Week 2: wait, or use `openai/gpt-oss-20b`. |

## Submit
Push `week3/` (code, `notes.md`, `outputs/`) to your repo and share the link in the group.
