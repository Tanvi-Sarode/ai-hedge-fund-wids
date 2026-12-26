# Week 2 Assignment: the Fundamental Analyst (agentic RAG over annual reports)

Read [`resources/week2.md`](../resources/week2.md) first. **Deadline: Sat 26 Dec 2026.**

This week you build the first real analyst in our firm. It reads a company's annual report (300+ pages), searches it like an analyst would, and writes a view with **page numbers for every claim**, so anyone can check it.

```
annual report PDF --> ingest.py --> chunks (with page numbers)
                                         |
                    BM25 search  /  dense (embedding) search  <-- you build this
                                         |
           fundamental_agent.py: the LLM decides what to search, reads, cites pages
                                         |
                FundamentalReport {stance, strengths, risks, pages} + citation check
```

## 0. Update
```bash
git pull
pip install -r requirements.txt      # new packages this week
```
If you forked the repo, sync your fork first (GitHub: "Sync fork"), then pull.

## Tasks

### 1. Get a report and ingest it (~1 hr)
- Pick **one NIFTY 50 company**. Try to pick a different one from your friends, so we have variety in Week 4.
- Download its latest annual report PDF (FY2025-26) from the company's Investor Relations page or from its page on nseindia.com. Save it in the `data/` folder (it's gitignored, so big PDFs never get pushed).
- Run:
  ```bash
  python week2/ingest.py --pdf data/<file>.pdf --ticker <NAME>      # e.g. --ticker TCS
  ```
- Open `data/<NAME>/chunks.jsonl` and actually read 10 random chunks. What happened to the tables? The headers and footers? Write it down.

### 2. Finish dense retrieval (~1.5 hrs)
- In `week2/retriever.py`, finish `DenseRetriever.embed` and `DenseRetriever.search`. BM25 is done for you, so read it first.
- Done when this passes:
  ```bash
  pytest tests/test_week2_retrieval.py -v
  ```
  (`test_rrf_stretch` will say SKIPPED. That's fine, it's the stretch goal.)

### 3. Measure, don't guess (~2 hrs)
- Copy `week2/eval_template.json` to `data/<NAME>/eval.json`. Delete the EXAMPLE rows and write **10 questions** about your report, each with the page number(s) where the answer is. Open the PDF yourself to find the pages. Make a mix:
  - 4 questions asking for an exact number (revenue, margin, dividend, headcount...)
  - 3 questions phrased in **different words** from the report (e.g. "how many people quit" when the report says "attrition")
  - 3 about risks or management's outlook
- Run:
  ```bash
  python week2/eval_retrieval.py <NAME> --kinds bm25 dense
  ```
- Which one wins? On which kind of question? Look at the misses it prints.

### 4. Run the analyst and check its homework (~1.5 hrs)
```bash
python week2/fundamental_agent.py <NAME> --retriever dense      # or bm25, whichever won
```
- The script already flags any page the model cited without ever retrieving it.
- That's not enough. **Open the PDF and check 5 of its claims yourself.** Is the number right? Is it from the right year? Is it the consolidated or standalone figure?
- The output is saved in `week2/outputs/`. Commit it.

### 5. Write `week2/notes.md` (half to one page)
- What chunking broke (tables? footers? two-column pages?)
- Your eval table: hit@5 and MRR for bm25 vs dense, and one sentence on why the winner won
- Citation check: how many of your 5 claims were fully correct, and one example where it went wrong
- One idea to make it better

## Stretch (pick any)
- **Hybrid search:** finish `reciprocal_rank_fusion` in `retriever.py`, then run eval with `--kinds bm25 dense hybrid`.
- **Contextual chunks:** before embedding, add a short header to every chunk ("TCS annual report FY26, page 142, section: Risk Management"). Does hit@5 go up?
- **Tables:** try `pdfplumber` for pages with tables and compare.
- **Chunk size:** re-ingest with `--chunk-size 600` and `--chunk-size 2000`. What happens to your eval?

## If something breaks
| Problem | Fix |
|---|---|
| `Can't find data/...pdf` | Run from the repo root, and check the file name (no spaces is easiest). |
| "almost no text came out" | It's a scanned PDF. Pick another company's report. |
| Groq `429` / `413` / rate limit | Wait a minute, or set `GROQ_MODEL=openai/gpt-oss-20b` in `.env`, or re-ingest with `--chunk-size 800`. |
| fastembed download hangs | First run downloads ~70 MB. On campus wifi it can be slow; try once on mobile data. |
| `No chunks for X` | Use the same `--ticker` name in every command. |
| `pip install` fails on `fastembed` / `onnxruntime` (Windows) | Install the Microsoft Visual C++ Redistributable (x64), restart, and install again. Still failing? Use Python 3.11 or 3.12 in your venv, or do this week on Colab. |
| A 300+ page PDF takes a while | Normal. `ingest.py` prints progress every 50 pages. |
| Dense search "hangs" the first time | It's embedding ~1,000 chunks, which takes 2–5 min on a laptop CPU. It prints progress and saves the result, so later runs are instant. |
| ₹ shows up as "H" or odd symbols in chunks | Some PDFs use custom fonts for ₹. Note it in your `notes.md`; search for "crore" instead. |

## Submit
Push `week2/` (your code, `notes.md`, `outputs/`) to your repo and share the link in the group. **Don't push the PDF or `.env`.**
