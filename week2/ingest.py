"""Week 2, step 1: turn an annual report PDF into small searchable chunks.

Usage (run from the repo root):
    python week2/ingest.py --pdf data/TCS_AR_FY26.pdf --ticker TCS

This writes data/TCS/chunks.jsonl. Every chunk remembers its page number,
so the agent can cite "page 142" and you can check it.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def load_pdf_pages(pdf_path: str | Path) -> list[dict]:
    """Read the PDF and return [{"page": 1, "text": "..."}, ...]. Pages start at 1."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        sys.exit(f"Can't find {pdf_path}. Put the PDF inside the data/ folder and check the name.")
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # one broken page shouldn't kill the whole report
            text = ""
        pages.append({"page": i, "text": clean_text(text)})
        if i % 50 == 0:
            print(f"  read {i}/{len(reader.pages)} pages...")  # big reports take a minute or two
    if sum(len(p["text"]) for p in pages) < 1000:
        print("WARNING: almost no text came out. This PDF is probably scanned images. "
              "Pick a different report (most NIFTY 50 reports are fine).")
    return pages


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)      # join words broken across lines: "reve-\nnue"
    text = re.sub(r"[ \t]+", " ", text)          # squash repeated spaces
    text = re.sub(r"\n{3,}", "\n\n", text)       # squash big gaps
    return text.strip()


def chunk_pages(pages: list[dict], chunk_size: int = 1200, overlap: int = 200,
                min_chars: int = 80) -> list[dict]:
    """Split each page into overlapping chunks of about `chunk_size` characters.

    We chunk page by page (never across pages) so every chunk has exactly one page number.
    Overlap means a sentence cut at the end of one chunk also appears at the start of the next.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks = []
    for p in pages:
        text = p["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            # try to end on a sentence or line break instead of mid-word
            if end < len(text):
                cut = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
                if cut > start + chunk_size // 2:
                    end = cut + 1
            piece = text[start:end].strip()
            if len(piece) >= min_chars:
                chunks.append({"id": f"p{p['page']}_c{len(chunks)}", "page": p["page"], "text": piece})
            if end >= len(text):
                break
            start = end - overlap
    return chunks


def save_chunks(chunks: list[dict], ticker: str) -> Path:
    out_dir = DATA_DIR / ticker.upper()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "chunks.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return out


def load_chunks(ticker: str) -> list[dict]:
    path = DATA_DIR / ticker.upper() / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"No chunks for {ticker}. Run: python week2/ingest.py --pdf data/<file>.pdf --ticker {ticker.upper()}"
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from common.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, help="path to the annual report PDF")
    ap.add_argument("--ticker", required=True, help="short name, e.g. TCS (no .NS needed here)")
    ap.add_argument("--chunk-size", type=int, default=1200)
    ap.add_argument("--overlap", type=int, default=200)
    args = ap.parse_args()

    pages = load_pdf_pages(args.pdf)
    chunks = chunk_pages(pages, args.chunk_size, args.overlap)
    out = save_chunks(chunks, args.ticker)
    print(f"{len(pages)} pages -> {len(chunks)} chunks -> {out}")
    print("\nA random chunk, so you can see what the agent will read:\n")
    sample = chunks[len(chunks) // 2]
    print(f"[page {sample['page']}]\n{sample['text'][:600]}")
