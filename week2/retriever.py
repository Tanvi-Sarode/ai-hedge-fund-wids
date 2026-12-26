"""Week 2, step 2: find the chunks that answer a question.

Two ways to search:
  - BM25 (keyword search). Done for you. Works offline, no model download.
  - Dense (embedding search). TODO for you.
Then compare them with eval_retrieval.py and see which one actually works better
on a real annual report.
"""
import re
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

sys.path.append(str(Path(__file__).resolve().parent))
from ingest import DATA_DIR, load_chunks  # noqa: E402


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Keyword search. Good at exact terms like 'attrition', 'EBITDA', 'FY26'."""

    def __init__(self, chunks: list[dict]):
        if not chunks:
            raise ValueError("No chunks to search. Did ingest.py run properly?")
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query: str, k: int = 5) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


class DenseRetriever:
    """Embedding search. Good at meaning: 'how many people left' finds 'attrition'.

    We use fastembed (small, runs on CPU, no torch needed). The model downloads
    once (~70 MB) the first time you run it.
    """

    MODEL_NAME = "BAAI/bge-small-en-v1.5"

    def __init__(self, chunks: list[dict], ticker: str | None = None):
        self.chunks = chunks
        self.cache = DATA_DIR / ticker.upper() / "embeddings.npy" if ticker else None
        self._model = None
        if self.cache and self.cache.exists():
            self.vectors = np.load(self.cache)
            if len(self.vectors) != len(chunks):  # chunks changed since we cached
                self.vectors = self._build()
        else:
            self.vectors = self._build()

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(self.MODEL_NAME)
        return self._model

    def _build(self, batch: int = 64) -> np.ndarray:
        texts = [c["text"] for c in self.chunks]
        if len(texts) > batch:
            print(f"Embedding {len(texts)} chunks. A full annual report takes ~2-5 min on a laptop CPU, "
                  "only the first time (it's saved after).")
        parts = []
        for i in range(0, len(texts), batch):
            parts.append(self.embed(texts[i:i + batch]))
            if len(texts) > batch:
                print(f"  {min(i + batch, len(texts))}/{len(texts)}")
        vectors = np.vstack(parts)
        if self.cache:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(self.cache, vectors)
        return vectors

    def embed(self, texts: list[str]) -> np.ndarray:
        """TODO (Week 2): return a numpy array of shape (len(texts), dim).

        Steps:
          1. self.model.embed(texts) gives you a generator of vectors. Turn it into a 2D np.array.
          2. Normalise every row to length 1 (divide by its L2 norm), so that a plain
             dot product = cosine similarity. Watch out for dividing by zero.
        """
        raise NotImplementedError("Finish DenseRetriever.embed in week2/retriever.py")

    def search(self, query: str, k: int = 5) -> list[dict]:
        """TODO (Week 2): embed the query, score every chunk, return the top k.

        Return the same format as BM25Retriever.search: a list of chunk dicts
        with an extra "score" key, best first.
        Hint: self.vectors @ query_vector gives one score per chunk.
        """
        raise NotImplementedError("Finish DenseRetriever.search in week2/retriever.py")


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 5, c: int = 60) -> list[dict]:
    """STRETCH (Week 2): combine BM25 and dense results into one ranking.

    For every chunk, score = sum over lists of 1 / (c + rank), where rank starts at 1.
    Chunks that rank well in both lists end up on top. Return the top k chunk dicts.
    """
    raise NotImplementedError("Stretch goal: implement reciprocal_rank_fusion")


def get_retriever(ticker: str, kind: str = "bm25"):
    """kind is 'bm25', 'dense' or 'hybrid'."""
    chunks = load_chunks(ticker)
    if kind == "bm25":
        return BM25Retriever(chunks)
    if kind == "dense":
        return DenseRetriever(chunks, ticker)
    if kind == "hybrid":
        bm25, dense = BM25Retriever(chunks), DenseRetriever(chunks, ticker)

        class Hybrid:
            def search(self, query, k=5):
                return reciprocal_rank_fusion([bm25.search(query, 20), dense.search(query, 20)], k=k)
        return Hybrid()
    raise ValueError("kind must be 'bm25', 'dense' or 'hybrid'")


if __name__ == "__main__":
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from common.console import utf8_console
    utf8_console()
    # quick manual test: python week2/retriever.py TCS "employee attrition rate"
    ticker = sys.argv[1] if len(sys.argv) > 1 else "TCS"
    query = sys.argv[2] if len(sys.argv) > 2 else "revenue growth"
    kind = sys.argv[3] if len(sys.argv) > 3 else "bm25"
    for r in get_retriever(ticker, kind).search(query, k=3):
        print(f"\n--- page {r['page']} (score {r['score']:.3f}) ---\n{r['text'][:400]}")
