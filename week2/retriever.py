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
            raise ValueError(
                "No chunks to search. Did ingest.py run properly?")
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
        # 1. Get the vectors from the model and turn them into a 2D array
        vectors = list(self.model.embed(texts))
        matrix = np.array(vectors, dtype=np.float32)

        # 2. Measure the length of each row (each chunk's vector)
        lengths = np.linalg.norm(matrix, axis=1, keepdims=True)

        # 3. Avoid dividing by zero if a row is all zeros
        lengths[lengths == 0] = 1.0

        # 4. Divide every row by its length so each vector has length 1
        return matrix / lengths

    def search(self, query: str, k: int = 5) -> list[dict]:
        # 1. Embed the query (embed expects a list, so wrap it and grab row 0)
        query_vector = self.embed([query])[0]

        # 2. Compute cosine similarity against every chunk
        scores = self.vectors @ query_vector

        # 3. Sort indices from highest score to lowest and take the top k
        best_indices = np.argsort(scores)[::-1][:k]

        # 4. Return the matching chunks with their scores attached
        results = []
        for i in best_indices:
            chunk = self.chunks[i].copy()
            chunk["score"] = float(scores[i])
            results.append(chunk)

        return results


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 5, c: int = 60) -> list[dict]:
    """STRETCH (Week 2): combine BM25 and dense results into one ranking.

    For every chunk, score = sum over lists of 1 / (c + rank), where rank starts at 1.
    Chunks that rank well in both lists end up on top. Return the top k chunk dicts.
    """
    scores: dict[str, float] = {}
    by_id: dict[str, dict] = {}

    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            cid = chunk["id"]
            by_id[cid] = chunk
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (c + rank)

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:k]
    return [{**by_id[cid], "score": scores[cid]} for cid in ranked_ids]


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
        print(
            f"\n--- page {r['page']} (score {r['score']:.3f}) ---\n{r['text'][:400]}")
