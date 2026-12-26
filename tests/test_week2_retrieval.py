"""Auto-check for Week 2.   Run:  pytest tests/test_week2_retrieval.py -v

The dense tests download a small embedding model the first time (~70 MB).
"""
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "week2"))
from ingest import chunk_pages, clean_text  # noqa: E402
from retriever import BM25Retriever, DenseRetriever, reciprocal_rank_fusion  # noqa: E402

PAGES = [
    {"page": 1, "text": "Chairman's letter. We thank our shareholders for their continued trust."},
    {"page": 2, "text": "Revenue grew 8.4% year on year to Rs 2,55,324 crore, driven by BFSI and retail clients."},
    {"page": 3, "text": "Employee attrition fell to 13.3% as more people chose to stay with the company."},
    {"page": 4, "text": "Key risks include currency volatility, client concentration and data privacy regulation."},
    {"page": 5, "text": "Free cash flow was strong and the board declared a final dividend of Rs 30 per share."},
]


@pytest.fixture
def chunks():
    return chunk_pages(PAGES, chunk_size=300, overlap=50, min_chars=20)


def test_clean_text():
    assert clean_text("reve-\nnue  grew") == "revenue grew"


def test_chunks_keep_pages(chunks):
    assert {c["page"] for c in chunks} == {1, 2, 3, 4, 5}
    assert len({c["id"] for c in chunks}) == len(chunks), "chunk ids must be unique"


def test_long_page_is_split_with_overlap():
    long = [{"page": 9, "text": ("Margins improved. " * 200).strip()}]
    cs = chunk_pages(long, chunk_size=500, overlap=100)
    assert len(cs) > 3
    assert all(c["page"] == 9 and len(c["text"]) <= 500 for c in cs)


def test_bm25_finds_keyword(chunks):
    assert BM25Retriever(chunks).search("attrition", k=1)[0]["page"] == 3


def _dense(chunks):
    try:
        return DenseRetriever(chunks)
    except NotImplementedError:
        pytest.fail("DenseRetriever.embed is not done yet (week2/retriever.py)")


def test_dense_vectors_are_normalised(chunks):
    import numpy as np
    d = _dense(chunks)
    assert d.vectors.shape[0] == len(chunks)
    assert np.allclose(np.linalg.norm(d.vectors, axis=1), 1, atol=1e-4)


def test_dense_understands_meaning(chunks):
    # no word overlap with the attrition chunk; BM25 would struggle here
    d = _dense(chunks)
    res = d.search("how many workers left the company this year", k=3)
    assert "score" in res[0] and res[0]["score"] >= res[1]["score"] >= res[2]["score"]
    assert 3 in [r["page"] for r in res], "The attrition page should be in the top 3"


def test_rrf_stretch():
    a = [{"id": "x", "page": 1}, {"id": "y", "page": 2}]
    b = [{"id": "y", "page": 2}, {"id": "z", "page": 3}]
    try:
        out = reciprocal_rank_fusion([a, b], k=2)
    except NotImplementedError:
        pytest.skip("Stretch goal not attempted")
    assert out[0]["id"] == "y", "y is in both lists, so it should win"
