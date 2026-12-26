# Week 2 Resources: RAG, embeddings and reading an annual report

Expected time: **6 to 8 hours** of reading and watching, plus the assignment. Go in order.

## Part A: What RAG is and why agents do it better (~1.5 hrs)
- **Build a RAG agent with LangChain:** https://docs.langchain.com/oss/python/langchain/rag. Read the overview and the difference between a **2-step RAG chain** (always search once, then answer) and a **RAG agent** (the model decides when and what to search). We're building the second kind.
- **LangChain retrieval concepts:** https://docs.langchain.com/oss/python/langchain/retrieval. Loaders, splitters, embeddings, vector stores. We write the simple versions of these ourselves so nothing is a black box.

## Part B: Two ways to search (~2 hrs)
- **Keyword search, BM25:** https://en.wikipedia.org/wiki/Okapi_BM25. Just get the idea: rare words that appear often in a chunk score high. Then read `BM25Retriever` in `week2/retriever.py`.
- **Embeddings, the intuition:** *The Illustrated Word2vec*, Jay Alammar: https://jalammar.github.io/illustrated-word2vec/. Words (and sentences) become vectors, and similar meaning means vectors pointing the same way.
- **Sentence embeddings in practice:** https://sbert.net. Read "Semantic Search" and see why we normalise vectors and use cosine similarity.
- **fastembed** (the library we use, runs on CPU): https://github.com/qdrant/fastembed
- **MTEB leaderboard** (how embedding models are compared): https://huggingface.co/spaces/mteb/leaderboard. Find `bge-small-en-v1.5` and see where it stands against the big ones.

## Part C: Why finance RAG is hard (~1 hr)
- **FinanceBench** (Islam et al., 2023): https://arxiv.org/abs/2311.11944. Read the abstract and look at the examples. Even a strong model with a retrieval system got most questions wrong or refused. Our eval script in this week is a tiny version of this paper.
- **Lost in the Middle** (Liu et al., 2023): https://arxiv.org/abs/2307.03172. Abstract only. Models pay less attention to the middle of a long context, which is one reason we give the agent 4 chunks at a time and not 50.

## Part D: Reading an annual report like an analyst (~1.5 hrs)
- **Zerodha Varsity, Fundamental Analysis:** https://zerodha.com/varsity/module/fundamental-analysis/. If you skipped them in Week 1, read the chapters on the annual report and on the P&L, balance sheet and cash flow.
- Open your company's annual report and find these 5 sections before you write any code: *Management Discussion & Analysis*, *Risk Management*, *Consolidated P&L*, *Consolidated Balance Sheet*, *Cash Flow Statement*. Note their page numbers. You'll need them for your eval questions.
- Where to get reports: the company's Investor Relations page, or the company's page on https://www.nseindia.com (look for "Annual Reports").

Assignment: [`week2/README.md`](../week2/README.md)
