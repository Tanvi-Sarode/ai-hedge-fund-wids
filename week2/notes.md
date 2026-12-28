
## 1. What chunking broke
* Tables: Flattened into plain text, cutting off column headers and row labels across chunks.
* Headers & footers: were repeated on every page making the chunks longer
* Layouts & charts: Two-column pages were joined horizontally, and charts lost their visual structure.
* **Encoding:** The `₹` symbol got corrupted into `J`or 'I'.

## 2. Retrieval evaluation

| Retriever | hit@5 | MRR |
| :--- | :---: | :---: |
| **BM25** | 30.0% | 0.158 |
| **Dense** | **60.0%** | **0.525** |

Dense won because most questions used different wording from the report, while BM25 only did better on exact financial terms.

## 3. Citation check
* Result: 4/5 correct
* Wrong claim (Page 183): It claimed Maruti Suzuki has ~₹287 bn in net debt, likely because it read a flattened balance sheet and treated all financial liabilities as debt while ignoring liquid investments.

## 4. One idea to make it better
Use a table- and layout-aware PDF parser (like `pdfplumber` or Docling) to remove repeated headers/footers and keep tables intact as Markdown with their headers attached.

## 5. Stretch goals: `pdfplumber` and Hybrid

| Setup | BM25 | Dense | Hybrid |
| :--- | :---: | :---: | :--- |
| `pdfplumber` (no duplicates) | 50% (0.303) | 50% (0.203) | **50% (0.303)** |

* `pdfplumber` boosted BM25 (30% → 50%) with cleaner tables, though Markdown syntax slightly diluted Dense embeddings. 
* Kept both `pdfplumber` and Hybrid so the LLM reads clean tables while retrieval balances keywords and meaning.