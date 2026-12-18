# Financial Reports Assistant - multi-modal RAG chatbot

A retrieval-augmented chatbot that answers questions about a set of financial reports (text PDFs, scanned pages, images) and shows the **document and page** behind every answer.

**Live URL:**https://financial-jwatx0qqb-rani-s-projects1.vercel.app/

```
 data/*.pdf|png|jpg
        |
        v   ingest.py  (runs locally; no API key or internet needed)
 detect type -> PyMuPDF text | Tesseract OCR -> clean -> chunk (text + tables)
        -> local embeddings (TF-IDF + SVD) -> ChromaDB -> export to index_data/
                                                              |  deployed with the app
        browser <-> public/index.html <-> api/index.py (Vercel, FastAPI)
              question -> hybrid search (BM25 + vectors) -> context -> Gemini -> answer + sources
```

## Approach and design decisions

| Step | Choice | Why |
|---|---|---|
| File-type detection | Per **page**, not per file | One PDF can mix text pages and scanned pages. A page with < 100 characters of extractable text is treated as scanned. |
| Text PDFs | PyMuPDF direct extraction | Exact numbers, no OCR errors, fast. |
| Scanned pages / PNG / JPEG | Tesseract (`--psm 6`, 200 dpi) | Free, runs locally, no API quota. `psm 6` keeps table rows on one line. |
| Pages that are mostly a picture (infographics, charts) | Direct text **plus** OCR of the page, merged (`document_type = mixed`) | Chart/infographic text is often only in the image. |
| Tables | Detected with PyMuPDF and stored as extra **markdown table chunks**; long tables are split by rows with the header repeated | Flat text extraction scrambles the columns of a balance sheet; a markdown grid keeps "line item / this year / last year" aligned. |
| Chunking | ~1000 chars, 150 overlap, line-aware; one overview chunk per file | The overview chunk answers "what is this document about?". |
| Cleaning | Whitespace/control characters only | Numbers, symbols and short lines are data in financial statements - never stripped. |
| Embeddings | **Local LSA embeddings**: TF-IDF + truncated SVD (256 dims), trained on the ingested documents | Needs no API, key, quota or model download, so ingestion of any number of large PDFs is free and unlimited. The same code embeds chunks (ingestion) and questions (runtime), using numpy only. |
| Vector store | **ChromaDB** locally; exported to a **file-based index** (`index_data/`) deployed with the app | Allowed by the brief; no extra service, and the deployed bundle needs only numpy. |
| Retrieval | **Hybrid**: 0.7 x BM25 keyword score + 0.3 x vector cosine similarity; bigrams reward exact phrases like "total liabilities" | Financial questions hinge on exact line-item names, which keyword search finds reliably; vectors add robustness to wording. |
| Metadata per chunk | `source_document`, `page_number`, `document_type` (`text` / `ocr` / `mixed`), `chunk_kind` (`text` / `table` / `overview`) | Used for citations, and for restricting search when a question names a file (e.g. "report_xyz.pdf"). |
| Generation | Gemini (`gemini-3.5-flash-lite`), temperature 0.1; prompt forces answers from the context only, with inline `[file, p. N]` citations | Reduces hallucination; the UI highlights the pages the model actually cited and lists other retrieved pages separately. |
| Conversation memory | Browser keeps the last 6 messages and sends them with each request; short follow-ups are searched together with the previous question | Backend stays stateless (serverless-friendly). |
| Error handling | Retries with back-off; daily vs per-minute quota handled separately; HTTP 429/502/503 with readable messages in the UI; missing index -> 503 | |

### Challenges and decisions
* **Embedding quota.** A first Colab prototype used Gemini embeddings (`gemini-embedding-001`) and worked, but the free key allowed only ~100 embedding requests per day, which is not enough for 14 large reports (~850 chunks each). Rather than spread ingestion over many days, embeddings were moved to a local, deterministic method (LSA). Gemini is now used only to write the final answer.
* **Trade-off.** LSA is a classical embedding: weaker at deep semantic paraphrase than a neural model, which is why retrieval is hybrid with BM25 and weighted towards exact keyword matches. The embedding step is isolated in `rag/index.py`; a neural model could replace it without touching the rest.
* **Retrieval tuning.** A first version merged rankings with reciprocal-rank fusion, which pushed down chunks that only keyword search found. Testing against the real report showed long questions ("List the total liabilities as at 31st March 2018 from the balance sheet...") losing the balance-sheet page, so the final version uses weighted score fusion, phrase bigrams and removes file names from the keyword query.
* **OCR cost.** OCR and table detection are the slow steps, so results are cached per file (`extract_cache/`) and files are processed in parallel.

## Repository layout

```
api/index.py          FastAPI app = the Vercel serverless function (+ serves the UI when run locally)
public/index.html     chat UI (vanilla JS, no build step)
rag/config.py         all settings
rag/extract.py        file-type detection, PyMuPDF, Tesseract OCR            (ingestion only)
rag/chunking.py       cleaning + table-aware chunking
rag/text.py           tokenizer shared by indexing and querying
rag/pipeline.py       parallel extraction, embedding, ChromaDB, export       (ingestion only)
rag/index.py          LSA embeddings, BM25, hybrid search, index load        (deployed)
rag/qa.py             retrieval, context building, generation, citations     (deployed)
rag/gemini.py         Gemini call with retry/quota handling                  (deployed)
ingest.py             CLI: build the index from data/
ask.py                CLI: ask questions, run sample questions
index_data/           exported index (commit this - it is what Vercel serves)
tests/                offline unit + API tests
```

## Run locally

**Prerequisites:** Python 3.10-3.12, the [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) program
(Windows: UB Mannheim installer; macOS: `brew install tesseract`; Linux: `sudo apt install tesseract-ocr`),
and a free key from [Google AI Studio](https://aistudio.google.com/apikey) (used only to generate answers).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-ingest.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env   -> then put your key in .env
```
On Windows, if Tesseract is not on PATH, set `TESSERACT_CMD` in `.env`.

### 1. Ingest
Put all documents in `data/`, then:
```bash
python ingest.py
```
This extracts/OCRs every file (in parallel), builds the embeddings, fills ChromaDB and writes `index_data/`. It needs no internet and no API key. Add or change documents any time and run it again - OCR results of unchanged files are reused.

### 2. Ask / test
```bash
python ask.py "What company is report_xyz.pdf about?"
python ask.py --samples            # runs sample_questions.txt -> sample_answers.md
pytest                             # offline tests, no API key needed
uvicorn api.index:app --reload     # chatbot at http://127.0.0.1:8000
```

## Deploy to Vercel (free Hobby plan)

1. Make sure `index_data/` exists and is **committed** (`git add index_data`). PDFs, `chroma_db/` and `extract_cache/` are git-ignored on purpose.
2. Push the project to GitHub.
3. On vercel.com: **Add New -> Project -> import the repo**. Set **Application Preset** to **Other** (`vercel.json` configures the function and includes `index_data/`).
4. **Settings -> Environment Variables:** add `GOOGLE_API_KEY` (optionally `LLM_MODEL`). Redeploy.
5. Open the URL; `/api/health` should show the number of chunks and documents.

After ingesting more files later: run `python ingest.py`, commit the updated `index_data/`, push - Vercel redeploys automatically.

## Answers to the four sample questions

Generated with `python ask.py --samples` on the indexed dataset (`sample_questions.txt`).

# Sample answers

## What was the profit for the year (net profit) of Adani Green Energy in agel_FY25.pdf?

Based on the provided report, the net profit (profit for the year) of Adani Green Energy Limited is:

* **FY 2024-25:** ` 2,001 Crore [agel_FY25.pdf, p. 82]
* **Previous financial year (FY 2023-24):** ` 1,260 Crore [agel_FY25.pdf, p. 82]

The difference between the two financial years is ` 741 Crore.

**Sources used:** agel_FY25.pdf p.82 (text)

## List the total liabilities from the balance sheet in agel_FY18.pdf.

Based on the provided excerpts from `agel_FY18.pdf`, the total liabilities are:

* **Standalone Balance Sheet** (for the company):
  * As at 31st March, 2018: **` 2,92,025.91 Lakhs** [agel_FY18.pdf, p. 58]
  * As at 31st March, 2017: **` 55,724.48 Lakhs** [agel_FY18.pdf, p. 58]
  * Difference (2018 vs 2017): An increase of **` 2,36,301.43 Lakhs**

* **Consolidated Balance Sheet** (for the group):
  * As at 31st March, 2018: **` 10,82,256.18 Lakhs** [agel_FY18.pdf, p. 100]
  * As at 31st March, 2017: **` 4,95,697.34 Lakhs** [agel_FY18.pdf, p. 100]
  * Difference (2018 vs 2017): An increase of **` 5,86,558.84 Lakhs**

**Sources used:** agel_FY18.pdf p.58 (text), agel_FY18.pdf p.100 (text)

## Compare the net cash from operating activities for FY 2017-18 and FY 2016-17 in agel_FY18.pdf.

Based on the provided report, the net cash from operating activities (consolidated and standalone) for FY 2017-18 and FY 2016-17 is as follows:

**Consolidated Net Cash Generated from Operating Activities:**
* For the year ended 31st March, 2018: ` 30,082.08 Lakhs [agel_FY18.pdf, p. 103]
* For the year ended 31st March, 2017: ` 2,778.28 Lakhs [agel_FY18.pdf, p. 103]
* Difference: ` 27,303.80 Lakhs (an increase of ` 27,303.80 Lakhs)

**Standalone Net Cash Used in Operating Activities:**
* For the year ended 31st March, 2018: ` (11,560.39) Lakhs [agel_FY18.pdf, p. 61]
* For the year ended 31st March, 2017: ` (2,373.78) Lakhs [agel_FY18.pdf, p. 61]
* Difference: ` (9,186.61) Lakhs (an increase in cash outflow of ` 9,186.61 Lakhs)

**Sources used:** agel_FY18.pdf p.61 (text), agel_FY18.pdf p.103 (text)

## What company is the document waree_FY23.pdf about?

Based on the provided document, the company is Waaree Energies Limited [waree_FY23.pdf, p. 1].

**Sources used:** waree_FY23.pdf p.1 (mixed)


## Known limitations

* Charts are only understood through the text OCR can read from them; no vision model is used.
* OCR can misread digits in poor scans - answers cite the page so numbers can be verified.
* LSA embeddings are weaker than neural embeddings for paraphrased questions; hybrid keyword search compensates.
* Brute-force search over a numpy matrix is plenty for ~10-15k chunks; a much larger corpus would call for a real vector DB.
* The chat is stateless server-side; refreshing the page starts a new conversation.
* In very large reports (500+ pages) the exact total line of a statement may not be among the retrieved passages; every answer lists its source pages so the figures can be verified. Page numbers are PDF page numbers, not the numbers printed on the page.

## AI usage
See [AI_USAGE.md](AI_USAGE.md).
