# Financial Reports Assistant - multi-modal RAG chatbot

A retrieval-augmented chatbot that answers questions about a set of financial reports (text PDFs, scanned pages, images) and shows the **document and page** behind every answer.

**Live URL:** `TODO - paste your https://<project>.vercel.app link here`

```
 data/*.pdf|png|jpg
        |
        v   ingest.py  (runs locally, once)
 detect type -> PyMuPDF text | Tesseract OCR -> clean -> chunk (text + tables)
        -> Gemini embeddings -> ChromaDB (local) -> export to index_data/
                                                         |  deployed with the app
        browser <-> public/index.html <-> api/index.py (Vercel, FastAPI)
                         question -> embed -> cosine search (numpy) -> context -> Gemini -> answer + sources
```

## Approach and design decisions

| Step | Choice | Why |
|---|---|---|
| File-type detection | Per **page**, not per file | One PDF can mix text pages and scanned pages. A page with < 100 characters of extractable text is treated as scanned. |
| Text PDFs | PyMuPDF direct extraction | Exact numbers, no OCR errors, fast. |
| Scanned pages / PNG / JPEG | Tesseract (`--psm 6`, 200 dpi) | Free, runs locally, uses no API quota. `psm 6` keeps table rows on one line. |
| Pages that are mostly a picture (infographics, charts) | Direct text **plus** OCR of the page, merged (`document_type = mixed`) | Chart/infographic text is often only in the image. |
| Tables | Detected with PyMuPDF and stored as extra **markdown table chunks**; long tables are split by rows with the header repeated | Flat text extraction scrambles columns of a balance sheet; a markdown grid keeps "line item / this year / last year" aligned. |
| Chunking | ~1000 chars, 150 overlap, line-aware; one overview chunk per file | Overview chunk answers "what is this document about?". |
| Cleaning | Whitespace/control characters only | Numbers, symbols and short lines are data in financial statements - never stripped. |
| Embeddings | Gemini `gemini-embedding-001`, 768 dims (documents: `RETRIEVAL_DOCUMENT`, questions: `RETRIEVAL_QUERY`) | Same model for ingestion and queries; a hosted API keeps the Vercel function small. |
| Vector store | **ChromaDB** locally; exported to a **file-based index** (`index_data/vectors.npy` + `chunks.json`) deployed with the app | Allowed by the brief; no extra service, no cold-start server, and the deployed bundle needs only numpy. |
| Metadata per chunk | `source_document`, `page_number`, `document_type` (`text` / `ocr` / `mixed`), `chunk_kind` (`text` / `table` / `overview`) | Used for citations, and for restricting search when a question names a file. |
| Generation | Gemini `gemini-2.5-flash`, temperature 0.1, prompt forces answers from context only with inline `[file, p. N]` citations | Reduces hallucination; the UI highlights the pages the model actually cited and lists other retrieved pages separately. |
| Conversation memory | Browser keeps the last 6 messages and sends them with each request; short follow-ups are searched together with the previous question | Backend stays stateless (serverless-friendly). |
| Error handling | Retries with back-off; distinct handling of per-minute vs daily quota; HTTP 429/502/503 with readable messages in the UI; missing index -> 503 | |

### Challenge: a tiny free-tier embedding quota
The free key allows only ~100 embedding requests per day, and the reports are large (~850 chunks per 170-page report). The pipeline is built around that:
* chunks are embedded in **batches of 50** per request;
* every returned vector is written to `embeddings_cache.json` immediately;
* `python ingest.py` stops cleanly after `EMBED_DAILY_BUDGET` (85) requests - **run it again the next day** and it continues where it stopped; finished files are skipped via a SHA-256 manifest;
* chunk ids are content hashes, so a previously built index (`rag_index.zip`) is reused with **zero** API calls;
* if a per-minute token limit is hit, the batch size is halved automatically.

At query time the chatbot uses 1 embedding request + 1 generation request per question.

## Repository layout

```
api/index.py          FastAPI app = the Vercel serverless function (+ serves UI when run locally)
public/index.html     chat UI (vanilla JS, no build step)
rag/config.py         all settings
rag/extract.py        file-type detection, PyMuPDF, Tesseract OCR            (ingestion only)
rag/chunking.py       cleaning + table-aware chunking
rag/pipeline.py       embedding, caching, ChromaDB, quota budget             (ingestion only)
rag/index.py          export Chroma -> numpy index; load + cosine search     (deployed)
rag/qa.py             retrieval, context building, generation, citations     (deployed)
rag/gemini.py         Gemini wrapper with retry/quota handling               (both)
ingest.py             CLI: build / extend the index
ask.py                CLI: ask questions, run sample questions
index_data/           exported index (commit this - it is what Vercel serves)
tests/                offline unit + API tests
```

## Run locally

**Prerequisites:** Python 3.10+, the [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) binary
(Windows: UB Mannheim installer; macOS: `brew install tesseract`; Linux: `sudo apt install tesseract-ocr`),
and a free key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-ingest.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env   -> then put your key in .env
```
On Windows, if Tesseract is not on PATH, set `TESSERACT_CMD` in `.env`.

### 1. (Optional) reuse an index you already built
Unzip `rag_index.zip` into the project root so that `chroma_db/`, `embeddings_cache.json` and `ingested_files.json` sit next to `ingest.py`. Keep the original PDF file names.

### 2. Ingest
Put all documents in `data/`, then:
```bash
python ingest.py
```
It prints what it processed and writes `index_data/`. If it reports the daily budget was used, run it again tomorrow - nothing is lost. The chatbot works with whatever is indexed so far.

### 3. Ask / test
```bash
python ask.py "What company is report_xyz.pdf about?"
python ask.py --samples            # runs sample_questions.txt -> sample_answers.md
pytest                             # offline tests, no API key needed
uvicorn api.index:app --reload     # chatbot at http://127.0.0.1:8000
```

## Deploy to Vercel (free Hobby plan)

1. Make sure `index_data/` exists and is **committed** (`git add index_data`). PDFs, `chroma_db/` and the cache are git-ignored on purpose.
2. Push the project to GitHub.
3. On vercel.com: **Add New -> Project -> import the repo**. No build settings are needed (`vercel.json` configures the function and includes `index_data/`).
4. **Settings -> Environment Variables:** add `GOOGLE_API_KEY` (optionally `LLM_MODEL`, `EMBED_MODEL` - the embed model must match the one used for ingestion). Redeploy.
5. Open the URL; `/api/health` should show the number of chunks and documents.

Alternative: `npm i -g vercel`, then `vercel --prod` in the project folder.

After ingesting more files later: run `python ingest.py`, commit the updated `index_data/`, push - Vercel redeploys automatically.

## Answers to the four sample questions

Generated with `python ask.py --samples` on the indexed dataset (`sample_questions.txt`).

`TODO - run the command above and paste the contents of sample_answers.md here (answers plus the source file/page lines).`

## Known limitations

* Charts are only understood through the text OCR can read from them; no vision model is used (to save quota).
* OCR can misread digits in poor scans - answers cite the page so numbers can be verified.
* Brute-force cosine search over a numpy matrix is plenty for ~10-15k chunks; a much larger corpus would call for a real vector DB (Chroma Cloud, pgvector).
* The chat is stateless server-side; refreshing the page starts a new conversation.

## AI usage
See [AI_USAGE.md](AI_USAGE.md).
