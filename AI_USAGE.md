# AI Usage Declaration

> Draft - edit this so it accurately reflects how *you* used the tools.

## Tools
* **Claude (Anthropic)** - used as a coding assistant to design and write the pipeline, API, chat UI, tests and documentation, and to prototype the pipeline in a Google Colab notebook before turning it into this project.
* **Google Gemini API** (free tier) - runtime component of the system (embeddings + answer generation), not a development aid.

## Methodology
1. Gave the assistant the assignment document and one sample PDF, and asked for the pipeline described in the brief.
2. Built a **single-PDF Colab prototype first**, to validate extraction/OCR, chunking, embeddings, ChromaDB and the four sample question types before scaling.
3. Hit the free-tier embedding quota (~100 requests/day) with large PDFs; redesigned ingestion with large batches, an on-disk vector cache, a per-run request budget and resumable runs.
4. Turned the notebook into a modular project (extraction / chunking / embedding+storage / retrieval / generation separated), exported the Chroma data to a numpy file index for Vercel, and added tests.
5. Verified outputs: inspected how each page type was parsed, checked that chunk ids are identical between the notebook run and the project (so the earlier index is reused), ran offline tests, and checked answers against the source pages.

## Representative prompts
* "Build a simple multi-modal RAG system ... ingestion with OCR, chunking, embeddings in a vector store, retrieval + generation, chat UI on Vercel." (with the assignment attached)
* "First make it for Google Colab and for 1 PDF file, run it and check the results."
* "Make the complete project for VS Code, reuse the already built index so Gemini is not called that much - my quota is about 100 requests a day."
