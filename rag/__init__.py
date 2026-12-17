"""Financial-document RAG: shared code for the ingestion pipeline and the chatbot API.

Import discipline: the modules used by the deployed API (config, gemini, index, qa)
only depend on numpy + google-genai, so the Vercel bundle stays small. Heavy
dependencies (PyMuPDF, Tesseract, ChromaDB) live in extract.py / pipeline.py and
are only imported by the local ingestion scripts.
"""
