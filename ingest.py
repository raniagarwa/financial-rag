"""Run the ingestion pipeline: data/ -> extract/OCR -> chunk -> embed -> ChromaDB -> exported index.

    python ingest.py                  # index everything new in data/ (resumable, quota-aware)
    python ingest.py --max-requests 40
    python ingest.py --force          # ignore ingested_files.json (re-extract; cached vectors still reused)
"""
import argparse
import sys
from pathlib import Path

from rag import config
from rag.index import export_from_chroma
from rag.pipeline import get_collection, ingest_all

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252
ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, default=config.DATA_DIR)
ap.add_argument("--max-requests", type=int, default=None,
                help=f"max Gemini embedding requests this run (default {config.EMBED_DAILY_BUDGET})")
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

complete = ingest_all(args.data, force=args.force, max_requests=args.max_requests)
n = export_from_chroma(get_collection())
print(f"Exported {n} chunks to {config.INDEX_DIR}/ (this folder is what gets deployed).")
if not complete:
    print("Not everything is indexed yet - run `python ingest.py` again later (e.g. tomorrow).")
