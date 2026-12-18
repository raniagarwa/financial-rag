"""Run the ingestion pipeline: data/ -> extract/OCR -> chunk -> embed -> ChromaDB -> index_data/.

    python ingest.py               # processes every file in data/ (OCR results are cached per file)
    python ingest.py --workers 2   # fewer parallel OCR processes
    python ingest.py --force       # ignore the extraction cache and redo OCR
"""
import argparse
import sys
from pathlib import Path

from rag import config


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=config.DATA_DIR)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    from rag.pipeline import build_index
    build_index(args.data, workers=args.workers, force=args.force)


if __name__ == "__main__":      # guard is required: worker processes re-import this module on Windows
    main()
