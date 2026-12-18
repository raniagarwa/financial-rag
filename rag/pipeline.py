"""Ingestion pipeline: files -> extract/OCR -> chunks -> local embeddings -> ChromaDB -> exported index.

No network and no API key are needed here. The slow part (OCR / table detection) is cached per
file in extract_cache/ and done in parallel, so re-running after adding a document is fast.
"""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chromadb

from . import config
from .chunking import make_chunks
from .extract import load_document
from .index import export_from_chroma, fit_lsa, index_text
from .text import tokenize


def extract_file(path_str, force=False):
    """One file -> {name, chunks, kinds, cached}. Runs in a worker process."""
    path = Path(path_str)
    # the key covers name + content: chunks carry the file name as metadata, so a renamed copy must not reuse them
    digest = hashlib.sha256(path.name.encode() + b"\0" + path.read_bytes()).hexdigest()[:20]
    cache = config.EXTRACT_CACHE / f"{digest}-v{config.EXTRACT_VERSION}.json"
    if cache.exists() and not force:
        return dict(name=path.name, cached=True, **json.loads(cache.read_text(encoding="utf-8")))
    pages = load_document(path)
    kinds = {k: sum(p["doc_type"] == k for p in pages) for k in ("text", "mixed", "ocr")}
    result = dict(chunks=make_chunks(pages), kinds=kinds)
    config.EXTRACT_CACHE.mkdir(exist_ok=True)
    cache.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return dict(name=path.name, cached=False, **result)


def build_index(data_dir=None, workers=None, force=False):
    data_dir = Path(data_dir or config.DATA_DIR)
    files = sorted(p for p in data_dir.iterdir()
                   if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg"))
    if not files:
        raise SystemExit(f"No PDF/PNG/JPEG files found in {data_dir}")
    workers = workers or min(4, os.cpu_count() or 1)
    print(f"{len(files)} file(s), {workers} worker(s)")

    chunks = []
    if workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = pool.map(extract_file, [str(f) for f in files], [force] * len(files))
            for r in results:
                _report(r); chunks += r["chunks"]
    else:
        for f in files:
            r = extract_file(str(f), force); _report(r); chunks += r["chunks"]
    # extract_cache files written by an older version may contain duplicate ids -> drop exact duplicates
    unique = {}
    for c in chunks:
        unique.setdefault(c["id"], c)
    if len(unique) < len(chunks):
        print(f"Dropped {len(chunks) - len(unique)} duplicate chunks")
    chunks = list(unique.values())
    if len(chunks) < 5:
        raise SystemExit("Too little text was extracted - check the files / Tesseract installation.")

    print(f"Embedding {len(chunks)} chunks locally (TF-IDF + SVD) ...")
    lsa, vecs = fit_lsa([tokenize(index_text(c)) for c in chunks])

    client = chromadb.PersistentClient(path=config.DB_DIR)
    try:
        client.delete_collection(config.COLLECTION)          # rebuilt from scratch: vectors depend on the whole corpus
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 500):
        b = slice(i, i + 500)
        col.upsert(ids=[c["id"] for c in chunks[b]], documents=[c["text"] for c in chunks[b]],
                   metadatas=[c["meta"] for c in chunks[b]], embeddings=vecs[b].tolist())
    n = export_from_chroma(col, lsa)
    print(f"ChromaDB collection: {col.count()} chunks | exported {n} chunks to {config.INDEX_DIR}")
    return n


def _report(r):
    print(f"[{'cache' if r['cached'] else 'done '}] {r['name']}: {len(r['chunks'])} chunks, pages by type {r['kinds']}")
