"""Stage 5-6: embedding + storage in ChromaDB (local ingestion side).

Designed around a tiny free-tier quota (~100 embedding requests/day):
  * texts are sent in big batches (EMBED_BATCH per request);
  * every vector is cached on disk (embeddings_cache.json) as soon as it is returned;
  * a per-run request budget stops cleanly; re-running continues where it stopped;
  * files are fingerprinted (sha256) and skipped once fully indexed.
"""
import hashlib
import json
import time

import chromadb

from . import config
from .chunking import make_chunks
from .extract import load_document
from .gemini import QuotaExhausted, RateLimited, embed_texts


class BudgetReached(Exception):
    pass


class Budget:
    def __init__(self, limit):
        self.limit, self.used = limit, 0

    @property
    def left(self):
        return self.limit - self.used


def _load(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def get_collection():
    client = chromadb.PersistentClient(path=config.DB_DIR)
    return client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


def embed_input(chunk) -> str:
    """Text that is actually embedded: file name + page prefix lets the vector 'know' its origin."""
    m = chunk["meta"]
    return f"{m['source_document']} (page {m['page_number']})\n{chunk['text']}"


def _upsert(col, chunks, cache):
    for i in range(0, len(chunks), 500):
        b = chunks[i:i + 500]
        col.upsert(ids=[c["id"] for c in b], documents=[c["text"] for c in b],
                   metadatas=[c["meta"] for c in b], embeddings=[cache[c["id"]] for c in b])


def index_chunks(col, chunks, budget):
    cache = _load(config.CACHE_FILE, {})
    have = set()
    for i in range(0, len(chunks), 1000):
        have |= set(col.get(ids=[c["id"] for c in chunks[i:i + 1000]])["ids"])
    todo = [c for c in chunks if c["id"] not in have]
    cached = [c for c in todo if c["id"] in cache]
    pending = [c for c in todo if c["id"] not in cache]
    print(f"  {len(chunks)} chunks | {len(have)} already stored | "
          f"{len(cached)} restored from cache | {len(pending)} need embedding")
    _upsert(col, cached, cache)

    batch_size, i = config.EMBED_BATCH, 0
    while i < len(pending):
        if budget.left <= 0:
            raise BudgetReached(len(pending) - i)
        batch = pending[i:i + batch_size]
        try:
            vecs = embed_texts([embed_input(c) for c in batch], "RETRIEVAL_DOCUMENT")
        except RateLimited:                       # per-minute token limit: use smaller requests
            if batch_size > 5:
                batch_size = max(5, batch_size // 2)
                print(f"  rate limited -> batch size reduced to {batch_size}")
                time.sleep(30)
                continue
            raise
        budget.used += 1
        for c, v in zip(batch, vecs):
            cache[c["id"]] = v
        config.CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")     # save progress immediately
        _upsert(col, batch, cache)
        i += len(batch)
        print(f"  embedded {i}/{len(pending)}  (requests used this run: {budget.used}/{budget.limit})")
        if i < len(pending):
            time.sleep(config.EMBED_SLEEP)


def ingest_all(data_dir=None, force=False, max_requests=None):
    """Index every file in data_dir. Returns True if everything is fully indexed."""
    data_dir = data_dir or config.DATA_DIR
    budget = Budget(max_requests if max_requests is not None else config.EMBED_DAILY_BUDGET)
    col = get_collection()
    done = _load(config.MANIFEST, {})
    files = sorted(p for p in data_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        print(f"No files found in {data_dir}")
        return True
    complete = True
    for f in files:
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        if not force and done.get(f.name) == digest:
            print(f"[skip] {f.name} (already indexed)")
            continue
        print(f"[file] {f.name}")
        pages = load_document(f)
        kinds = {k: sum(p["doc_type"] == k for p in pages) for k in ("text", "mixed", "ocr")}
        print(f"  pages by type: {kinds}")
        try:
            index_chunks(col, make_chunks(pages), budget)
        except BudgetReached as e:
            print(f"  Request budget used up ({e.args[0]} chunks of this file still to embed).")
            complete = False
            break
        except QuotaExhausted:
            print("  Gemini DAILY quota exhausted. Progress is saved - run again tomorrow.")
            complete = False
            break
        done[f.name] = digest
        config.MANIFEST.write_text(json.dumps(done), encoding="utf-8")
    print(f"\nChroma collection size: {col.count()} chunks")
    return complete
