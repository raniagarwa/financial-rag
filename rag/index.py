"""File-based vector index that ships with the deployed app (numpy only, no server).

Chroma (local) --export--> index_data/vectors.npy + index_data/chunks.json --load--> API.
"""
import json
import threading
from pathlib import Path

import numpy as np

from . import config


def export_from_chroma(col, directory: Path = config.INDEX_DIR) -> int:
    directory.mkdir(exist_ok=True)
    ids, docs, metas, vecs = [], [], [], []
    total = col.count()
    for off in range(0, total, 1000):
        r = col.get(limit=1000, offset=off, include=["documents", "metadatas", "embeddings"])
        ids += list(r["ids"]); docs += list(r["documents"]); metas += list(r["metadatas"])
        vecs += [np.asarray(v, dtype=np.float32) for v in r["embeddings"]]
    order = sorted(range(len(ids)), key=lambda i: ids[i])          # deterministic output
    np.save(directory / "vectors.npy", np.stack([vecs[i] for i in order]).astype(np.float16))
    (directory / "chunks.json").write_text(json.dumps(
        [{"id": ids[i], "text": docs[i], "meta": metas[i]} for i in order], ensure_ascii=False),
        encoding="utf-8")
    return len(order)


class Index:
    def __init__(self, directory: Path = config.INDEX_DIR):
        vec = np.load(directory / "vectors.npy").astype(np.float32)
        self.vectors = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
        self.chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        self.sources = sorted({c["meta"]["source_document"] for c in self.chunks})

    def search(self, qvec, k=config.TOP_K, sources=None):
        q = np.asarray(qvec, dtype=np.float32)
        q /= max(np.linalg.norm(q), 1e-9)
        scores = self.vectors @ q
        if sources:
            mask = np.array([c["meta"]["source_document"] in sources for c in self.chunks])
            scores = np.where(mask, scores, -1.0)
        top = np.argsort(-scores)[:k]
        return [dict(text=self.chunks[i]["text"], meta=self.chunks[i]["meta"], score=float(scores[i]))
                for i in top if scores[i] > -1.0]


_index, _lock = None, threading.Lock()


def get_index() -> Index:
    """Lazy singleton - loaded once per serverless instance."""
    global _index
    with _lock:
        if _index is None:
            _index = Index()
        return _index
