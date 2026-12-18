"""File-based hybrid index that ships with the deployed app (numpy only; no server, no API).

Retrieval = keyword search (BM25) + dense vector search (LSA embeddings), combined as a weighted score. LSA = TF-IDF followed by truncated SVD, trained on the ingested
documents: a classical embedding that needs no model download and no API quota.

Layout of index_data/ :  chunks.json, vectors.npy, lsa_vocab.json, lsa_components.npy
Chroma (local) --export_from_chroma--> index_data/ --Index--> API
"""
import json
import math
import threading
from collections import Counter
from pathlib import Path

import numpy as np

from . import config
from .text import tokenize, with_bigrams


# ----------------------------------------------------------------------------- LSA
class LSA:
    """Maps token lists to dense vectors. Same weighting at fit time and at query time."""

    def __init__(self, terms, idf, components):
        self.index = {t: i for i, t in enumerate(terms)}
        self.terms, self.idf, self.components = terms, np.asarray(idf, dtype=np.float32), components

    def vectorize(self, tokens):
        counts = Counter(t for t in tokens if t in self.index)
        if not counts:
            return np.zeros(self.components.shape[1], dtype=np.float32)
        ids = [self.index[t] for t in counts]
        w = np.array([(1 + math.log(c)) * self.idf[self.index[t]] for t, c in counts.items()], dtype=np.float32)
        w /= max(np.linalg.norm(w), 1e-9)
        v = w @ self.components[ids].astype(np.float32)
        return v / max(np.linalg.norm(v), 1e-9)

    def save(self, directory: Path):
        directory.mkdir(exist_ok=True)
        (directory / "lsa_vocab.json").write_text(
            json.dumps({"terms": self.terms, "idf": self.idf.tolist()}), encoding="utf-8")
        np.save(directory / "lsa_components.npy", self.components.astype(np.float16))

    @classmethod
    def load(cls, directory: Path):
        v = json.loads((directory / "lsa_vocab.json").read_text(encoding="utf-8"))
        return cls(v["terms"], v["idf"], np.load(directory / "lsa_components.npy"))


def fit_lsa(docs_tokens, dim=config.LSA_DIM, max_vocab=config.LSA_MAX_VOCAB):
    """Ingestion side (needs scipy + scikit-learn). Returns (LSA model, doc vectors [N, k])."""
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    n = len(docs_tokens)
    df = Counter()
    for toks in docs_tokens:
        df.update(set(toks))
    terms = [t for t, c in df.most_common(max_vocab) if c >= 2]      # drop terms seen only once
    pos = {t: i for i, t in enumerate(terms)}
    idf = np.array([math.log((n + 1) / (df[t] + 1)) + 1 for t in terms], dtype=np.float32)
    rows, cols, vals = [], [], []
    for r, toks in enumerate(docs_tokens):
        for t, c in Counter(t for t in toks if t in pos).items():
            rows.append(r); cols.append(pos[t]); vals.append((1 + math.log(c)) * idf[pos[t]])
    x = normalize(csr_matrix((vals, (rows, cols)), shape=(n, len(terms)), dtype=np.float32))
    k = max(2, min(dim, len(terms) - 1, n - 1))
    svd = TruncatedSVD(n_components=k, n_iter=5, random_state=0).fit(x)
    comps = svd.components_.T.astype(np.float32)                      # [V, k]
    vecs = np.asarray(x @ comps)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    return LSA(terms, idf, comps), vecs.astype(np.float32)


# ----------------------------------------------------------------------------- BM25
class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.n, self.k1, self.b = len(docs_tokens), k1, b
        self.dl = np.array([len(d) for d in docs_tokens], dtype=np.float32)
        self.avg = max(float(self.dl.mean()), 1.0)
        post = {}
        for i, toks in enumerate(docs_tokens):
            for t, c in Counter(toks).items():
                post.setdefault(t, ([], []))
                post[t][0].append(i); post[t][1].append(c)
        self.post = {t: (np.array(a), np.array(c, dtype=np.float32)) for t, (a, c) in post.items()}

    def scores(self, qtokens):
        s = np.zeros(self.n, dtype=np.float32)
        for t in set(qtokens):
            if t in self.post:
                idx, tf = self.post[t]
                idf = math.log(1 + (self.n - len(idx) + 0.5) / (len(idx) + 0.5))
                w = 2.0 if "_" in t else 1.0          # exact phrases ('total_liability') count double
                s[idx] += w * idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.dl[idx] / self.avg))
        return s


# ----------------------------------------------------------------------------- index
def export_from_chroma(col, lsa: LSA, directory: Path = config.INDEX_DIR) -> int:
    """Chroma collection (chunks + vectors + metadata) -> deployable files."""
    directory.mkdir(exist_ok=True)
    ids, docs, metas, vecs = [], [], [], []
    for off in range(0, col.count(), 1000):
        r = col.get(limit=1000, offset=off, include=["documents", "metadatas", "embeddings"])
        ids += list(r["ids"]); docs += list(r["documents"]); metas += list(r["metadatas"])
        vecs += [np.asarray(v, dtype=np.float32) for v in r["embeddings"]]
    order = sorted(range(len(ids)), key=lambda i: ids[i])          # deterministic output
    np.save(directory / "vectors.npy", np.stack([vecs[i] for i in order]).astype(np.float16))
    (directory / "chunks.json").write_text(json.dumps(
        [{"id": ids[i], "text": docs[i], "meta": metas[i]} for i in order], ensure_ascii=False),
        encoding="utf-8")
    lsa.save(directory)
    return len(order)


def index_text(chunk) -> str:
    """Text that is tokenized for BM25 / LSA: file name + page + content."""
    m = chunk["meta"]
    return f"{m['source_document']} page {m['page_number']}\n{chunk['text']}"


class Index:
    def __init__(self, directory: Path = config.INDEX_DIR):
        self.chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        self.vectors = np.load(directory / "vectors.npy").astype(np.float32)
        self.lsa = LSA.load(directory)
        self.bm25 = BM25([with_bigrams(tokenize(index_text(c))) for c in self.chunks])
        self.sources = sorted({c["meta"]["source_document"] for c in self.chunks})
        self._src = np.array([c["meta"]["source_document"] for c in self.chunks])

    def search(self, question, k=config.TOP_K, sources=None, w_kw=0.7, w_dense=0.3):
        """Hybrid score = 0.7 * keyword (BM25) + 0.3 * dense (LSA cosine), each scaled to 0..1.
        Keyword match is weighted higher because financial questions hinge on exact line-item names."""
        q = tokenize(question)
        ok = np.isin(self._src, list(sources)) if sources else np.ones(len(self.chunks), dtype=bool)
        kw = np.where(ok, self.bm25.scores(with_bigrams(q)), 0.0)
        dense = np.where(ok, np.clip(self.vectors @ self.lsa.vectorize(q), 0, None), 0.0)
        score = w_kw * kw / max(float(kw.max()), 1e-9) + w_dense * dense / max(float(dense.max()), 1e-9)
        score = np.where(ok, score, -1.0)
        top = [i for i in np.argsort(-score)[:k] if score[i] > 0]
        return [dict(text=self.chunks[i]["text"], meta=self.chunks[i]["meta"], score=float(score[i])) for i in top]


    def overview(self, source):
        """The per-file overview chunk (first pages) - used for 'what is this document about?'."""
        for c in self.chunks:
            if c["meta"]["source_document"] == source and c["meta"]["chunk_kind"] == "overview":
                return dict(text=c["text"], meta=c["meta"], score=1.0)
        return None


_index, _lock = None, threading.Lock()


def get_index() -> Index:
    """Lazy singleton - loaded once per serverless instance."""
    global _index
    with _lock:
        if _index is None:
            _index = Index()
        return _index
