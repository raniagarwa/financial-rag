"""Offline tests: no network, no Gemini key needed (Gemini calls are replaced by a hashing fake)."""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import chunking, config, gemini, index, qa  # noqa: E402


def fake_embed(texts, task, attempts=6, base=5.0):
    out = []
    for t in texts:
        v = np.zeros(768)
        for w in re.findall(r"\w+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 768] += 1
        out.append((v / (np.linalg.norm(v) or 1)).tolist())
    return out


PAGES = [
    dict(source="a.pdf", page=1, doc_type="text", text="Acme Corp annual report\nRevenue 100", tables=[]),
    dict(source="a.pdf", page=2, doc_type="text", text="Balance sheet\n" + "\n".join(f"line {i} 12,345.67" for i in range(80)),
         tables=[[["Item", "2018", "2017"]] + [[f"row{i}", "1,00", "2,00"] for i in range(120)]]),
    dict(source="b.png", page=1, doc_type="ocr", text="Total Liabilities 5,000", tables=[]),
]


def test_clean_keeps_numbers_and_short_lines():
    assert chunking.clean_text("a  b\u00a0c\n\n\n\n12\n-") == "a b c\n\n12\n-"


def test_chunk_overlap_and_size():
    text = "\n".join(f"line number {i:03d}" for i in range(200))
    ch = chunking.chunk_text(text, size=300, overlap=60)
    assert all(len(c) <= 330 for c in ch)
    assert set(ch[0].splitlines()[-2:]) & set(ch[1].splitlines())      # overlap present


def test_table_chunks_repeat_header():
    rows = [["Item", "2018"]] + [[f"r{i}", "1"] for i in range(300)]
    parts = chunking.table_chunks(rows)
    assert len(parts) > 1 and all(p.startswith("| Item | 2018 |") for p in parts)


def test_make_chunks_metadata_and_ids_stable():
    a, b = chunking.make_chunks(PAGES), chunking.make_chunks(PAGES)
    assert [c["id"] for c in a] == [c["id"] for c in b]
    assert len({c["id"] for c in a}) == len(a)
    kinds = {c["meta"]["chunk_kind"] for c in a}
    assert {"text", "table", "overview"} <= kinds
    for c in a:
        assert set(c["meta"]) == {"source_document", "page_number", "document_type", "chunk_kind"}


@pytest.fixture()
def idx(tmp_path, monkeypatch):
    chunks = chunking.make_chunks(PAGES[:2]) + chunking.make_chunks(PAGES[2:])
    vecs = np.array(fake_embed([c["text"] for c in chunks], "x"), dtype=np.float16)
    np.save(tmp_path / "vectors.npy", vecs)
    import json
    (tmp_path / "chunks.json").write_text(json.dumps(chunks))
    i = index.Index(tmp_path)
    monkeypatch.setattr(index, "_index", i)
    monkeypatch.setattr(gemini, "embed_texts", fake_embed)
    return i


def test_search_and_file_filter(idx):
    r = qa.retrieve("What company is a.pdf about?")
    assert r and all(h["meta"]["source_document"] == "a.pdf" for h in r)
    r = qa.retrieve("Total Liabilities 5,000")
    assert r[0]["meta"]["source_document"] == "b.png"


def test_citation_parsing(idx):
    hits = qa.retrieve("balance sheet")
    pages = {(h["meta"]["source_document"], h["meta"]["page_number"]) for h in hits}
    assert ("a.pdf", 2) in pages
    assert qa._cited("Net 5 [a.pdf, p. 2] and [a.pdf, p. 1, 2; b.png, p. 1]", hits) >= {("a.pdf", 2)}
    assert qa._cited("made up [zzz.pdf, p. 9]", hits) == set()


def test_answer_end_to_end_and_api(idx, monkeypatch):
    monkeypatch.setattr(gemini, "generate", lambda s, p, attempts=6, base=5.0: "Revenue is 100 [a.pdf, p. 1].")
    res = qa.answer("What is the revenue in a.pdf?")
    assert res["sources"][0]["cited"] and res["sources"][0]["page_number"] == 1

    from fastapi.testclient import TestClient
    from api.index import app
    c = TestClient(app)
    assert c.get("/api/health").json()["chunks"] == len(idx.chunks)
    r = c.post("/api/chat", json={"question": "revenue in a.pdf?", "history": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and "Revenue" in r.json()["answer"]
    assert c.post("/api/chat", json={"question": "   "}).status_code in (400, 422)

    def boom(*a, **k):
        raise gemini.QuotaExhausted("PerDay")
    monkeypatch.setattr(gemini, "generate", boom)
    assert c.post("/api/chat", json={"question": "x?"}).status_code == 429


def test_export_and_cache_are_utf8(tmp_path, monkeypatch):
    """Regression: on Windows the default file encoding is cp1252 and crashed on e.g. U+2011 / rupee sign."""
    import builtins, io, json
    from rag import pipeline
    real_open = io.open
    import pathlib

    class FakeCol:
        def count(self): return 1
        def get(self, **kw):
            return dict(ids=["x"], documents=["Net\u2011profit \u20b9 1,00"], metadatas=[{"source_document": "a.pdf"}],
                        embeddings=[np.ones(768)])
    n = index.export_from_chroma(FakeCol(), tmp_path)
    assert n == 1
    assert "\u2011" in json.loads((tmp_path / "chunks.json").read_text(encoding="utf-8"))[0]["text"]
    assert index.Index(tmp_path).chunks[0]["text"].startswith("Net\u2011profit")
    monkeypatch.setattr(config, "CACHE_FILE", tmp_path / "c.json")
    (tmp_path / "c.json").write_text(json.dumps({"k": [1.0]}), encoding="utf-8")
    assert pipeline._load(tmp_path / "c.json", {}) == {"k": [1.0]}
