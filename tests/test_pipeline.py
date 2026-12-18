"""Offline tests: no network, no Gemini key needed."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import chunking, gemini, index, qa  # noqa: E402
from rag.text import tokenize, with_bigrams  # noqa: E402

PAGES = [
    dict(source="a.pdf", page=1, doc_type="text", text="Acme Corp annual report\nRevenue 100", tables=[]),
    dict(source="a.pdf", page=2, doc_type="text", text="Balance sheet\nTotal Liabilities 4,500.25\nTotal Assets 9,000\n"
         + "\n".join(f"filler line {i} depreciation note" for i in range(80)),
         tables=[[["Item", "2018", "2017"]] + [[f"row{i}", "1,00", "2,00"] for i in range(120)]]),
    dict(source="b.png", page=1, doc_type="ocr", text="Cash flow from operating activities 7,777\nNet profit for the year 321", tables=[]),
    dict(source="b.png", page=2, doc_type="ocr", text="Directors report about the weather and wind farm sites " * 5, tables=[]),
]


def test_tokenizer():
    assert "liability" in tokenize("Total Liabilities")                   # plural stemming
    assert "1,29,791.68" in tokenize("Net 1,29,791.68")                  # numbers survive intact
    assert "total_liability" in with_bigrams(tokenize("total liabilities"))
    assert tokenize("What is the") == []                                  # stop words


def test_clean_keeps_numbers_and_short_lines():
    assert chunking.clean_text("a  b\u00a0c\n\n\n\n12\n-") == "a b c\n\n12\n-"


def test_chunk_overlap_and_size():
    text = "\n".join(f"line number {i:03d}" for i in range(200))
    ch = chunking.chunk_text(text, size=300, overlap=60)
    assert all(len(c) <= 330 for c in ch)
    assert set(ch[0].splitlines()[-2:]) & set(ch[1].splitlines())


def test_table_chunks_repeat_header():
    rows = [["Item", "2018"]] + [[f"r{i}", "1"] for i in range(300)]
    parts = chunking.table_chunks(rows)
    assert len(parts) > 1 and all(p.startswith("| Item | 2018 |") for p in parts)


def test_make_chunks_metadata_and_ids_stable():
    a, b = chunking.make_chunks(PAGES), chunking.make_chunks(PAGES)
    assert [c["id"] for c in a] == [c["id"] for c in b]
    assert len({c["id"] for c in a}) == len(a)
    assert {"text", "table", "overview"} <= {c["meta"]["chunk_kind"] for c in a}
    for c in a:
        assert set(c["meta"]) == {"source_document", "page_number", "document_type", "chunk_kind"}


@pytest.fixture()
def idx(tmp_path, monkeypatch):
    """Build a real index (LSA fit + export through ChromaDB) in a temp dir."""
    import chromadb
    chunks = chunking.make_chunks(PAGES[:2]) + chunking.make_chunks(PAGES[2:])
    lsa, vecs = index.fit_lsa([tokenize(index.index_text(c)) for c in chunks], dim=16)
    col = chromadb.PersistentClient(path=str(tmp_path / "db")).create_collection("test_docs", metadata={"hnsw:space": "cosine"})
    col.upsert(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
               metadatas=[c["meta"] for c in chunks], embeddings=vecs.tolist())
    out = tmp_path / "idx"
    assert index.export_from_chroma(col, lsa, out) == len(chunks)
    i = index.Index(out)
    monkeypatch.setattr(index, "_index", i)
    return i


def test_search_finds_right_page(idx):
    h = idx.search("What are the total liabilities?")
    assert (h[0]["meta"]["source_document"], h[0]["meta"]["page_number"]) == ("a.pdf", 2)
    h = idx.search("cash flow from operating activities")
    assert h[0]["meta"]["source_document"] == "b.png"


def test_lsa_query_vector_matches_fit_vector(idx):
    c = next(c for c in idx.chunks if "Total Liabilities" in c["text"] and c["meta"]["chunk_kind"] == "text")
    v = idx.lsa.vectorize(tokenize(index.index_text(c)))
    j = idx.chunks.index(c)
    assert float(v @ idx.vectors[j]) > 0.98          # same weighting at fit time and query time


def test_file_filter_and_overview(idx):
    r = qa.retrieve("What company is a.pdf about?")
    assert all(h["meta"]["source_document"] == "a.pdf" for h in r)
    assert r[0]["meta"]["chunk_kind"] == "overview"
    # "a" must not match inside other words ("about"), so b.png must not be pulled in by stem matching
    assert not any(h["meta"]["source_document"] == "b.png" for h in r)


def test_citation_parsing(idx):
    hits = qa.retrieve("balance sheet")
    assert qa._cited("x [a.pdf, p. 2] and [a.pdf, p. 1, 2; b.png, p. 1]", hits) >= {("a.pdf", 2)}
    assert qa._cited("made up [zzz.pdf, p. 9]", hits) == set()


def test_answer_end_to_end_and_api(idx, monkeypatch):
    monkeypatch.setattr(gemini, "generate", lambda s, p, attempts=6, base=5.0: "Liabilities are 4,500.25 [a.pdf, p. 2].")
    res = qa.answer("What are the total liabilities in a.pdf?")
    assert res["sources"][0]["cited"] and res["sources"][0]["page_number"] == 2

    from fastapi.testclient import TestClient
    from api.index import app
    c = TestClient(app)
    assert c.get("/api/health").json()["chunks"] == len(idx.chunks)
    r = c.post("/api/chat", json={"question": "liabilities in a.pdf?", "history": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and "4,500.25" in r.json()["answer"]
    assert c.post("/api/chat", json={"question": "   "}).status_code in (400, 422)

    def boom(*a, **k):
        raise gemini.QuotaExhausted("PerDay")
    monkeypatch.setattr(gemini, "generate", boom)
    assert c.post("/api/chat", json={"question": "x?"}).status_code == 429


def test_export_is_utf8(tmp_path):
    """Regression: Windows default encoding is cp1252, which can't write U+2011 / the rupee sign."""
    class FakeCol:
        def count(self): return 1
        def get(self, **kw):
            return dict(ids=["x"], documents=["Net\u2011profit \u20b9 1,00"], metadatas=[{"source_document": "a.pdf"}],
                        embeddings=[np.ones(4)])
    lsa = index.LSA(["a"], [1.0], np.ones((1, 4), dtype=np.float32))
    index.export_from_chroma(FakeCol(), lsa, tmp_path)
    assert "\u2011" in json.loads((tmp_path / "chunks.json").read_text(encoding="utf-8"))[0]["text"]


def test_duplicate_chunks_on_a_page_are_dropped():
    page = dict(source="d.pdf", page=1, doc_type="text", tables=[],
                text="Same repeated line of text that is long enough\n" * 1)
    twice = [dict(page), dict(page, page=1)]                       # two identical pages entries
    ids = [c["id"] for c in chunking.make_chunks(twice)]
    assert len(ids) == len(set(ids))
