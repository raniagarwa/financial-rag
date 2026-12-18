"""Stage 3-4: cleaning and (table-aware) chunking. Pure Python, no heavy deps."""
import hashlib
import re

from . import config


def clean_text(t: str) -> str:
    """Whitespace/control-character cleanup only. Numbers, symbols and short lines are
    deliberately kept: in financial statements a lone '12' or '-' is data."""
    t = t.replace("\x00", " ").replace("\u00a0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = "\n".join(l.strip() for l in t.splitlines())
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def chunk_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP):
    """Line-aware sliding window: chunks end on line boundaries and the last ~`overlap`
    characters are repeated at the start of the next chunk."""
    chunks, cur, n = [], [], 0
    for line in text.split("\n"):
        if n + len(line) + 1 > size and cur:
            chunks.append("\n".join(cur))
            keep, k = [], 0
            for l in reversed(cur):
                if k + len(l) > overlap:
                    break
                keep.insert(0, l)
                k += len(l) + 1
            cur, n = keep, k
        cur.append(line)
        n += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return [c for c in chunks if len(c.strip()) > 20]


def table_chunks(rows):
    """A table becomes markdown. Long tables are split by rows, repeating the header row
    in every piece so each chunk is self-explanatory."""
    fmt = lambda r: "| " + " | ".join(r) + " |"
    header, body = rows[0], rows[1:]
    head = fmt(header) + "\n| " + " | ".join("---" for _ in header) + " |"
    out, cur = [], []
    for r in body:
        cur.append(fmt(r))
        if len(head) + sum(len(x) + 1 for x in cur) > config.TABLE_CHUNK:
            out.append(head + "\n" + "\n".join(cur))
            cur = []
    if cur:
        out.append(head + "\n" + "\n".join(cur))
    return out


def make_chunks(pages):
    """pages (from extract.py) -> list of {id, text, meta}. Metadata on every chunk:
    source_document, page_number, document_type (text|ocr|mixed), chunk_kind (text|table|overview)."""
    chunks, seen = [], set()

    def add(src, pg, dtype, kind, text):
        cid = hashlib.sha1(f"{src}|{pg}|{kind}|{text}".encode()).hexdigest()[:20]
        if cid in seen:          # identical text twice on one page (repeated table/header): keep one
            return
        seen.add(cid)
        chunks.append(dict(id=cid, text=text, meta=dict(
            source_document=src, page_number=pg, document_type=dtype, chunk_kind=kind)))

    for p in pages:
        for c in chunk_text(clean_text(p["text"])):
            add(p["source"], p["page"], p["doc_type"], "text", c)
        for rows in p["tables"]:
            for c in table_chunks(rows):
                add(p["source"], p["page"], p["doc_type"], "table", c)
    if pages:  # overview chunk: answers "what company is this document about?"
        head = "\n".join(clean_text(p["text"]) for p in pages[:3])[:1500]
        add(pages[0]["source"], 1, pages[0]["doc_type"], "overview",
            f"Document overview for file {pages[0]['source']}:\n{head}")
    return chunks
