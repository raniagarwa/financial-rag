"""Stage 1-2: file-type detection, text extraction and OCR.

* text PDF page      -> text taken directly with PyMuPDF
* scanned PDF page   -> rendered to an image and OCR'd with Tesseract
* PDF page that is mostly a picture (infographic/chart) with little text
                     -> direct text + OCR of the picture merged ("mixed")
* PNG / JPEG         -> OCR
Tables on text pages are additionally extracted as aligned grids.
"""
import io
import os
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

from . import config

if os.environ.get("TESSERACT_CMD"):  # Windows: e.g. C:\Program Files\Tesseract-OCR\tesseract.exe
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]


def ocr_image(img) -> str:
    # psm 6 = "single uniform block of text": keeps table rows on one line
    return pytesseract.image_to_string(img, config="--oem 3 --psm 6")


def ocr_page(page) -> str:
    pix = page.get_pixmap(dpi=config.OCR_DPI)
    return ocr_image(Image.open(io.BytesIO(pix.tobytes("png"))))


def image_coverage(page) -> float:
    """Fraction of the page area covered by embedded images."""
    area = page.rect.width * page.rect.height
    return sum(pymupdf.Rect(b["bbox"]).get_area() for b in page.get_image_info()) / area


def tables_as_rows(page):
    """Detected tables as lists of rows (strings). Empty list if none/failure."""
    out = []
    try:
        found = page.find_tables().tables
    except Exception:
        return out
    for t in found:
        rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in t.extract()]
        rows = [r for r in rows if any(r)]
        if len(rows) < 2:
            continue
        w = max(len(r) for r in rows)
        out.append([r + [""] * (w - len(r)) for r in rows])
    return out


def load_pdf(path):
    pages = []
    doc = pymupdf.open(path)
    for i, page in enumerate(doc):
        text = page.get_text("text")
        dtype = "text"
        if len(text.strip()) < config.MIN_TEXT_CHARS:             # scanned / image-only page
            text, dtype = ocr_page(page), "ocr"
        elif image_coverage(page) > 0.5 and len(text) < 800:      # text + large picture
            extra = ocr_page(page)
            have = set(l.strip() for l in text.splitlines())
            text += "\n" + "\n".join(l for l in extra.splitlines() if l.strip() and l.strip() not in have)
            dtype = "mixed"
        pages.append(dict(source=Path(path).name, page=i + 1, doc_type=dtype, text=text,
                          tables=tables_as_rows(page) if dtype != "ocr" else []))
    return pages


def load_image(path):
    text = ocr_image(Image.open(path).convert("RGB"))
    return [dict(source=Path(path).name, page=1, doc_type="ocr", text=text, tables=[])]


def load_document(path):
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext in (".png", ".jpg", ".jpeg"):
        return load_image(path)
    print(f"  skipping unsupported file type: {path}")
    return []
