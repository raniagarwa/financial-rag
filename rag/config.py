"""Central configuration. Everything can be overridden with environment variables / .env."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # .env is for local use only; on Vercel the variables come from project settings
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

# ---- locations -------------------------------------------------------------
DATA_DIR = ROOT / "data"                      # input PDFs / images
DB_DIR = str(ROOT / "chroma_db")              # local ChromaDB (ingestion side)
EXTRACT_CACHE = ROOT / "extract_cache"        # per-file extraction/OCR results (OCR is the slow part)
INDEX_DIR = ROOT / "index_data"               # exported file-based index (deployed with the app)
COLLECTION = "financial_docs"

# ---- generation model (only network dependency at runtime) ------------------
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")

# ---- extraction / chunking ---------------------------------------------------
EXTRACT_VERSION = "1"   # bump to invalidate extract_cache after changing the settings below
MIN_TEXT_CHARS = 100    # a page with less text than this is treated as scanned -> OCR
OCR_DPI = 200
CHUNK_SIZE = 1000       # characters
CHUNK_OVERLAP = 150
TABLE_CHUNK = 1500      # max characters per table chunk (header row repeated)

# ---- embeddings (local LSA: TF-IDF + truncated SVD, trained on the documents) ---
LSA_DIM = 256
LSA_MAX_VOCAB = 50000

# ---- retrieval -------------------------------------------------------------
TOP_K = 14
MAX_HISTORY_MESSAGES = 6


def api_key() -> str:
    return os.environ.get("GOOGLE_API_KEY", "")
