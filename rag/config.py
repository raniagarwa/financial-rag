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
CACHE_FILE = ROOT / "embeddings_cache.json"   # chunk_id -> vector; makes ingestion resumable
MANIFEST = ROOT / "ingested_files.json"       # sha256 of files that are fully indexed
INDEX_DIR = ROOT / "index_data"               # exported file-based index (deployed with the app)
COLLECTION = "financial_docs"

# ---- models ----------------------------------------------------------------
# The SAME embedding model/dimension must be used for ingestion and for queries.
EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = 768
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-2.5-flash")

# ---- extraction / chunking (changing these changes chunk ids -> re-embedding!) --
MIN_TEXT_CHARS = 100    # a page with less text than this is treated as scanned -> OCR
OCR_DPI = 200
CHUNK_SIZE = 1000       # characters
CHUNK_OVERLAP = 150
TABLE_CHUNK = 1500      # max characters per table chunk (header row repeated)

# ---- retrieval -------------------------------------------------------------
TOP_K = 10
MAX_HISTORY_MESSAGES = 6

# ---- free-tier friendly embedding budget ------------------------------------
EMBED_BATCH = int(os.environ.get("EMBED_BATCH", "50"))          # texts per request
EMBED_SLEEP = float(os.environ.get("EMBED_SLEEP", "35"))        # seconds between requests
EMBED_DAILY_BUDGET = int(os.environ.get("EMBED_DAILY_BUDGET", "85"))  # requests per run


def api_key() -> str:
    return os.environ.get("GOOGLE_API_KEY", "")
