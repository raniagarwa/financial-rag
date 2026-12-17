"""Chatbot API (FastAPI). On Vercel this file is the single serverless function; vercel.json
rewrites /api/* to it. Locally:  uvicorn api.index:app --reload   (also serves the UI)."""
import os
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import gemini, qa
from rag.index import get_index

app = FastAPI(title="Financial RAG chatbot")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=6000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Message] = []          # conversation memory is kept by the browser (stateless backend)


def _index_or_503():
    try:
        return get_index()
    except Exception as e:  # missing/corrupt index_data
        raise HTTPException(503, f"Search index not available: {e}")


@app.get("/api/health")
def health():
    idx = _index_or_503()
    return {"status": "ok", "chunks": len(idx.chunks), "documents": idx.sources}


@app.post("/api/chat")
def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(400, "Question is empty.")
    _index_or_503()
    history = [m.model_dump() for m in req.history]
    try:
        return qa.answer(question, history)
    except gemini.QuotaExhausted:
        raise HTTPException(429, "The free Gemini quota for today is used up. Please try again tomorrow.")
    except gemini.RateLimited:
        raise HTTPException(429, "Too many requests right now - wait a minute and try again.")
    except gemini.GeminiError as e:
        raise HTTPException(502, f"The language model call failed: {str(e)[:200]}")


# Local development only: on Vercel the files in public/ are served by the CDN.
if not os.environ.get("VERCEL"):
    from fastapi.staticfiles import StaticFiles
    _pub = Path(__file__).resolve().parent.parent / "public"
    if _pub.exists():
        app.mount("/", StaticFiles(directory=_pub, html=True), name="public")
