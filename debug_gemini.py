"""Diagnostic: calls Gemini once with a tiny prompt and prints why the reply ended.
    python debug_gemini.py
"""
import sys

from rag import config

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from google import genai
from google.genai import types

client = genai.Client(api_key=config.api_key())
print("model:", config.LLM_MODEL)
r = client.models.generate_content(
    model=config.LLM_MODEL,
    contents="Context: Adani Green Energy Limited is a renewable energy company in India, listed on the stock exchanges.\n\n"
             "Question: What company is this about? Answer in two full sentences and cite as [file, p. 1].",
    config=types.GenerateContentConfig(system_instruction="Answer only from the context.", temperature=0.1))
c = r.candidates[0]
print("finish_reason:", c.finish_reason)
print("usage:", r.usage_metadata)
print("number of parts:", len(c.content.parts) if c.content and c.content.parts else 0)
for i, p in enumerate(c.content.parts or []):
    print(f"part {i}: thought={getattr(p, 'thought', None)} text={p.text!r}")
print("r.text:", repr(r.text))
