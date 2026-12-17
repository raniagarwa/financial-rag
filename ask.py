"""Ask questions from the terminal against the exported index (same code path as the web API).

    python ask.py "What was the net profit for FY 2017-18?"
    python ask.py --samples        # runs sample_questions.txt and writes sample_answers.md
"""
import argparse
import sys
import time
from pathlib import Path

from rag import config, qa

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252
ap = argparse.ArgumentParser()
ap.add_argument("question", nargs="?")
ap.add_argument("--samples", action="store_true")
args = ap.parse_args()


def show(q, res):
    print(f"\nQ: {q}\n\nA: {res['answer']}\n\nSources:")
    for s in res["sources"]:
        mark = "*" if s["cited"] else " "
        print(f" {mark} {s['source_document']}, page {s['page_number']} ({s['document_type']}/{s['chunk_kind']})")


if args.samples:
    qs = [l.strip() for l in (config.ROOT / "sample_questions.txt").read_text(encoding="utf-8").splitlines()
          if l.strip() and not l.startswith("#")]
    md = ["# Sample answers\n"]
    for q in qs:
        res = qa.answer(q, attempts=6)
        show(q, res)
        md.append(f"## {q}\n\n{res['answer']}\n\n**Sources used:** " + ", ".join(
            f"{s['source_document']} p.{s['page_number']} ({s['document_type']})"
            for s in res["sources"] if s["cited"]) + "\n")
        time.sleep(3)
    Path("sample_answers.md").write_text("\n".join(md), encoding="utf-8")
    print("\nWrote sample_answers.md - paste it into the README.")
elif args.question:
    show(args.question, qa.answer(args.question, attempts=6))
else:
    ap.print_help()
