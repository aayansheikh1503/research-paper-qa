"""Ask a question from the command line.

    python cli.py "How does LoRA reduce trainable parameters?"
    python cli.py --mode bm25 -k 3 "What is late interaction?"
"""
from __future__ import annotations

import argparse
import os

from paperqa.answer import ExtractiveGenerator, LLMGenerator, answer
from paperqa.index import MODES, PaperIndex, load_embedder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    ap.add_argument("--index", default="index")
    args = ap.parse_args()
    idx = PaperIndex.load(args.index, load_embedder())
    hits = idx.search(args.question, args.k, args.mode)
    gen = LLMGenerator() if os.getenv("LLM_API_KEY") else ExtractiveGenerator(idx.embedder, idx.cross_encoder())
    a = answer(args.question, [c for c, _ in hits], gen)
    print(f"\n{a.text}\n")
    for i, (c, s) in enumerate(hits, start=1):
        print(f"[{i}] {c.title} — p.{c.page}  (score {s:.3f})")


if __name__ == "__main__":
    main()
