"""Chunk and embed the papers in papers/ and save the index to index/.

    python scripts/download_papers.py && python scripts/build_index.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paperqa.index import PaperIndex, load_embedder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=150, help="chunk size in words")
    ap.add_argument("--overlap", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "index"))
    args = ap.parse_args()
    papers = json.loads((ROOT / "data" / "papers.json").read_text())
    pdfs = [(ROOT / "papers" / f"{p['arxiv_id']}.pdf", p["arxiv_id"], p["title"]) for p in papers]
    t0 = time.time()
    idx = PaperIndex.from_pdfs(pdfs, load_embedder(), args.size, args.overlap)
    idx.save(args.out)
    print(f"{len(papers)} papers, {len(idx.chunks)} chunks, dim {idx.vectors.shape[1]}, "
          f"built in {time.time() - t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
