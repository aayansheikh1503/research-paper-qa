"""Chunk the browser-demo corpus (data/demo_papers.json) into docs/data/chunks.json.

The live demo on GitHub Pages ships the chunk text to the browser, so it only
uses papers whose arXiv licence allows redistribution (CC BY / CC BY-SA).
The evaluation corpus in data/papers.json is mostly under arXiv's
non-exclusive licence and is not redistributed.

    python scripts/build_web_demo.py          # download PDFs + chunk
    cd web && npm ci && node embed_corpus.mjs # add MiniLM vectors (same ONNX model the browser uses)
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paperqa.ingest import chunk_pages, read_pdf  # noqa: E402


def main() -> None:
    papers = json.loads((ROOT / "data" / "demo_papers.json").read_text())
    pdf_dir = ROOT / "papers"
    pdf_dir.mkdir(exist_ok=True)
    chunks = []
    for p in papers:
        pdf = pdf_dir / f"{p['arxiv_id']}.pdf"
        if not pdf.exists():
            print("downloading", p["arxiv_id"], p["title"])
            req = urllib.request.Request(f"https://arxiv.org/pdf/{p['arxiv_id']}", headers={"User-Agent": "research-paper-qa"})
            pdf.write_bytes(urllib.request.urlopen(req, timeout=60).read())
            time.sleep(1)
        chunks += [c.to_dict() for c in chunk_pages(read_pdf(pdf), p["arxiv_id"], p["title"])]
    out = ROOT / "docs" / "data" / "chunks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"papers": papers, "chunks": [{"id": c["chunk_id"], "doc": c["doc_id"], "page": c["page"],
                                                              "text": c["text"]} for c in chunks]}))
    print(f"{len(papers)} papers, {len(chunks)} chunks -> {out}")


if __name__ == "__main__":
    main()
