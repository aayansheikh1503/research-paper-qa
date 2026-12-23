"""Download the evaluation corpus (10 arXiv papers listed in data/papers.json) into papers/.

PDFs are not committed to the repo; arXiv serves them for free.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "papers"
    out.mkdir(exist_ok=True)
    for p in json.loads((ROOT / "data" / "papers.json").read_text()):
        dest = out / f"{p['arxiv_id']}.pdf"
        if dest.exists():
            continue
        print("downloading", p["arxiv_id"], p["title"])
        req = urllib.request.Request(f"https://arxiv.org/pdf/{p['arxiv_id']}", headers={"User-Agent": "research-paper-qa"})
        dest.write_bytes(urllib.request.urlopen(req, timeout=60).read())
        time.sleep(1)  # be polite to arXiv


if __name__ == "__main__":
    main()
