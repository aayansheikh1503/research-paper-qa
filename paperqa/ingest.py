"""PDF -> pages -> overlapping chunks, each tagged with its paper and page."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    page: int  # 1-based
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def normalize(text: str) -> str:
    """Undo common PDF extraction artefacts: ligatures (ﬁ -> fi), words split
    across lines with a hyphen ("repre- sentation"), and ragged whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def read_pdf(path: str | Path) -> list[str]:
    return [normalize(p.extract_text() or "") for p in PdfReader(str(path)).pages]


def chunk_pages(pages: list[str], doc_id: str, title: str, size: int = 150, overlap: int = 30) -> list[Chunk]:
    """Split each page into windows of `size` words that overlap by `overlap`.

    Chunks never cross a page boundary, so every answer can cite one page.
    """
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    chunks: list[Chunk] = []
    step = size - overlap
    for pno, text in enumerate(pages, start=1):
        words = text.split()
        if not words:
            continue
        starts = range(0, max(1, len(words) - overlap), step)
        for i, s in enumerate(starts):
            piece = " ".join(words[s:s + size])
            chunks.append(Chunk(f"{doc_id}:p{pno}:c{i}", doc_id, title, pno, piece))
    return chunks
