"""Build, save and load the paper index, and pick a retriever by name."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .ingest import Chunk, chunk_pages, read_pdf
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever, Reranker

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def load_embedder(name: str = EMBED_MODEL):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


class PaperIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder=None, reranker_model=None):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self._reranker_model = reranker_model
        self._retrievers: dict = {}

    # ---- building -------------------------------------------------------
    @classmethod
    def from_pdfs(cls, pdfs: list[tuple[Path, str, str]], embedder, size: int = 150, overlap: int = 30) -> "PaperIndex":
        """pdfs: list of (path, doc_id, title)."""
        chunks: list[Chunk] = []
        for path, doc_id, title in pdfs:
            chunks += chunk_pages(read_pdf(path), doc_id, title, size, overlap)
        vectors = DenseRetriever.embed(embedder, [c.text for c in chunks]) if chunks else np.zeros((0, 1))
        return cls(chunks, vectors, embedder)

    def add_pdf(self, path: Path, doc_id: str, title: str) -> int:
        new = chunk_pages(read_pdf(path), doc_id, title)
        if not new:
            return 0
        vecs = DenseRetriever.embed(self.embedder, [c.text for c in new])
        self.chunks += new
        self.vectors = vecs if self.vectors.size == 0 else np.vstack([self.vectors, vecs])
        self._retrievers.clear()
        return len(new)

    # ---- persistence ----------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        with open(d / "chunks.jsonl", "w") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict()) + "\n")

    @classmethod
    def load(cls, directory: str | Path, embedder=None, reranker_model=None) -> "PaperIndex":
        d = Path(directory)
        chunks = [Chunk(**json.loads(line)) for line in open(d / "chunks.jsonl")]
        return cls(chunks, np.load(d / "vectors.npy"), embedder, reranker_model)

    # ---- retrieval ------------------------------------------------------
    def retriever(self, mode: str = "hybrid_rerank"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode not in self._retrievers:
            texts = [c.text for c in self.chunks]
            if mode == "bm25":
                r = BM25Retriever(texts)
            elif mode == "dense":
                r = DenseRetriever(self.embedder, self.vectors)
            elif mode == "hybrid":
                r = HybridRetriever(self.retriever("bm25"), self.retriever("dense"))
            else:
                r = Reranker(self.retriever("hybrid"), texts, self._reranker_model)
            self._retrievers[mode] = r
        return self._retrievers[mode]

    def cross_encoder(self):
        return self.retriever("hybrid_rerank").model

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank", doc_ids: set[str] | None = None):
        depth = k if not doc_ids else k * 10
        hits = self.retriever(mode).search(query, depth)
        out = [(self.chunks[i], s) for i, s in hits if not doc_ids or self.chunks[i].doc_id in doc_ids]
        return out[:k]
