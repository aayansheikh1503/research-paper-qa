"""Retrievers: BM25 (lexical), dense embeddings (semantic), hybrid fusion, cross-encoder re-ranking.

Every retriever returns a list of (chunk_index, score), best first.
"""
from __future__ import annotations

import re
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by does do for from has how in is it its of on or that the this to was were what "
    "when which who why with into than then there their they used use using".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class Embedder(Protocol):
    def encode(self, texts: list[str], **kw) -> np.ndarray: ...


class BM25Retriever:
    def __init__(self, texts: list[str]):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


class DenseRetriever:
    """Exact cosine search over L2-normalised embeddings (one matrix-vector product)."""

    def __init__(self, embedder: Embedder, vectors: np.ndarray):
        self.embedder = embedder
        self.vectors = vectors.astype(np.float32)

    @staticmethod
    def embed(embedder: Embedder, texts: list[str], batch_size: int = 64) -> np.ndarray:
        v = np.asarray(embedder.encode(texts, batch_size=batch_size, normalize_embeddings=True), dtype=np.float32)
        return v

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q = self.embed(self.embedder, [query])[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


def reciprocal_rank_fusion(rankings: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    """RRF: score(d) = sum over rankings of 1 / (k + rank(d)).

    Uses ranks, not raw scores, so BM25 scores (unbounded) and cosine scores
    (-1..1) can be combined without calibrating them against each other.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (idx, _) in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


class HybridRetriever:
    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, depth: int = 50):
        self.bm25, self.dense, self.depth = bm25, dense, depth

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        return reciprocal_rank_fusion([self.bm25.search(query, self.depth), self.dense.search(query, self.depth)])[:k]


class Reranker:
    """Cross-encoder: reads query and passage together, so it is far more
    accurate than comparing two separate embeddings, but too slow to run over
    the whole corpus. We run it only on the first-stage candidates."""

    def __init__(self, base, texts: list[str], model=None, candidates: int = 30):
        if model is None:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.base, self.texts, self.model, self.candidates = base, texts, model, candidates

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        cands = self.base.search(query, self.candidates)
        if not cands:
            return []
        scores = self.model.predict([(query, self.texts[i]) for i, _ in cands])
        order = np.argsort(-np.asarray(scores))[:k]
        return [(cands[j][0], float(scores[j])) for j in order]
