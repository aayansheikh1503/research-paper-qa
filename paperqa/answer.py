"""Answer generation with citations.

Two generators share one interface:
- `LLMGenerator` calls any OpenAI-compatible chat API (Groq, OpenAI, Ollama, vLLM)
  with numbered sources and an instruction to cite them as [1], [2].
- `ExtractiveGenerator` needs no API key: it picks the sentences from the
  retrieved passages that are most similar to the question and cites them.

Either way, `validate_citations` checks every [n] against the sources that were
actually provided, drops invalid ones, and flags answers with no citation.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np

from .ingest import Chunk

NOT_FOUND = "I could not find this in the indexed papers."
SYSTEM_PROMPT = (
    "You answer questions about research papers using ONLY the numbered sources provided. "
    "Cite every claim with the source number in square brackets, e.g. [2]. "
    f"If the sources do not contain the answer, reply exactly: {NOT_FOUND}"
)


@dataclass
class Answer:
    text: str
    citations: list[dict] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    grounded: bool = True
    generator: str = ""


def format_sources(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] ({c.title}, p. {c.page})\n{c.text}" for i, c in enumerate(chunks, start=1))


def validate_citations(text: str, chunks: list[Chunk]) -> tuple[str, list[int], list[int]]:
    """Return (text with invalid markers removed, valid source numbers, invalid numbers)."""
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    valid = sorted({n for n in cited if 1 <= n <= len(chunks)})
    invalid = sorted({n for n in cited if not 1 <= n <= len(chunks)})
    for n in invalid:
        text = text.replace(f"[{n}]", "")
    return text.strip(), valid, invalid


def _citation_dicts(nums: list[int], chunks: list[Chunk]) -> list[dict]:
    return [{"n": n, "doc_id": chunks[n - 1].doc_id, "title": chunks[n - 1].title, "page": chunks[n - 1].page,
             "chunk_id": chunks[n - 1].chunk_id} for n in nums]


class LLMGenerator:
    name = "llm"

    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url or os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                             api_key=api_key or os.environ["LLM_API_KEY"])
        self.model = model or os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        r = self.client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": f"Sources:\n{format_sources(chunks)}\n\nQuestion: {question}"}])
        return r.choices[0].message.content or ""


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
_CAPTION = re.compile(r"^(Figure|Fig\.|Table)\s*\d", re.I)


class ExtractiveGenerator:
    """No-LLM fallback: return the sentences from the retrieved passages that
    best answer the question, each cited to its passage.

    Sentences are scored with the cross-encoder when one is given (it reads
    question and sentence together, so it is more accurate), otherwise by
    embedding similarity.
    """
    name = "extractive"

    def __init__(self, embedder, cross_encoder=None, n_sentences: int = 2, min_words: int = 8):
        self.embedder, self.cross_encoder, self.n, self.min_words = embedder, cross_encoder, n_sentences, min_words
        self.name = "extractive_cross_encoder" if cross_encoder is not None else "extractive_embedding"

    def _score(self, question: str, sents: list[str]) -> np.ndarray:
        if self.cross_encoder is not None:
            return np.asarray(self.cross_encoder.predict([(question, s) for s in sents]), dtype=float)
        vecs = np.asarray(self.embedder.encode([question] + sents, normalize_embeddings=True))
        return vecs[1:] @ vecs[0]

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        sents = [(i, s) for i, c in enumerate(chunks, start=1) for s in _SENT_SPLIT.split(c.text)
                 if len(s.split()) >= self.min_words and not _CAPTION.match(s)]
        if not sents:
            return NOT_FOUND
        scores = self._score(question, [s for _, s in sents])
        best = sorted(np.argsort(-scores)[: self.n])  # keep document order for readability
        return " ".join(f"{sents[j][1]} [{sents[j][0]}]" for j in best)


def answer(question: str, chunks: list[Chunk], generator) -> Answer:
    if not chunks:
        return Answer(NOT_FOUND, grounded=False, generator=generator.name)
    raw = generator.generate(question, chunks)
    if NOT_FOUND.lower() in raw.lower():
        return Answer(NOT_FOUND, grounded=False, generator=generator.name)
    text, valid, invalid = validate_citations(raw, chunks)
    return Answer(text, _citation_dicts(valid, chunks), invalid, grounded=bool(valid), generator=generator.name)
