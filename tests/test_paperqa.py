import hashlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from paperqa import index as index_mod
from paperqa.answer import NOT_FOUND, ExtractiveGenerator, answer, validate_citations
from paperqa.api import create_app
from paperqa.index import PaperIndex
from paperqa.ingest import Chunk, chunk_pages, normalize
from paperqa.retrieval import reciprocal_rank_fusion, tokenize


class HashEmbedder:
    """Deterministic bag-of-words embedder so tests need no model download."""

    def __init__(self, dim=256):
        self.dim = dim

    def encode(self, texts, normalize_embeddings=True, **kw):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


class OverlapCrossEncoder:
    """Stand-in cross-encoder: scores by word overlap."""

    def predict(self, pairs):
        return [len(set(tokenize(q)) & set(tokenize(p))) for q, p in pairs]


DOCS = {
    "lora": ["LoRA freezes the pretrained weights and injects trainable rank decomposition matrices into each layer.",
             "Experiments on GPT-3 show LoRA reduces trainable parameters by 10,000 times."],
    "bert": ["BERT is pre-trained with a masked language model objective and next sentence prediction.",
             "We mask 15% of all WordPiece tokens in each sequence at random."],
}


@pytest.fixture
def idx():
    emb = HashEmbedder()
    chunks = []
    for doc, pages in DOCS.items():
        chunks += chunk_pages(pages, doc, doc.upper(), size=40, overlap=5)
    vecs = emb.encode([c.text for c in chunks])
    return PaperIndex(chunks, vecs, emb, reranker_model=OverlapCrossEncoder())


def test_normalize_fixes_ligatures_and_hyphenation():
    assert normalize("eﬃcient repre-\nsentation   of\ttext") == "efficient representation of text"


def test_chunks_overlap_and_keep_pages():
    pages = [" ".join(f"w{i}" for i in range(25)), "short page"]
    chunks = chunk_pages(pages, "d", "T", size=10, overlap=2)
    p1 = [c for c in chunks if c.page == 1]
    assert [c.text.split()[0] for c in p1] == ["w0", "w8", "w16"]
    assert p1[0].text.split()[-2:] == p1[1].text.split()[:2]  # overlap
    assert chunks[-1].page == 2 and chunks[-1].text == "short page"


def test_chunk_args_validated():
    with pytest.raises(ValueError):
        chunk_pages(["a b"], "d", "T", size=5, overlap=5)


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[(1, 9.0), (2, 8.0)], [(2, 0.9), (3, 0.8)]])
    assert fused[0][0] == 2  # ranked by both lists


@pytest.mark.parametrize("mode", index_mod.MODES)
def test_every_retriever_finds_the_right_paper(idx, mode):
    top = idx.search("what fraction of WordPiece tokens are masked", k=1, mode=mode)[0][0]
    assert top.doc_id == "bert" and top.page == 2


def test_doc_filter(idx):
    hits = idx.search("trainable parameters", k=5, mode="bm25", doc_ids={"bert"})
    assert hits and all(c.doc_id == "bert" for c, _ in hits)


def test_save_load_roundtrip(idx, tmp_path):
    idx.save(tmp_path)
    loaded = PaperIndex.load(tmp_path, idx.embedder)
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in idx.chunks]
    assert np.allclose(loaded.vectors, idx.vectors)


def test_invalid_citations_are_removed():
    chunks = [Chunk("a", "d", "T", 1, "x"), Chunk("b", "d", "T", 2, "y")]
    text, valid, invalid = validate_citations("Claim [1]. Other [7].", chunks)
    assert valid == [1] and invalid == [7] and "[7]" not in text


def test_extractive_answer_cites_source(idx):
    chunks = [c for c, _ in idx.search("How does LoRA reduce trainable parameters", 2, "bm25")]
    a = answer("How does LoRA reduce trainable parameters", chunks, ExtractiveGenerator(idx.embedder))
    assert a.grounded and a.citations and a.citations[0]["doc_id"] == "lora"


def test_not_found_when_no_chunks(idx):
    a = answer("anything", [], ExtractiveGenerator(idx.embedder))
    assert a.text == NOT_FOUND and not a.grounded


class FakeLLM:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply

    def generate(self, q, chunks):
        return self.reply


def test_llm_refusal_is_not_grounded(idx):
    a = answer("q", [idx.chunks[0]], FakeLLM(NOT_FOUND))
    assert not a.grounded and a.citations == []


def test_api_ask_and_upload(idx, monkeypatch):
    client = TestClient(create_app(index=idx, generator=FakeLLM("LoRA uses low-rank matrices [1].")))
    with client:
        r = client.post("/ask", json={"question": "How does LoRA work?", "k": 3}).json()
        assert r["grounded"] and r["citations"][0]["n"] == 1 and len(r["sources"]) == 3
        assert client.post("/ask", json={"question": "x?", "mode": "nope"}).status_code == 422
        monkeypatch.setattr(index_mod, "read_pdf", lambda p: ["ColBERT uses late interaction with MaxSim."])
        up = client.post("/papers", files={"file": ("colbert.pdf", b"%PDF-fake", "application/pdf")}).json()
        assert up == {"doc_id": "colbert", "chunks_added": 1}
        assert {p["doc_id"] for p in client.get("/papers").json()} == {"lora", "bert", "colbert"}
        assert "<title>Research Paper Q&A</title>" in client.get("/").text
        assert client.post("/papers", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 415
