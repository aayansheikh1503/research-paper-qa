"""FastAPI service.

    uvicorn paperqa.api:app
    POST /ask     {"question": "...", "k": 5, "mode": "hybrid_rerank"}
    POST /search  {"question": "...", "k": 5}
    POST /papers  (multipart PDF upload) -> adds a paper to the index
    GET  /papers  list indexed papers
"""
from __future__ import annotations

import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
import numpy as np
from pydantic import BaseModel, Field

from .answer import ExtractiveGenerator, LLMGenerator, answer
from .index import MODES, PaperIndex, load_embedder

INDEX_DIR = Path(os.getenv("INDEX_DIR", Path(__file__).resolve().parents[1] / "index"))


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(5, ge=1, le=20)
    mode: str = "hybrid_rerank"
    doc_ids: list[str] | None = None


def create_app(index: PaperIndex | None = None, generator=None) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        idx = index
        if idx is None:
            emb = load_embedder()
            idx = (PaperIndex.load(INDEX_DIR, emb) if (INDEX_DIR / "chunks.jsonl").exists()
                   else PaperIndex([], np.zeros((0, 384)), emb))
        state["index"] = idx
        state["generator"] = generator or (LLMGenerator() if os.getenv("LLM_API_KEY") else ExtractiveGenerator(idx.embedder, idx.cross_encoder() if idx.chunks else None))
        yield

    app = FastAPI(title="Research Paper Q&A", version="1.0.0", lifespan=lifespan)

    def _search(req: AskRequest):
        if req.mode not in MODES:
            raise HTTPException(422, f"mode must be one of {MODES}")
        idx: PaperIndex = state["index"]
        if not idx.chunks:
            raise HTTPException(409, "index is empty: upload a PDF to /papers first")
        return idx.search(req.question, req.k, req.mode, set(req.doc_ids) if req.doc_ids else None)

    def _hit(c, s):
        return {"doc_id": c.doc_id, "title": c.title, "page": c.page, "score": round(s, 4), "text": c.text}

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(state["index"].chunks), "generator": state["generator"].name}

    @app.get("/papers")
    def papers():
        seen: dict = {}
        for c in state["index"].chunks:
            seen.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.title, "chunks": 0})["chunks"] += 1
        return list(seen.values())

    @app.post("/search")
    def search(req: AskRequest):
        return [_hit(c, s) for c, s in _search(req)]

    @app.post("/ask")
    def ask(req: AskRequest):
        t0 = time.perf_counter()
        hits = _search(req)
        t1 = time.perf_counter()
        a = answer(req.question, [c for c, _ in hits], state["generator"])
        return {"answer": a.text, "grounded": a.grounded, "citations": a.citations, "generator": a.generator,
                "sources": [_hit(c, s) for c, s in hits],
                "timing_ms": {"retrieval": round((t1 - t0) * 1000, 1), "generation": round((time.perf_counter() - t1) * 1000, 1)}}

    @app.post("/papers")
    async def upload(file: UploadFile = File(...), title: str | None = Form(None)):
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(415, "only PDF files are supported")
        doc_id = Path(file.filename).stem
        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
            tmp.write(await file.read())
            tmp.flush()
            n = state["index"].add_pdf(Path(tmp.name), doc_id, title or doc_id)
        if n == 0:
            raise HTTPException(422, "no extractable text (scanned PDF?)")
        return {"doc_id": doc_id, "chunks_added": n}

    return app


app = create_app()
