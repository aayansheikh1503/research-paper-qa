"""Evaluate retrieval (and, optionally, answers) on data/questions.jsonl.

Each question has gold pages: the pages of its paper that contain a verbatim
evidence phrase. A retrieved chunk is relevant if it comes from a gold page.

    python scripts/evaluate.py                 # retrieval metrics for all 4 retrievers
    python scripts/evaluate.py --answers       # + extractive answer citation accuracy
    LLM_API_KEY=... python scripts/evaluate.py --answers --llm   # + LLM answers
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paperqa.answer import ExtractiveGenerator, LLMGenerator, answer  # noqa: E402
from paperqa.index import MODES, PaperIndex, load_embedder  # noqa: E402

KS = (1, 3, 5, 10)


def load_questions() -> list[dict]:
    return [json.loads(line) for line in open(ROOT / "data" / "questions.jsonl")]


def is_relevant(chunk, q: dict) -> bool:
    return chunk.doc_id == q["arxiv_id"] and chunk.page in q["gold_pages"]


def eval_retrieval(idx: PaperIndex, qs: list[dict], mode: str) -> dict:
    hits = {k: 0 for k in KS}
    rr, lat, misses = [], [], []
    retr = idx.retriever(mode)
    retr.search("warm up", 1)
    for q in qs:
        t = time.perf_counter()
        res = retr.search(q["question"], max(KS))
        lat.append((time.perf_counter() - t) * 1000)
        rel = [is_relevant(idx.chunks[i], q) for i, _ in res]
        first = next((r for r, ok in enumerate(rel, start=1) if ok), None)
        rr.append(1 / first if first else 0.0)
        for k in KS:
            hits[k] += any(rel[:k])
        if not any(rel[:5]):
            misses.append(q["id"])
    n = len(qs)
    return {**{f"recall@{k}": round(hits[k] / n, 3) for k in KS}, "mrr@10": round(statistics.mean(rr), 3),
            "median_latency_ms": round(statistics.median(lat), 1), "missed_at_5": misses}


def eval_answers(idx: PaperIndex, qs: list[dict], gen, mode: str, k: int = 5) -> dict:
    """Citation accuracy: share of answers whose citations include a gold page.
    Citation precision: share of all citations that point at a gold page."""
    any_gold, cited_ok, cited_all, grounded, rows = 0, 0, 0, 0, []
    for q in qs:
        chunks = [c for c, _ in idx.search(q["question"], k, mode)]
        a = answer(q["question"], chunks, gen)
        ok = [c["doc_id"] == q["arxiv_id"] and c["page"] in q["gold_pages"] for c in a.citations]
        any_gold += any(ok)
        cited_ok += sum(ok)
        cited_all += len(ok)
        grounded += a.grounded
        rows.append({"id": q["id"], "question": q["question"], "answer": a.text, "citations": a.citations,
                     "cites_gold_page": any(ok), "reference": q["answer"]})
    n = len(qs)
    return {"answers_citing_a_gold_page": round(any_gold / n, 3),
            "citation_precision": round(cited_ok / max(1, cited_all), 3),
            "answers_with_citations": round(grounded / n, 3), "examples": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(ROOT / "index"))
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--llm", action="store_true")
    args = ap.parse_args()
    idx = PaperIndex.load(args.index, load_embedder())
    qs = load_questions()
    report = {"n_questions": len(qs), "n_chunks": len(idx.chunks), "retrieval": {}}
    for mode in MODES:
        report["retrieval"][mode] = eval_retrieval(idx, qs, mode)
        print(mode, {k: v for k, v in report["retrieval"][mode].items() if k != "missed_at_5"}, flush=True)
    if args.answers:
        gens = [ExtractiveGenerator(idx.embedder), ExtractiveGenerator(idx.embedder, idx.cross_encoder())] + ([LLMGenerator()] if args.llm else [])
        report["answers"] = {}
        for g in gens:
            res = eval_answers(idx, qs, g, "hybrid_rerank")
            report["answers"][g.name] = res
            print(g.name, {k: v for k, v in res.items() if k != "examples"}, flush=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "eval.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
