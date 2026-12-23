// Evaluate the in-browser pipeline (quantised ONNX models, JS retrieval) on the
// demo corpus. Questions: data/demo_questions.jsonl plus the questions in
// data/questions.jsonl whose paper is also in the demo corpus.
//   node evaluate.mjs  ->  prints metrics, writes ../reports/web_demo_eval.json
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import * as tf from "@huggingface/transformers";
import { PaperQA, loadModels } from "../docs/engine.js";

if (process.env.LOCAL_MODELS) { tf.env.allowRemoteModels = false; tf.env.localModelPath = process.env.LOCAL_MODELS; }
const root = new URL("../", import.meta.url);
const read = p => readFileSync(new URL(p, root), "utf8");
const corpus = JSON.parse(read("docs/data/chunks.json"));
const buf = readFileSync(new URL("docs/data/vectors.bin", root));
const vectors = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
const inCorpus = new Set(corpus.papers.map(p => p.arxiv_id));
const lines = s => s.split("\n").filter(Boolean).map(l => JSON.parse(l));
const qs = [...lines(read("data/demo_questions.jsonl")),
            ...lines(read("data/questions.jsonl")).filter(q => inCorpus.has(q.arxiv_id))];

const qa = new PaperQA(corpus, vectors, 384, await loadModels(tf));
const gold = (c, q) => c.doc === q.arxiv_id && q.gold_pages.includes(c.page);
const KS = [1, 3, 5, 10];
const hits = Object.fromEntries(KS.map(k => [k, 0]));
let rr = 0, citesGold = 0;
const lat = [], rows = [];
await qa.ask("warm up");
for (const q of qs) {
  const t = performance.now();
  const res = await qa.search(q.question, 10);
  const a = await qa.ask(q.question);
  lat.push(performance.now() - t);
  const rel = res.map(h => gold(h.chunk, q));
  const first = rel.indexOf(true);
  rr += first >= 0 ? 1 / (first + 1) : 0;
  for (const k of KS) hits[k] += rel.slice(0, k).some(Boolean);
  const ok = a.sentences.some(s => gold(a.sources[s.n - 1].chunk, q));
  citesGold += ok;
  rows.push({ id: q.id, question: q.question, answer: a.answer, cites_gold_page: ok });
}
const n = qs.length;
lat.sort((a, b) => a - b);
const report = {
  n_questions: n, n_chunks: corpus.chunks.length, models: "Xenova/all-MiniLM-L6-v2 + Xenova/ms-marco-MiniLM-L-6-v2 (q8 ONNX)",
  ...Object.fromEntries(KS.map(k => [`recall@${k}`, +(hits[k] / n).toFixed(3)])),
  "mrr@10": +(rr / n).toFixed(3),
  answers_citing_a_gold_page: +(citesGold / n).toFixed(3),
  median_search_plus_answer_ms_node: Math.round(lat[Math.floor(n / 2)]),
  examples: rows,
};
mkdirSync(new URL("reports/", root), { recursive: true });
writeFileSync(new URL("reports/web_demo_eval.json", root), JSON.stringify(report, null, 2));
const { examples, ...summary } = report;
console.log(summary);
