// Retrieval + extractive answering, ported from paperqa/retrieval.py and
// paperqa/answer.py so the demo can run entirely in the browser.
// Pure functions only: the models are passed in, so the same file runs in
// Node (tests, evaluation) and in the page.

const STOPWORDS = new Set(
  ("a an and are as at be by does do for from has how in is it its of on or that the this to was were what " +
   "when which who why with into than then there their they used use using").split(" "));

export function tokenize(text) {
  return (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter(t => !STOPWORDS.has(t));
}

// Same formula as rank_bm25.BM25Okapi (k1=1.5, b=0.75, epsilon=0.25).
export class BM25 {
  constructor(texts, k1 = 1.5, b = 0.75, epsilon = 0.25) {
    this.k1 = k1; this.b = b;
    this.docs = texts.map(t => {
      const tf = new Map();
      for (const w of tokenize(t)) tf.set(w, (tf.get(w) || 0) + 1);
      return tf;
    });
    this.len = texts.map((_, i) => [...this.docs[i].values()].reduce((a, c) => a + c, 0));
    this.avgdl = this.len.reduce((a, c) => a + c, 0) / Math.max(1, texts.length);
    const df = new Map();
    for (const d of this.docs) for (const w of d.keys()) df.set(w, (df.get(w) || 0) + 1);
    const n = texts.length;
    this.idf = new Map();
    let sum = 0;
    const negative = [];
    for (const [w, f] of df) {
      const v = Math.log(n - f + 0.5) - Math.log(f + 0.5);
      this.idf.set(w, v);
      sum += v;
      if (v < 0) negative.push(w);
    }
    const eps = epsilon * (sum / Math.max(1, df.size));
    for (const w of negative) this.idf.set(w, eps);
  }

  scores(query) {
    const s = new Float64Array(this.docs.length);
    for (const q of tokenize(query)) {
      const idf = this.idf.get(q) || 0;
      if (!idf) continue;
      for (let i = 0; i < this.docs.length; i++) {
        const tf = this.docs[i].get(q) || 0;
        if (!tf) continue;
        s[i] += idf * (tf * (this.k1 + 1)) / (tf + this.k1 * (1 - this.b + this.b * this.len[i] / this.avgdl));
      }
    }
    return s;
  }
}

export function topK(scores, k) {
  const idx = Array.from(scores.keys());
  idx.sort((a, b) => scores[b] - scores[a] || a - b);
  return idx.slice(0, k).map(i => [i, scores[i]]);
}

// score(d) = sum over rankings of 1 / (k + rank(d)), rank counted from 1.
export function reciprocalRankFusion(rankings, k = 60) {
  const fused = new Map();
  for (const ranking of rankings)
    ranking.forEach(([idx], r) => fused.set(idx, (fused.get(idx) || 0) + 1 / (k + r + 1)));
  return [...fused.entries()].sort((a, b) => b[1] - a[1]);
}

export function denseScores(vectors, dim, q) {
  const n = vectors.length / dim;
  const s = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let dot = 0;
    const off = i * dim;
    for (let j = 0; j < dim; j++) dot += vectors[off + j] * q[j];
    s[i] = dot;
  }
  return s;
}

const SENT_SPLIT = /(?<=[.!?])\s+(?=[A-Z(])/;
const CAPTION = /^(Figure|Fig\.|Table)\s*\d/i;

export function splitSentences(text, minWords = 8) {
  return text.split(SENT_SPLIT).filter(s => s.split(/\s+/).filter(Boolean).length >= minWords && !CAPTION.test(s));
}

export const NOT_FOUND = "I could not find this in the indexed papers.";

// models: { embed(text) -> Float32Array (L2-normalised), crossScore(query, passages[]) -> number[] }
export class PaperQA {
  constructor(corpus, vectors, dim, models) {
    this.papers = new Map(corpus.papers.map(p => [p.arxiv_id, p]));
    this.chunks = corpus.chunks;
    this.vectors = vectors;
    this.dim = dim;
    this.models = models;
    this.bm25 = new BM25(this.chunks.map(c => c.text));
  }

  async search(question, k = 5, { depth = 50, candidates = 30 } = {}) {
    const q = await this.models.embed(question);
    const lexical = topK(this.bm25.scores(question), depth);
    const dense = topK(denseScores(this.vectors, this.dim, q), depth);
    const fused = reciprocalRankFusion([lexical, dense]).slice(0, candidates);
    if (!fused.length) return [];
    const scores = await this.models.crossScore(question, fused.map(([i]) => this.chunks[i].text));
    return topK(Float64Array.from(scores), k).map(([j, s]) => ({ chunk: this.chunks[fused[j][0]], score: s }));
  }

  // Extractive answer: the 2 sentences from the top passages that the
  // cross-encoder scores highest, kept in reading order, each cited [n].
  async ask(question, k = 5, nSentences = 2, searchOptions = {}) {
    const hits = await this.search(question, k, searchOptions);
    const sents = [];
    hits.forEach((h, i) => splitSentences(h.chunk.text).forEach(s => sents.push([i + 1, s])));
    if (!sents.length) return { answer: NOT_FOUND, sentences: [], sources: hits };
    const scores = await this.models.crossScore(question, sents.map(([, s]) => s));
    const best = topK(Float64Array.from(scores), nSentences).map(([j]) => j).sort((a, b) => a - b);
    const sentences = best.map(j => ({ n: sents[j][0], text: sents[j][1] }));
    return { answer: sentences.map(s => `${s.text} [${s.n}]`).join(" "), sentences, sources: hits };
  }
}

// The page and the Node scripts load the models the same way.
export const EMBED_MODEL = "Xenova/all-MiniLM-L6-v2";
export const RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2";

export async function loadModels(tf, { dtype = "q8", batch = 16, progress_callback } = {}) {
  const opts = { dtype, progress_callback };
  const extractor = await tf.pipeline("feature-extraction", EMBED_MODEL, opts);
  const tok = await tf.AutoTokenizer.from_pretrained(RERANK_MODEL, { progress_callback });
  const ce = await tf.AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL, opts);
  return {
    async embed(text) {
      const out = await extractor([text], { pooling: "mean", normalize: true });
      return out.data;
    },
    async embedMany(texts) {
      const out = await extractor(texts, { pooling: "mean", normalize: true });
      return out.data;
    },
    async crossScore(query, passages) {
      const scores = [];
      for (let i = 0; i < passages.length; i += batch) {
        const part = passages.slice(i, i + batch);
        const inputs = tok(new Array(part.length).fill(query), { text_pair: part, padding: true, truncation: true });
        const { logits } = await ce(inputs);
        scores.push(...Array.from(logits.data));
      }
      return scores;
    },
  };
}
