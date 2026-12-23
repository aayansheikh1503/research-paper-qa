// Unit tests for docs/engine.js. Expected numbers come from the Python
// implementation (rank_bm25 and paperqa.retrieval) on the same inputs.
import test from "node:test";
import assert from "node:assert/strict";
import { BM25, PaperQA, reciprocalRankFusion, splitSentences, tokenize, topK } from "../docs/engine.js";

const TEXTS = ["The cat sat on the mat.", "Dogs chase cats in the park.", "A transformer uses attention layers.",
               "Attention is all you need for translation.", "The park has a cat and a dog."];

test("tokenize lowercases and drops stopwords", () => {
  assert.deepEqual(tokenize("What is the Attention in BERT-base?"), ["attention", "bert", "base"]);
});

test("BM25 scores match rank_bm25", () => {
  const s = new BM25(TEXTS).scores("cat attention");
  [0.371684, 0.0, 0.328688, 0.294607, 0.371684].forEach((v, i) => assert.ok(Math.abs(s[i] - v) < 1e-5, `doc ${i}: ${s[i]}`));
  assert.deepEqual(topK(s, 5).map(([i]) => i), [0, 4, 2, 3, 1]);
});

test("reciprocal rank fusion matches the Python version", () => {
  const fused = reciprocalRankFusion([[[1, 0], [2, 0], [3, 0]], [[3, 0], [1, 0], [4, 0]]]);
  assert.deepEqual(fused.map(([i]) => i), [1, 3, 2, 4]);
  assert.ok(Math.abs(fused[0][1] - 0.03252247488101534) < 1e-12);
});

test("sentence splitter drops short sentences and captions", () => {
  const text = "Short one. Table 2: results on all of the eight datasets we used. " +
               "This sentence is long enough to be kept as an answer. (Next) sentence also has more than eight words in it.";
  assert.deepEqual(splitSentences(text), ["This sentence is long enough to be kept as an answer.",
                                          "(Next) sentence also has more than eight words in it."]);
});

test("ask cites the passage each sentence came from", async () => {
  const corpus = {
    papers: [{ arxiv_id: "x", title: "X" }],
    chunks: TEXTS.map((t, i) => ({ id: `x:p${i + 1}:c0`, doc: "x", page: i + 1,
                                   text: `${t} This passage number ${i} has enough words to count as a sentence.` })),
  };
  const words = ["cat", "dog", "transformer", "attention", "park"];
  const vec = t => Float32Array.from(words, w => (t.toLowerCase().includes(w) ? 1 : 0));
  const fake = { embed: async t => vec(t), crossScore: async (q, ps) => ps.map(p => (p.includes("transformer") ? 5 : 0) + (p.includes("2 has") ? 3 : 0)) };
  const vectors = new Float32Array(TEXTS.length * words.length);
  corpus.chunks.forEach((c, i) => vectors.set(vec(c.text), i * words.length));
  const qa = new PaperQA(corpus, vectors, words.length, fake);
  const a = await qa.ask("Which transformer uses attention?");
  assert.equal(a.sources[0].chunk.page, 3);
  assert.equal(a.sentences.length, 2);
  for (const s of a.sentences) assert.ok(a.sources[s.n - 1].chunk.text.includes(s.text));
  assert.match(a.answer, /\[1\]/);
});
