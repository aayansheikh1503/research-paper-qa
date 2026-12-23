// Embed docs/data/chunks.json with the same quantised MiniLM the browser uses
// and write docs/data/vectors.bin (float32, little-endian, 384 per chunk).
import { readFileSync, writeFileSync } from "node:fs";
import * as tf from "@huggingface/transformers";
import { loadModels } from "../docs/engine.js";

if (process.env.LOCAL_MODELS) { tf.env.allowRemoteModels = false; tf.env.localModelPath = process.env.LOCAL_MODELS; }
const root = new URL("../docs/data/", import.meta.url);
const corpus = JSON.parse(readFileSync(new URL("chunks.json", root)));
const models = await loadModels(tf);
const texts = corpus.chunks.map(c => c.text);
const parts = [];
const t0 = Date.now();
for (let i = 0; i < texts.length; i += 32) parts.push(await models.embedMany(texts.slice(i, i + 32)));
const out = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
let off = 0;
for (const p of parts) { out.set(p, off); off += p.length; }
writeFileSync(new URL("vectors.bin", root), Buffer.from(out.buffer));
console.log(`${texts.length} chunks x ${out.length / texts.length} dims in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
