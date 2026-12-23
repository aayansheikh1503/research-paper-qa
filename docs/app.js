import * as tf from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
import { PaperQA, loadModels } from "./engine.js";

const EXAMPLES = [
  "By how much does ColBERTv2 reduce the space footprint of late interaction models?",
  "What are the two strategies RAPTOR uses for querying its tree?",
  "What are reflection tokens in Self-RAG?",
  "How long would plain BERT take to find the most similar pair in 10,000 sentences?",
  "How much does ReAct beat imitation and reinforcement learning on ALFWorld and WebShop?",
];

const $ = id => document.getElementById(id);
const status = t => { $("status").textContent = t; };
const esc = s => s.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pdfLink = (doc, page) => `https://arxiv.org/pdf/${doc}#page=${page}`;

let qa;

async function init() {
  status("Loading the papers…");
  const [corpus, buf] = await Promise.all([
    fetch("data/chunks.json").then(r => r.json()),
    fetch("data/vectors.bin").then(r => r.arrayBuffer()),
  ]);
  const rows = corpus.papers.map(p =>
    `<tr><td>${esc(p.title)}</td><td><a href="https://arxiv.org/abs/${p.arxiv_id}">${p.arxiv_id}</a></td><td>${p.license}</td></tr>`);
  document.querySelector("#papers tbody").innerHTML = rows.join("");

  const loaded = new Map();
  const models = await loadModels(tf, {
    progress_callback: e => {
      if (e.status === "progress" && e.total) {
        loaded.set(e.file + e.name, [e.loaded, e.total]);
        let a = 0, t = 0;
        for (const [l, tt] of loaded.values()) { a += l; t += tt; }
        status(`Downloading the models (first visit only): ${(a / 1e6).toFixed(0)} of ${(t / 1e6).toFixed(0)} MB`);
      }
    },
  });
  qa = new PaperQA(corpus, new Float32Array(buf), 384, models);
  for (const ex of EXAMPLES) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = ex;
    b.onclick = () => { $("q").value = ex; run(); };
    $("examples").append(b);
  }
  $("ask").disabled = false;
  status(`Ready. ${corpus.chunks.length} passages from ${corpus.papers.length} papers.`);
  const fromUrl = new URLSearchParams(location.search).get("q");
  if (fromUrl) { $("q").value = fromUrl; run(); }
}

function highlight(text, sentences) {
  let out = esc(text);
  for (const s of sentences) out = out.replace(esc(s), `<mark>${esc(s)}</mark>`);
  return out;
}

async function run() {
  const question = $("q").value.trim();
  if (!qa || !question) return;
  $("ask").disabled = true;
  status("Searching and re-ranking… this takes a few seconds.");
  const t0 = performance.now();
  try {
    const a = await qa.ask(question);
    const titles = new Map([...qa.papers.values()].map(p => [p.arxiv_id, p.title]));
    $("answer").innerHTML = a.sentences.length
      ? a.sentences.map(s => {
          const c = a.sources[s.n - 1].chunk;
          return `<p><q>${esc(s.text)}</q> <sup><a href="#src${s.n}">[${s.n}]</a></sup><br>` +
                 `<small>${esc(titles.get(c.doc))}, page ${c.page}</small></p>`;
        }).join("")
      : `<p>${esc(a.answer)}</p>`;
    $("sources").innerHTML = a.sources.map((h, i) => {
      const c = h.chunk;
      const used = a.sentences.filter(s => s.n === i + 1).map(s => s.text);
      return `<li id="src${i + 1}"><div class="src-head">${esc(titles.get(c.doc))}, ` +
             `<a href="${pdfLink(c.doc, c.page)}" target="_blank" rel="noopener">page ${c.page}</a></div>` +
             `<div class="src-text">${highlight(c.text, used)}</div></li>`;
    }).join("");
    $("results").hidden = false;
    status(`Answered in ${((performance.now() - t0) / 1000).toFixed(1)} s.`);
    history.replaceState(null, "", `?q=${encodeURIComponent(question)}`);
  } catch (err) {
    status(`Something went wrong: ${err.message}`);
  } finally {
    $("ask").disabled = false;
  }
}

$("form").addEventListener("submit", e => { e.preventDefault(); run(); });
init().catch(err => status(`Could not load the demo: ${err.message}. Try reloading the page.`));
