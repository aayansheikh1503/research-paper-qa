# Research Paper Q&A

![tests](https://github.com/aayansheikh1503/research-paper-qa/actions/workflows/tests.yml/badge.svg)

Ask questions about a collection of research papers and get answers that **cite the paper and page** they
came from. Built as a retrieval-augmented generation (RAG) service with a measured retrieval pipeline:
BM25, dense embeddings, hybrid fusion and cross-encoder re-ranking, each scored on a labelled question set.

- FastAPI service with a small web UI, PDF upload, and an OpenAI-compatible LLM backend (Groq, OpenAI, Ollama…)
- Works without any API key: an extractive mode answers with the best-matching sentences, still cited
- Citation checking: every `[n]` in an answer must point to a source that was actually retrieved
- 49 hand-labelled questions over 10 well-known NLP papers, with Recall@k and MRR for every retriever
- Docker image with models and index baked in; tests run in CI without downloading any model
- **[Live demo](https://aayansheikh1503.github.io/research-paper-qa/)** that runs the same pipeline in the browser (see below)

## Results

Corpus: 10 arXiv papers (Transformer, BERT, Sentence-BERT, DPR, ColBERT, RAG, LoRA, ReAct, Toolformer,
Self-RAG), split into 949 chunks of 150 words. Questions: 49, written by reading the papers. Each has a
verbatim **evidence phrase**, and its gold pages are the pages where that phrase appears
(`data/questions.jsonl`). A retrieved chunk counts as correct if it is on a gold page.

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Median latency (4-core CPU) |
|---|---|---|---|---|---|---|
| BM25 | 0.571 | 0.673 | 0.776 | 0.857 | **0.652** | 1 ms |
| Dense (MiniLM) | 0.408 | 0.694 | 0.714 | 0.796 | 0.560 | 13 ms |
| Hybrid (RRF) | 0.429 | 0.653 | 0.714 | 0.878 | 0.565 | 12 ms |
| **Hybrid + cross-encoder re-rank** | 0.469 | **0.776** | **0.837** | **0.939** | 0.633 | 910 ms |

**What the numbers say**

- **BM25 beats dense embeddings here.** The questions name specific things ("BERT-Large", "MaxSim", "warmup"),
  and exact term matching is very good at that. Part of the reason is that I wrote the questions while
  reading the papers, so they share vocabulary with the text. Real users' paraphrased questions would favour
  dense retrieval more.
- **Hybrid fusion alone did not help at k = 5**, because the dense list pulls in near-misses that push BM25's
  correct hits down. It does help at k = 10.
- **Re-ranking is what makes hybrid pay off**: the cross-encoder reads question and passage together and
  lifts Recall@5 from 0.71 to 0.84 and Recall@10 to 0.94. The cost is latency: it scores 30 candidates per query.

**Answers without an LLM** (extractive mode, top 5 re-ranked passages):

| Sentence scorer | Answers citing a gold page | Citation precision |
|---|---|---|
| Embedding similarity | 0.592 | 0.375 |
| **Cross-encoder** (used by default) | **0.633** | **0.473** |

"Answers citing a gold page" is the share of answers with at least one citation on a gold page. "Citation precision"
is the share of all citations that land on a gold page.

LLM answers are supported (`LLM_API_KEY=... python scripts/evaluate.py --answers --llm`) but are not in
this table: I haven't run them yet, so I'm not reporting a number for them.

## Live demo (in the browser)

**https://aayansheikh1503.github.io/research-paper-qa/**

The demo is a static page on GitHub Pages, so there is no server to pay for or keep awake. The retrieval
pipeline is ported to JavaScript (`docs/engine.js`) and the two models run in the browser with
[Transformers.js](https://github.com/huggingface/transformers.js) (quantised ONNX versions of the same
MiniLM embedder and ms-marco cross-encoder). The first visit downloads up to 75 MB (two 23 MB models plus
the WebAssembly runtime); the browser caches them.

- **Extractive only.** No LLM key can be kept secret on a static page, so the demo always answers with the
  2 best sentences from the papers, quoted word for word and cited. The page says so above the search box.
- **Different papers.** The page has to ship the passage text to the browser, so it uses 9 papers whose
  arXiv licence allows sharing (CC BY / CC BY-SA), listed in `data/demo_papers.json`. Most of the 10
  evaluation papers are under arXiv's default licence, which does not allow that.
- **Checked against the Python version.** `data/demo_questions.jsonl` adds 12 labelled questions for the new
  papers; with the 14 existing questions on the 3 shared papers that makes 26.

| Same 26 questions, same 895 chunks | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Answer cites a gold page |
|---|---|---|---|---|---|
| Python (PyTorch models) | 0.346 | 0.808 | 0.885 | 0.553 | 0.538 |
| Browser engine (JS + quantised ONNX, run in Node) | 0.385 | 0.808 | 0.885 | 0.570 | 0.500 |

The JS engine finds the right page as often as the Python one; the small differences come from the
8-bit models. An answer takes about 1.2 s in Node and about 4 s in headless Chromium on a 4-core cloud VM.
GitHub Pages can't set the cross-origin isolation headers that WebAssembly threads need, so the page
adds them with a small service worker ([coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker),
MIT). Without it the models run on one thread and answers take about 2.5 times longer.

Rebuild or re-check the demo:

```bash
python scripts/build_web_demo.py           # download the 9 PDFs, chunk -> docs/data/chunks.json
cd web && npm ci
node embed_corpus.mjs                      # MiniLM vectors -> docs/data/vectors.bin
npm test                                   # engine unit tests (BM25 and RRF match the Python numbers)
node evaluate.mjs                          # writes reports/web_demo_eval.json
```

## How it works

```mermaid
flowchart LR
    P[PDFs] --> X[pypdf: text per page<br/>fix ligatures + hyphenation]
    X --> C[150-word chunks, 30 overlap<br/>never cross a page]
    C --> B[BM25 index]
    C --> E[MiniLM embeddings<br/>384-d, normalised]
    Q[Question] --> B & E
    B --> F[Reciprocal rank fusion]
    E --> F
    F --> R[Cross-encoder re-rank<br/>top 30 -> top 5]
    R --> G[LLM or extractive answer<br/>with numbered sources]
    G --> V[Citation check]
```

1. **Ingestion** (`paperqa/ingest.py`). pypdf extracts each page. PDF text is messy: `ﬁ` ligatures, words split
   across lines ("repre- sentation"). These are normalised first, or exact-term search misses them.
   Chunks stay inside a page so every answer can cite a page number. The 30-word overlap means a sentence
   on a chunk boundary is still whole in one chunk.
2. **BM25** (`paperqa/retrieval.py`). Classic term-frequency ranking with stop-words removed. Strong for
   names, numbers and jargon.
3. **Dense retrieval**. `all-MiniLM-L6-v2` turns each chunk into a 384-number vector. Vectors are normalised
   once, so one matrix-vector product gives cosine similarity to every chunk. It finds paraphrases that share no
   words with the question.
4. **Reciprocal rank fusion**. Combines the two lists by rank, `score = Σ 1/(60 + rank)`. Ranks are used because
   BM25 scores and cosine similarities are on different scales and can't be added directly.
5. **Re-ranking**. `cross-encoder/ms-marco-MiniLM-L-6-v2` reads (question, passage) pairs jointly. It is much more
   accurate than comparing two separate embeddings, but too slow to run on every chunk, so it only re-orders
   the top 30 from fusion.
6. **Answering** (`paperqa/answer.py`). With an API key, the LLM gets the numbered sources and must cite them,
   or reply "I could not find this in the indexed papers." Without a key, the extractive generator returns the
   two sentences the cross-encoder scores highest. In both modes, citations pointing to sources that don't exist
   are removed, and an answer with no valid citation is marked `grounded: false`.

## Run it

```bash
git clone https://github.com/aayansheikh1503/research-paper-qa.git
cd research-paper-qa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_papers.py     # the 10 evaluation papers from arXiv
python scripts/build_index.py         # chunk + embed (about a minute on CPU)
uvicorn paperqa.api:app               # web UI at http://localhost:8000, API docs at /docs
python cli.py "How does LoRA reduce the number of trainable parameters?"
```

Use an LLM for full answers (any OpenAI-compatible API; Groq has a free tier):

```bash
export LLM_API_KEY=...                                   # defaults: Groq, llama-3.3-70b-versatile
export LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_MODEL=llama-3.3-70b-versatile
```

Docker (downloads the papers and builds the index inside the image):

```bash
docker build -t paper-qa . && docker run -p 8000:8000 -e LLM_API_KEY paper-qa
```

API:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Why is attention scaled by 1/sqrt(d_k)?", "k": 5, "mode": "hybrid_rerank"}'
curl -s localhost:8000/papers -F file=@my_paper.pdf      # add your own paper
```

## Reproduce the evaluation

```bash
pip install -r requirements-dev.txt
pytest -q                                   # 15 tests, no model download needed
python scripts/evaluate.py --answers        # writes reports/eval.json
```

## Project structure

```
paperqa/
  ingest.py      PDF text, normalisation, chunking
  retrieval.py   BM25, dense, reciprocal rank fusion, cross-encoder re-ranker
  index.py       build / save / load, retriever selection
  answer.py      LLM and extractive generators, citation validation
  api.py         FastAPI app (+ static/index.html UI)
scripts/         download papers, build index, evaluate, build the web demo corpus
data/            paper lists and the labelled question sets
docs/            the GitHub Pages demo (index.html, app.js, engine.js, data/)
web/             Node scripts to embed, test and evaluate the demo engine
cli.py           command-line questions
```

## Limitations and next steps

- 49 questions is a small test set: one question is about 2 points of Recall@5. Treat differences of a few
  points as noise.
- Gold labels are pages containing an evidence phrase. A correct passage on another page (an abstract
  restating a result, say) is counted as a miss, so the scores are a lower bound.
- Tables, equations and figures come out of pypdf as jumbled text. A layout-aware parser (e.g. GROBID) would help.
- Next: LLM-as-judge faithfulness scoring once answers come from an LLM, and a FAISS index for corpora past
  ~100k chunks (exact search is fine at this size).
