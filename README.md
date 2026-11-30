# Adaptive Corrective RAG over NLP research papers

Hybrid retrieval (ChromaDB dense + BM25, fused with RRF) with an adaptive router, an LLM retrieval evaluator
and a corrective loop, Lost-in-the-Middle context ordering, and a claim-level grounding check. Claude is the LLM;
embeddings and the reranker baseline run locally.

On 12 held-out multi-paper questions it scored **0.83 correctness vs 0.48** for a dense + reranker baseline
(paired difference +0.36, 95% interval +0.22 to +0.50), at 3 LLM calls per query instead of 1.
See [`docs/results.md`](docs/results.md) for the full results, limitations and what is *not* claimed.

## Docs
- [`docs/architecture.md`](docs/architecture.md): ingestion and query-time diagrams, pipeline modes
- [`docs/results.md`](docs/results.md): setup, results, error analysis, claims and threats to validity
- `docs/example_traces.md`: real traces (generate with `python -m eval.make_traces`; about 12 API calls)

## Setup
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # add ANTHROPIC_API_KEY (TAVILY_API_KEY optional: web fallback)
python -m crag.ingest --reset   # parse Papers/, embed locally, build Chroma + BM25 (no API calls)
streamlit run app.py
```

## Run in Google Colab (inference)
1. Run `python make_submission_zip.py` to create `CRAG_submission.zip` (code, papers, docs, results; no keys, venv or index).
2. Open `CRAG_Colab.ipynb` in Colab, set the runtime to **T4 GPU**, and run the cells top to bottom. It uploads the zip, installs `requirements-colab.txt`, asks for the API keys (Colab Secrets or a prompt), rebuilds the index (about a minute on GPU, no API calls) and answers example questions with the full trace.
3. Keys: `ANTHROPIC_API_KEY` is required. `TAVILY_API_KEY` is optional and only needed for web search.

## What differs from RAG + Reranker
| Stage | Reranker baseline | This project |
|---|---|---|
| Retrieval | dense | dense + BM25 + RRF |
| Ranking | cross-encoder (always) | LLM evaluator grades chunks and returns verbatim evidence |
| Routing | none | factual / comparison / multi-hop / out-of-scope; names the papers needed and writes one claim-style query per paper |
| Cost control | none | agreement gate skips the evaluator when dense and BM25 agree |
| Bad retrieval | passed to the LLM | query rewrite loop (max 2), then Tavily web search; out-of-scope questions are answered from the web with cited sources (abstains only if no Tavily key) |
| Context order | by score | Lost-in-the-Middle (best passages first and last) |
| Output | answer | cited answer + grounding check |

## Tests (no API calls)
```
pip install -r requirements-dev.txt
python -m pytest tests -q
```

## Evaluation (costs API calls; guarded)
```
python -m eval.run_eval --dry-run                      # plan and call estimate, calls nothing
python -m eval.run_eval                                # default: 5 questions x 2 configs, about 35 calls
python -m eval.run_eval --questions eval/questions_new_v2.json --configs dense_rerank,hybrid,adaptive_litm --limit 12
python -m eval.analyze --questions eval/questions_new_v2.json     # free: tables + paired bootstrap intervals
python docs/check_numbers.py                           # free: verifies docs/results.md against the saved data
```
Runs are checkpointed per answer, rows are tagged with the pipeline version, and questions not marked
`status: reviewed` are skipped. `--full` is required to run everything.

## Layout
```
crag/        ingest, retrieval, prompts, pipeline (LangGraph), llm wrapper, config
app.py, app_pages/   Streamlit UI (chat + benchmark page)
eval/        harness, analysis, question sets, make_traces
tests/       unit tests (fusion, ordering, verdicts, graph paths with a stubbed LLM, statistics)
docs/        architecture, results, number check
```
