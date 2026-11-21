# Architecture

Diagrams are Mermaid. They render on GitHub and in VS Code (Markdown preview with the Mermaid extension).

## 1. Ingestion (offline, local, no API calls)

```mermaid
flowchart LR
    A["Papers/*.pdf<br/>(20 papers)"] --> B["PyMuPDF parse<br/>stop at References"]
    B --> C["Heading-aware blocks<br/>+ sentence chunking<br/>1100 chars, 180 overlap"]
    C --> D["bge-base-en-v1.5<br/>(local embeddings)"]
    C --> E["BM25 corpus<br/>(NFKC-normalised tokens)"]
    D --> F[("ChromaDB<br/>dense index")]
    E --> G[("bm25_corpus.json<br/>sparse index")]
```

1,232 chunks in total. NFKC normalisation folds PDF ligatures (ﬁ to fi) so keyword search matches "fine-tuning".

## 2. Query time (LangGraph state machine)

```mermaid
flowchart TD
    Q([User question]) --> R["Router (Haiku)<br/>type + papers + per-paper claim queries"]
    R -- out_of_scope --> FB
    R --> RET["Retrieve<br/>factual: hybrid<br/>comparison: per-paper hybrid<br/>multihop: sub-queries + named-paper coverage"]
    RET --> G{"Agreement gate<br/>dense and BM25 share a top-3 chunk?<br/>(factual only)"}
    G -- yes --> AG["Assemble<br/>(evaluator skipped)"]
    G -- no --> EV["Evaluator (Haiku)<br/>grade each chunk + verbatim evidence"]
    EV --> V{Verdict}
    V -- CORRECT --> AS
    V -- "AMBIGUOUS / INCORRECT<br/>and loops < 2" --> RW["Rewrite query (Haiku)"]
    RW --> RET
    V -- "AMBIGUOUS, loops exhausted" --> AS
    V -- "INCORRECT, loops exhausted" --> FB["Fallback<br/>Tavily web search<br/>(abstain only if no key)"]
    FB --> AS
    AS["Assemble<br/>drop irrelevant, best-first,<br/>Lost-in-the-Middle ordering"] --> GEN
    AG --> GEN["Generate (Sonnet)<br/>cited answer, streamed"]
    GEN --> GR["Grounding check (Haiku)<br/>claim-level support"]
    GR -- unsupported claims --> GEN
    GR --> OUT([Answer + sources + trace])
```

Notes
- Hybrid retrieval is dense top-12 plus BM25 top-12, fused by Reciprocal Rank Fusion (k = 60).
- The correction loop runs at most twice. The grounding check triggers at most one regeneration.
- The evaluator and the router are single LLM calls each; the agreement gate costs no LLM call.

## 3. Pipeline modes used in the ablation

| Mode | Retrieval | Ranking / filtering | LLM calls (typical) |
|---|---|---|---|
| `dense` | dense | none | 1 |
| `dense_rerank` | dense | cross-encoder reranker (the previous project's design) | 1 |
| `hybrid` | dense + BM25 + RRF | none | 1 |
| `hybrid_crag` | hybrid | evaluator + correction loop | about 3 |
| `adaptive` | router-driven | gate + evaluator + correction loop | about 3 |
| `adaptive_litm` | router-driven | as `adaptive` + Lost-in-the-Middle ordering | about 3 |
