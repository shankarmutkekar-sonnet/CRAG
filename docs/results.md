# Results

## 1. Setup

**Corpus.** 20 NLP/LLM research papers (`Papers/`), parsed and chunked into 1,232 passages (about 1,100 characters, 180 overlap), embedded locally with `BAAI/bge-base-en-v1.5` and stored in ChromaDB, with a parallel BM25 index.

**Systems compared.** Six pipelines of increasing capability (details in `docs/architecture.md`):

| System | What it adds |
|---|---|
| Dense | Dense retrieval only |
| Dense + reranker | Cross-encoder reranker (`bge-reranker-base`). *A re-implementation of the architecture of the earlier project, not the original system.* |
| Hybrid | BM25 + dense retrieval fused by Reciprocal Rank Fusion |
| Hybrid + CRAG | An LLM evaluator grades each chunk and triggers query rewriting, up to two rounds |
| Adaptive CRAG | A router that classifies the question, names the papers it needs, writes one focused query per paper, and an agreement gate that skips the evaluator when dense and BM25 agree |
| Adaptive CRAG + LitM | As above, with Lost-in-the-Middle context ordering (strongest passages first and last) |

**Models.** Generation: Claude Sonnet. Router, evaluator, query rewriting, grounding check **and the judge**: Claude Haiku.

**Metrics.** *Gold-paper recall*: share of the papers needed to answer that appear in the context passed to the generator. *Context precision*: share of context chunks from gold papers. *Correctness* and *faithfulness*: scored 0 to 1 by an LLM judge against a reference answer and the retrieved context, respectively. Also LLM calls per query (excluding the judge) and wall-clock latency.

**Statistics.** Differences are reported as the mean of per-question paired differences with a 95% percentile bootstrap interval (5,000 resamples over questions). An interval that excludes 0 is treated as evidence of a real difference. All results are from a single run per configuration.

**Two question sets, used differently.**

| Set | Questions | Role |
|---|---|---|
| Development | 29 (12 factual, 7 comparison, 6 multi-hop, 4 out-of-scope) | Used throughout development. The router was tuned on four of its hard questions. |
| Held-out | 12 (7 comparison, 5 multi-hop) | Drafted before the router fixes of section 4, but never run through the pipeline until it was frozen at version `v3-claim-style-paperqueries`. Reviewed and corrected against the PDFs afterwards, then run once; the pipeline was not changed after seeing these results. |

Reference answers were drafted with LLM assistance and then checked claim by claim against the paper texts by the project author. Six of the twelve held-out questions needed corrections during that review.

## 2. Held-out results (primary evidence)

12 multi-paper questions, single run.

| System | Correctness | Gold-paper recall | Context precision | Faithfulness | LLM calls | Latency (s) |
|---|---|---|---|---|---|---|
| Dense + reranker | 0.475 | 0.750 | 1.000 | 0.953 | 1.0 | 13.3 |
| Hybrid | 0.548 | 0.736 | 0.931 | 0.944 | 1.0 | 6.1 |
| **Adaptive CRAG + LitM** | **0.834** | **0.972** | 1.000 | 0.960 | 3.0 | 13.6 |

**Paired differences (95% bootstrap interval)**

| Comparison | Metric | Difference | Interval | Excludes 0 |
|---|---|---|---|---|
| Adaptive + LitM vs Dense + reranker | Correctness | +0.359 | [+0.217, +0.504] | yes |
| Adaptive + LitM vs Hybrid | Correctness | +0.286 | [+0.131, +0.454] | yes |
| Hybrid vs Dense + reranker | Correctness | +0.073 | [-0.062, +0.212] | no |
| Adaptive + LitM vs Dense + reranker | Gold-paper recall | +0.222 | [+0.097, +0.347] | yes |
| Adaptive + LitM vs Dense + reranker | Faithfulness | +0.007 | [-0.006, +0.021] | no |

**By question type (correctness).** Comparison (n=7): adaptive 0.859, reranker 0.450, hybrid 0.411. Multi-hop (n=5): adaptive 0.800, reranker 0.510, hybrid 0.740.

**Per question.** Adaptive + LitM scored higher than the reranker baseline on 10 of 12 questions, tied on one (PagedAttention and MemGPT, 0.95 each), and was lower on one (RAGAS and GraphRAG, 0.90 vs 0.95). The largest gains were on FlashAttention vs PagedAttention (+0.75), LLaMA vs Chinchilla (+0.66), Chain-of-Thought vs Toolformer (+0.60) and FlashAttention vs Lost in the Middle (+0.60). The weakest adaptive answer was the GPT-3 undertraining question (0.50).

**Cost.** The adaptive system makes 3 LLM calls per query against 1 for the baselines. Its latency matches the reranker (13.6 s vs 13.3 s) and is 2.2 times that of hybrid retrieval (6.1 s). Adaptive answers were shorter (237 words) than the baselines' (290 and 292), so the correctness gain is not explained by answer length.

**Interpretation.** On questions that need evidence from several papers, the adaptive system improves correctness by about 0.36 over a dense + reranker baseline, and the data are consistent with the gain coming from retrieval: the baselines retrieved on average only about three quarters of the needed papers, and the adaptive system retrieved nearly all of them. Faithfulness is essentially unchanged across systems (about 0.95), so the gain is in completeness and correctness, not in fewer hallucinations.

## 3. Development-set results (29 questions)

Run with an early version of the router, before the router fixes described in section 4. Reported for context, because the held-out result partly confirms the pattern first seen here.

| System | Correctness | Context precision | Faithfulness | LLM calls | Latency (s) |
|---|---|---|---|---|---|
| Dense | 0.753 | 0.833 | 0.969 | 1.0 | 5.1 |
| Dense + reranker | 0.791 | 0.847 | 0.957 | 1.0 | 10.5 |
| Hybrid | 0.804 | 0.773 | 0.957 | 1.0 | 4.9 |
| Hybrid + CRAG | 0.802 | 0.903 | 0.950 | 3.2 | 11.4 |
| Adaptive CRAG | 0.815 | 0.883 | 0.956 | 3.0 | 9.8 |
| Adaptive CRAG + LitM | 0.843 | 0.883 | 0.971 | 2.8 | 9.4 |

Correctness by question type: factual questions were flat across systems (0.91 to 0.93); comparison rose from 0.517 (dense) to 0.679 (adaptive + LitM); multi-hop from 0.528 to 0.795; out-of-scope questions were 1.0 for every system, including dense retrieval, so abstention does not distinguish the systems.

Selected paired differences in correctness (95% interval), all 29 questions / the 13 comparison and multi-hop questions:

| Comparison | All questions | Hard questions only |
|---|---|---|
| Hybrid vs Dense | +0.051 [+0.007, +0.106] | +0.101 [+0.009, +0.205] |
| Hybrid vs Dense + reranker | +0.012 [-0.025, +0.049] | +0.015 [-0.067, +0.095] |
| Hybrid + CRAG vs Hybrid | -0.001 [-0.049, +0.050] | +0.013 [-0.092, +0.120] |
| Adaptive vs Hybrid + CRAG | +0.013 [-0.035, +0.066] | +0.025 [-0.077, +0.128] |
| Adaptive + LitM vs Adaptive | +0.028 [-0.014, +0.069] | +0.071 [-0.015, +0.148] |
| Adaptive + LitM vs Dense + reranker | +0.051 [-0.008, +0.121] | +0.125 [-0.001, +0.255] |

On the development set the full system's advantage over the reranker baseline was suggestive but not established (the interval for the hard questions just includes 0). The held-out set was built to test that pattern, and it held.

**Agreement gate.** The gate skipped the evaluator on 7 of 12 factual development questions (58%). In an offline check, in all seven the chunk both retrievers agreed on came from the correct paper. The gate's cost saving was small in practice: the router adds a call, so adaptive used 3.0 calls per query against 3.2 for hybrid + CRAG.

**Evaluator effect.** The evaluator raised context precision (0.773 for hybrid to 0.903 for hybrid + CRAG) without changing correctness (0.804 vs 0.802).

## 4. What drove the improvement

**Baselines miss papers.** For the 13 comparison and multi-hop development questions, the top 6 chunks contained only 66.7% (dense), 66.7% (reranker) and 70.5% (hybrid) of the papers needed. The metric used during early development, which asked only whether *any* gold paper appeared, was 1.0 for every system and hid this. For the held-out questions the baselines reach 75% and 74%.

**Router changes, in order.** Per-paper retrieval guarantees both sides of a comparison are retrieved, but three further problems were found by reading failures:

1. The router only identified papers the question named, so "RLHF with PPO" did not retrieve the InstructGPT paper (recall 0.5). Fix: show the router each paper's real title.
2. Each per-paper search used the whole question, which for "BERT vs GPT-3" was dominated by BERT terms. Fix: the router writes one focused query per paper.
3. Topic-style queries ("Chinchilla scaling conclusions") missed the passage stating the central finding, while a query phrased as the claim itself retrieved it at rank 1 to 4. Fix: ask the router for claim-style queries.

Correctness on the four development questions used for this work, by router version:

| Question | v1 | v2 | v3 |
|---|---|---|---|
| DPO vs RLHF | 0.75 | 0.90 | 0.95 |
| LoRA vs QLoRA | 0.70 | 0.75 | 0.65 |
| BERT vs GPT-3 | 0.40 | 0.60 | 0.60 |
| Kaplan vs Chinchilla | 0.60 | 0.30 | 0.85 |
| Mean | 0.613 | 0.637 | 0.762 |

This table is a record of debugging, not evidence of improvement: the changes were designed from these exact failures, the improvement is concentrated in the one question the third fix targeted, and the other three questions were flat (mean 0.750 for v2 versus 0.733 for v3). The held-out set in section 2 is the independent test. The example used in the router prompt was checked to appear in none of the question or reference texts.

## 5. Claims the evidence supports

1. On comparison and multi-hop questions, the adaptive system improves correctness over a dense + reranker baseline by about 0.36 (95% interval +0.22 to +0.50, n = 12, single run).
2. The improvement coincides with a large increase in gold-paper recall (0.75 to 0.97), and the system makes 3 LLM calls per query instead of 1 at a latency equal to the reranker's.
3. Hybrid retrieval alone matches the reranker baseline on correctness (+0.07, interval includes 0) at about half the latency on the held-out set (6.1 s vs 13.3 s), and beats dense-only retrieval on the development set (+0.051, interval excludes 0).

## 6. Claims the evidence does not support

- **Better on every kind of question.** Factual questions were flat on the development set, and the held-out set contains only multi-paper questions, chosen because retrieval is hard there. Several name both papers outright, which makes routing easy.
- **An improvement over the original earlier project.** The baseline here is a re-implementation on this corpus, not the original system, and no data from the original exist.
- **That each component helps.** The adaptive configuration bundles routing, per-paper retrieval, the evaluator and context ordering. Development-set differences between adjacent configurations (evaluator, routing, ordering) all had intervals that include 0. The effect of Lost-in-the-Middle ordering in particular is not established (+0.028, interval includes 0).
- **Lower hallucination.** Faithfulness is about 0.95 for every system.
- **Anything about out-of-scope handling.** Those four dev questions were scored when no web key was configured, so "correct" meant abstaining (all systems scored 1.0). Out-of-scope questions are now answered from web search and scored against a `WEB_ANSWER` reference (`eval/questions_extra.jsonl`); that comparison has not been run.

## 7. Threats to validity

- **Small samples.** 12 held-out and 29 development questions. One question moves a per-type mean by 0.1 to 0.2.
- **A single run per configuration.** Run-to-run variation from the LLM calls was not measured. Two configurations with the same design differed by 0.2 LLM calls per query on the development set, a visible sign of this randomness.
- **The judge.** Claude Haiku scores answers generated by Claude Sonnet against references, so the judge and the generator are from the same model family. Judge scores were not validated against human scores.
- **The question sets.** Reference answers were drafted with LLM assistance, and the held-out questions were selected as multi-paper questions. The held-out gold-paper lists define the recall metric.
- **Tuning on development data.** The router was tuned on four development questions; those are excluded from the held-out claim. The held-out set was not used for tuning.
- **Single corpus.** 20 papers on one topic. Results may not transfer to a larger or more diverse corpus.

## 8. Reproducing

```
pip install -r requirements.txt
python -m crag.ingest --reset
python -m eval.run_eval --questions eval/questions_new_v2.json --configs dense_rerank,hybrid,adaptive_litm --limit 12
python -m eval.analyze --questions eval/questions_new_v2.json
```
Pipeline version `v3-claim-style-paperqueries`. Per-answer results are in `eval/results/checkpoint.jsonl`.
