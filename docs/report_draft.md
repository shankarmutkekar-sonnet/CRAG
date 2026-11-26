# Report draft: sections that do not need your judgment

These are written from `docs/architecture.md`, `docs/results.md` and `docs/example_traces.md`. Every number is from your runs; run `python docs/check_numbers.py` after any edit. Sections 1, 2, 7 and 9 of the skeleton (introduction, related work, discussion, conclusion) are yours. Bracketed items are for you.

---

## 3. System Design

The system answers questions about a fixed corpus of 20 NLP and LLM research papers. It extends the architecture of a previous course project (dense retrieval followed by a cross-encoder reranker and an LLM) with four mechanisms: an adaptive router, a corrective retrieval loop, a web-search fallback and Lost-in-the-Middle context ordering. Figure 1 shows the query-time pipeline. [FIGURE 1: export the Mermaid diagram from `docs/architecture.md`, section 2.]

### 3.1 Ingestion

Each PDF is parsed with PyMuPDF, and parsing stops at the reference list. Text is split into heading-aware blocks and then into sentence-based chunks of about 1,100 characters with 180 characters of overlap, giving 1,232 chunks across the 20 papers. Unicode NFKC normalisation folds PDF ligatures (for example "ﬁ" to "fi"), so keyword search matches terms such as "fine-tuning". Chunks are embedded locally with `BAAI/bge-base-en-v1.5` and stored in ChromaDB, and a tokenised copy is kept for BM25. Ingestion makes no API calls. Citations show the paper and page only, because section labels extracted from the PDFs proved unreliable.

### 3.2 Hybrid retrieval

For every retrieval, the system takes the top 12 chunks from dense search and the top 12 from BM25 and fuses the two rankings with Reciprocal Rank Fusion (k = 60). The top 8 fused chunks go forward to evaluation, and at most 6 reach the generator. Dense search finds paraphrases and BM25 finds exact terms such as model names and acronyms, which dense embeddings often miss.

### 3.3 Adaptive router

A single call to Claude Haiku classifies the question as factual, comparison, multi-hop or out of scope. The router is shown the real title of each paper in the corpus, so it can name papers a question implies without mentioning them (for example, "RLHF with PPO" implies the InstructGPT paper). For comparison and multi-hop questions it writes one focused query per needed paper. These queries are phrased as the claim a paper would make, in the style of a hypothetical answer, because a query phrased as the claim retrieved the central passage at rank 1 to 4 where a topic-style query missed it. Retrieval then runs separately for each named paper, so every side of a comparison is represented in the context. Multi-hop questions additionally use sub-queries and a coverage step for the named papers.

### 3.4 Agreement gate and retrieval evaluator

For factual questions, the system checks whether the dense and BM25 top-3 results share a chunk. If they do, retrieval is treated as confident and the evaluator is skipped, which saves one LLM call. Otherwise, a Claude Haiku evaluator grades each retrieved chunk as relevant, partial or irrelevant and extracts verbatim evidence. The grades give a verdict:

| Verdict | Rule |
|---|---|
| CORRECT | at least 2 relevant chunks |
| AMBIGUOUS | at least 1 relevant chunk, or at least 2 partial chunks |
| INCORRECT | otherwise |

### 3.5 Correction loop and web fallback

When the verdict is AMBIGUOUS or INCORRECT, a Haiku call rewrites the query and retrieval runs again, up to two times. If the verdict is still INCORRECT after the loops are exhausted, or the router marked the question out of scope, the system falls back to Tavily web search and treats the returned pages as sources, which the answer cites. If no Tavily key is configured, the system abstains instead.

### 3.6 Lost-in-the-Middle ordering

Liu et al. found that language models use information at the start and end of a long context better than information in the middle. After irrelevant chunks are dropped, the remaining chunks are ordered best-first and then placed alternately at the two ends, so the strongest passages sit first and last: [1, 2, 3, 4, 5, 6] becomes [1, 3, 5, 6, 4, 2].

### 3.7 Generation and grounding check

Claude Sonnet writes the answer from the numbered context and cites chunks as [n]. A Haiku grounding check then splits the answer into claims and marks each as supported or unsupported by the context; unsupported claims trigger at most one regeneration. The check gives a grounding score shown beside the answer.

### 3.8 User interface

A Streamlit application has two pages. The chat page streams the answer and shows a live pipeline trace, the retrieved sources with their relevance grades and the grounding score, and a sidebar selects the pipeline mode and the ordering option. The benchmark page shows the evaluation results from `eval/results/`.

### 3.9 Models and cost

Claude Haiku handles the frequent, cheap steps (routing, evaluation, rewriting, grounding and judging), and Claude Sonnet writes the final answer. Embedding and reranking run locally and cost nothing. A typical adaptive query makes about three LLM calls, against one for the baselines.

---

## 4. Experimental Setup

### 4.1 Systems compared

| System | What it adds |
|---|---|
| Dense | Dense retrieval only |
| Dense + reranker | Cross-encoder reranker (`bge-reranker-base`), the architecture of the earlier project |
| Hybrid | BM25 and dense retrieval fused by Reciprocal Rank Fusion |
| Hybrid + CRAG | An LLM evaluator and query-rewrite loop, up to two rounds |
| Adaptive CRAG | The router, per-paper retrieval and the agreement gate |
| Adaptive CRAG + LitM | The above with Lost-in-the-Middle ordering |

The earlier project's data no longer exist, so its dense and reranker architecture was rebuilt on this corpus with the same models and measured in the same runs as every other system. The baseline numbers in this report are therefore new measurements of that architecture, not figures carried over from the earlier project.

### 4.2 Question sets

Two question sets are used differently.

| Set | Questions | Role |
|---|---|---|
| Development | 29 (12 factual, 7 comparison, 6 multi-hop, 4 out-of-scope) | Used while building the system. The router was tuned on four of its hard questions. |
| Held-out | 12 (7 comparison, 5 multi-hop) | Run once after the pipeline was frozen at version `v3-claim-style-paperqueries`. Not used for tuning. |

Each question has a reference answer and the list of gold papers needed to answer it. Reference answers were drafted with LLM assistance and then checked claim by claim against the paper texts by the project author, and six of the twelve held-out questions needed corrections during that review.

### 4.3 Metrics

- **Gold-paper recall:** the share of the papers needed to answer that appear in the context given to the generator.
- **Context precision:** the share of context chunks that come from gold papers.
- **Correctness:** a score from 0 to 1 given by an LLM judge (Claude Haiku) comparing the answer with the reference answer.
- **Faithfulness:** a score from 0 to 1 given by the same judge, for the share of the answer's claims supported by the retrieved context.
- **LLM calls and latency:** the number of LLM calls per query, excluding the judge, and wall-clock time.

### 4.4 Statistics

Differences between systems are the mean of per-question paired differences, with a 95% percentile bootstrap interval from 5,000 resamples over questions. An interval that excludes 0 is taken as evidence of a real difference. Each configuration was run once.

---

## 5. Results

### 5.1 Held-out set (primary evidence)

Twelve multi-paper questions, one run per system.

| System | Correctness | Gold-paper recall | Context precision | Faithfulness | LLM calls | Latency (s) |
|---|---|---|---|---|---|---|
| Dense + reranker | 0.475 | 0.750 | 1.000 | 0.953 | 1.0 | 13.3 |
| Hybrid | 0.548 | 0.736 | 0.931 | 0.944 | 1.0 | 6.1 |
| **Adaptive CRAG + LitM** | **0.834** | **0.972** | 1.000 | 0.960 | 3.0 | 13.6 |

Paired differences with 95% bootstrap intervals:

| Comparison | Metric | Difference | Interval | Excludes 0 |
|---|---|---|---|---|
| Adaptive + LitM vs Dense + reranker | Correctness | +0.359 | [+0.217, +0.504] | yes |
| Adaptive + LitM vs Hybrid | Correctness | +0.286 | [+0.131, +0.454] | yes |
| Hybrid vs Dense + reranker | Correctness | +0.073 | [-0.062, +0.212] | no |
| Adaptive + LitM vs Dense + reranker | Gold-paper recall | +0.222 | [+0.097, +0.347] | yes |
| Adaptive + LitM vs Dense + reranker | Faithfulness | +0.007 | [-0.006, +0.021] | no |

The full system improved correctness by about 0.36 over the dense and reranker baseline, and the interval excludes zero. By question type, comparison questions (n = 7) scored 0.859 for the adaptive system against 0.450 for the reranker baseline, and multi-hop questions (n = 5) scored 0.800 against 0.510. The adaptive system scored higher than the baseline on 10 of 12 questions, tied on one (PagedAttention and MemGPT, 0.95 each) and scored lower on one (RAGAS and GraphRAG, 0.90 against 0.95). The largest gains were on FlashAttention against PagedAttention (+0.75), LLaMA against Chinchilla (+0.66), Chain-of-Thought against Toolformer (+0.60) and FlashAttention against Lost in the Middle (+0.60). The weakest adaptive answer was the GPT-3 undertraining question (0.50).

Gold-paper recall explains much of the gain: the baselines retrieved on average about three quarters of the papers an answer needs, and the adaptive system retrieved nearly all of them. Faithfulness is essentially the same for every system (about 0.95), so the gain lies in completeness and correctness, not in fewer unsupported claims. Adaptive answers were shorter (237 words) than the baselines' (290 and 292), so answer length does not explain the gain.

Hybrid retrieval alone did not improve on the reranker baseline in a statistically supported way, but it ran in about half the time (6.1 s against 13.3 s).

### 5.2 Cost

The adaptive system makes 3 LLM calls per query against 1 for the baselines. Its latency (13.6 s) matches the reranker baseline's (13.3 s), which runs a cross-encoder on CPU, and is 2.2 times that of hybrid retrieval (6.1 s).

### 5.3 Development set

Twenty-nine questions, run with an early version of the router and reported for context.

| System | Correctness | Context precision | Faithfulness | LLM calls | Latency (s) |
|---|---|---|---|---|---|
| Dense | 0.753 | 0.833 | 0.969 | 1.0 | 5.1 |
| Dense + reranker | 0.791 | 0.847 | 0.957 | 1.0 | 10.5 |
| Hybrid | 0.804 | 0.773 | 0.957 | 1.0 | 4.9 |
| Hybrid + CRAG | 0.802 | 0.903 | 0.950 | 3.2 | 11.4 |
| Adaptive CRAG | 0.815 | 0.883 | 0.956 | 3.0 | 9.8 |
| Adaptive CRAG + LitM | 0.843 | 0.883 | 0.971 | 2.8 | 9.4 |

Factual questions were flat across systems (0.91 to 0.93). Comparison questions rose from 0.517 (dense) to 0.679 (adaptive + LitM), and multi-hop questions from 0.528 to 0.795. On this set, the full system's advantage over the reranker baseline was suggestive but not established (+0.051, interval [-0.008, +0.121]; on the 13 comparison and multi-hop questions, +0.125, interval [-0.001, +0.255]). The held-out set was built to test that pattern.

### 5.4 Agreement gate and evaluator

The gate skipped the evaluator on 7 of 12 factual development questions (58%), and in an offline check the chunk both retrievers agreed on came from the correct paper in all seven. The cost saving was small in practice, because the router adds a call: the adaptive system used 3.0 calls per query against 3.2 for hybrid and CRAG. The evaluator raised context precision (0.773 for hybrid to 0.903 for hybrid and CRAG) without changing correctness (0.804 against 0.802).

### 5.5 What drove the improvement

On the 13 comparison and multi-hop development questions, the top 6 chunks of the baselines contained only 66.7% (dense), 66.7% (reranker) and 70.5% (hybrid) of the papers needed. An earlier metric that asked only whether any gold paper appeared was 1.0 for every system and hid this gap. Three router changes were made after reading failures: showing the router each paper's real title (an implied paper had not been retrieved, recall 0.5), writing one focused query per paper (a whole-question query was dominated by one paper's terms) and phrasing those queries as claims. These changes were designed from the four development questions they fix, so the development improvement is a record of debugging and not evidence; the held-out set is the independent test.

---

## 6. Qualitative Examples

Three real runs of the final system (`docs/example_traces.md`), shown with the pipeline trace the interface displays.

**Factual question: "What are BERT's two pre-training objectives?"** The router classified it as factual. Dense and BM25 agreed on a top chunk, so the gate skipped the evaluator and saved one LLM call. The answer named masked language modelling and next sentence prediction with citations, and its grounding score was 1.0.

**Comparison question: "How do ReAct and Toolformer differ in how they let a language model use tools?"** The router named both papers and wrote a claim-style query for each. The first evaluation returned AMBIGUOUS (1 relevant, 6 partial, 1 irrelevant). The system rewrote the query to name both mechanisms and retrieved again, and the second evaluation returned CORRECT (3 relevant, 7 partial, 1 irrelevant). The answer contrasted Toolformer's self-supervised fine-tuning on useful API calls with ReAct's prompting that interleaves reasoning and actions, and it stated that the context did not compare their performance. Its grounding score was 1.0. This run shows the correction loop recovering from weak first-round evidence.

**Out-of-scope question: "What is the capital of France?"** The router marked the question out of scope and sent it directly to web search, which returned four pages. The answer cited all four and noted that the sources disagreed on when Paris became the capital, instead of choosing one date. This is a single observed example; the web fallback was not benchmarked.

---

## 8. Limitations and Threats to Validity

- **The baseline is a re-implementation.** The earlier project's data no longer exist, so its architecture was rebuilt on this corpus and measured here. The results show how the new system compares with that architecture on these questions, not with the original system's reported numbers.
- **Small samples and a single run.** There are 12 held-out and 29 development questions, and one question moves a per-type mean by 0.1 to 0.2. Run-to-run variation from the LLM calls was not measured; two configurations with the same design differed by 0.2 LLM calls per query on the development set.
- **The judge.** Claude Haiku scores answers generated by Claude Sonnet, so judge and generator are from the same model family, and the judge's scores were not validated against human scores.
- **Question selection.** The held-out questions are multi-paper questions chosen because retrieval is hard there, and several name both papers outright, which makes routing easy. The results do not show an advantage on single-paper factual questions, where all systems scored 0.91 to 0.93 on the development set. Reference answers were drafted with LLM assistance before the author checked them.
- **Tuning.** The router was tuned on four development questions. Those are excluded from the held-out claim, and the pipeline was not changed after the held-out results were seen.
- **Components are not separated.** The adaptive configuration bundles routing, per-paper retrieval, the evaluator and ordering. On the development set the differences between adjacent configurations all had intervals that include 0, and the effect of Lost-in-the-Middle ordering in particular (+0.028) is not established.
- **Unmeasured parts.** The grounding check was not evaluated for its ability to catch unsupported claims. The web fallback has been observed on one example only, and answers from web pages are not covered by the corpus-grounded results above.
- **Cost and latency.** Hard questions cost about three LLM calls and 13 to 14 seconds.
- **Single corpus.** Twenty papers on one topic; results may not transfer to a larger or more varied corpus.

---

## Appendix A. Reproducing the results

```
pip install -r requirements.txt
python -m crag.ingest --reset
python -m eval.run_eval --questions eval/questions_new_v2.json --configs dense_rerank,hybrid,adaptive_litm --limit 12
python -m eval.analyze --questions eval/questions_new_v2.json
```

Pipeline version `v3-claim-style-paperqueries`. Per-answer results are in `eval/results/checkpoint.jsonl`. `CRAG_Colab.ipynb` runs the inference part on Google Colab.
