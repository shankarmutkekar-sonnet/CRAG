# Report skeleton: Corrective, Adaptive RAG over 20 Research Papers

Legend: **[COPY]** paste from the named file. **[YOU]** write it yourself. **[LOOK UP]** verify the citation yourself; none are checked here.

---

## Abstract [YOU, about 150 words, write last]
- Problem: plain RAG plus a reranker retrieves poorly when a question spans several papers.
- Method: a router, per-paper hybrid retrieval, a retrieval evaluator with a correction loop, Tavily web-search fallback for questions the corpus cannot answer, and Lost-in-the-Middle ordering.
- Result: on 12 held-out multi-paper questions, correctness is 0.83 against 0.48 for dense+reranker. The paired-bootstrap CI excludes 0 (numbers in `docs/results.md`).
- Honest caveat: no gain on single-paper factual questions.

## 1. Introduction [YOU]
- Why question answering over research papers is hard. Multi-paper questions need evidence from more than one document.
- Limits of the earlier project (dense retrieval plus reranker): it retrieves one pool of chunks for the whole question, so one paper can crowd out another.
- Contributions, as 3 bullets:
  1. Adaptive router and per-paper claim-style queries.
  2. Corrective loop (evaluator, rewrite, fallback) with an agreement gate that skips the evaluator.
  3. Web-search fallback: questions the corpus cannot answer (out of scope, or retrieval still bad after rewrites) are answered from the live web with cited sources instead of being refused. The earlier project had no such path.
  4. Ablation benchmark with paired confidence intervals, plus Lost-in-the-Middle ordering.

## 2. Related Work [YOU + LOOK UP]
One paragraph each. Not in your corpus, so cite from the original sources:
- Corrective RAG (Yan et al., 2024) [LOOK UP]
- Adaptive-RAG [LOOK UP]
- Self-RAG [LOOK UP]
- HyDE, the idea behind the claim-style queries [LOOK UP]
- In your corpus, cite directly: RAG (Lewis et al.), Lost in the Middle, GraphRAG, MemGPT, RAGAS.

## 3. System Design [COPY `docs/architecture.md`]
- Include the Mermaid diagram as a figure, exported as an image.
- 3.1 Ingestion: PyMuPDF, sentence chunking (1100 chars, 180 overlap), 1,232 chunks, BGE-base embeddings in ChromaDB, BM25 index.
- 3.2 Hybrid retrieval: dense plus BM25 fused with RRF (k=60), optional reranker.
- 3.3 Router: factual, comparison, multihop or out_of_scope; paper names; per-paper queries.
- 3.4 Agreement gate and evaluator: verdicts CORRECT, AMBIGUOUS and INCORRECT, and the thresholds.
- 3.5 Correction loop: query rewrite (max 2), then web fallback or abstain.
- 3.6 Lost-in-the-Middle ordering: [1..6] becomes [1,3,5,6,4,2].
- 3.7 Generation (Sonnet) and the grounding check (Haiku).
- 3.8 UI: Streamlit chat page with a trace panel, plus a Benchmark page.

## 4. Experimental Setup [COPY the setup part of `docs/results.md`]
- Question sets: 29 dev questions (used while building) and 12 held-out multi-paper questions (frozen before the run, reference answers reviewed by you).
- Configurations: dense, dense_rerank, hybrid, hybrid_litm, hybrid_crag, adaptive, adaptive_litm.
- Metrics: correctness and faithfulness (Claude-Haiku judge), gold-paper recall, context precision, LLM calls, latency.
- Statistics: paired bootstrap, 5,000 resamples, 95% CI.
- Note that `dense_rerank` is a **re-implementation** of your earlier architecture, because the original data no longer exists.

## 5. Results [COPY `docs/results.md`]
- Main table (held-out), with CIs.
- Dev-set table.
- Gate result: the evaluator was skipped on 7 of 12 factual questions (58%).
- Per-type breakdown, plus the 2–3 weakest answers (GPT-3 undertraining, LoRA vs QLoRA).
- Run `python docs/check_numbers.py` once more before submitting.

## 6. Qualitative Examples [COPY `docs/example_traces.md`]
- BERT (factual): the gate skipped the evaluator, so 1 LLM call was saved.
- ReAct vs Toolformer (comparison): the evaluator said AMBIGUOUS, one rewrite fired, and the verdict became CORRECT. **This is the correction-loop example.**
- France (out of scope): the router sent it straight to web search and the answer cites 4 web sources. Present it as the intended design: the system answers out-of-scope questions from the web, so it is a general assistant for NLP papers and beyond. Note that source quality varies (the three sources disagreed on the date Paris became the capital, and the answer said so rather than guessing).

## 7. Discussion [YOU]
- What helped: multi-paper recall rose from about 0.74–0.75 to 0.97. The cause is per-paper retrieval, not the evaluator.
- What did not: factual questions show no gain over the baselines, and the evaluator, routing and ordering are not individually proven.
- Cost: 3 LLM calls against 1, and about 13.6s against 6–13s per question.

## 8. Limitations [COPY the caveats in `docs/results.md`, then add yours]
- The baseline is re-implemented, not the original system.
- n=12 held-out questions, single run, no repeats.
- The judge is from the same model family as the generator, and it was not validated against human scores.
- The questions were chosen as hard ones.
- The grounding check was not evaluated.
- Web fallback: shown on one example trace and not benchmarked. Web sources are lower quality than the papers, and the faithfulness judge scores only against the retrieved context. Out-of-scope answers are not covered by the corpus-grounded claims.
- Section labels in the PDFs are unreliable, so citations show paper and page only.

## 9. Conclusion and Future Work [YOU, about 5 sentences]
- Possible future work: component ablation with repeats, a larger question set, human-validated judging, a cheaper router (a small local model).

## References [LOOK UP]
The 20 corpus papers, plus the related-work papers above.

## Appendix
- A. Prompts: `crag/prompts.py`.
- B. Full question lists: `eval/questions.json`, `eval/questions_new_v2.json`, `eval/questions_extra.jsonl`.
- C. How to reproduce: the README commands.
