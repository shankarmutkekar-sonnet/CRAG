# Presentation outline (about 10 slides, 8–10 min + demo)

Numbers come from `docs/results.md`; run `python docs/check_numbers.py` before presenting.

| # | Slide | Content | Say |
|---|---|---|---|
| 1 | Title | Corrective & Adaptive RAG over 20 NLP papers; name, course | One-line pitch: a RAG that checks its own retrieval and fixes it. |
| 2 | Problem | Plain RAG + reranker (previous project) pulls one pool of chunks, so multi-paper questions miss papers. Example: "Compare Kaplan and Chinchilla". | Baselines retrieved only about 74–75% of the needed papers on hard questions. |
| 3 | Idea | Four additions: adaptive router, corrective loop, web-search fallback, Lost-in-the-Middle ordering | Each fixes one failure of the old system. |
| 4 | Architecture | Diagram from `docs/architecture.md` | Walk it left to right: router, hybrid retrieval, gate, evaluator, rewrite, web, generate, grounding check. |
| 5 | Router and per-paper queries | Router output for the Kaplan/Chinchilla question: papers named, one claim-style query each | This is what lifted gold-paper recall from 0.75 to 0.97. |
| 6 | Corrective loop and gate | ReAct vs Toolformer trace: AMBIGUOUS, rewrite, CORRECT. Gate skipped the evaluator on 58% of factual questions | The loop is shown on a real run. The gate saves cost. |
| 7 | Evaluation setup | 29 dev + 12 held-out questions with reviewed references; Haiku judge; paired bootstrap CIs; 7 configurations | Held-out questions were frozen before the run. |
| 8 | Results | Held-out table: correctness 0.834 vs 0.475 (dense+reranker) vs 0.548 (hybrid); gold recall 0.972 vs 0.750; latency and calls | The CI for the gain over dense+reranker excludes 0. Dev set: 0.843 vs 0.791. |
| 9 | Honest limits | No gain on factual questions; 3 LLM calls vs 1, 13.6s; n=12, single run; re-implemented baseline; same-family judge; web fallback not benchmarked | Say these yourself before you're asked. |
| 10 | Conclusion + demo | Contributions; future work; live demo or Colab | Switch to the app. |

## Live demo (3 questions, 3–4 min)
1. Factual: "What are BERT's two pre-training objectives?" Point at the trace: the gate skipped the evaluator.
2. Comparison: "How do ReAct and Toolformer differ in how they let a language model use tools?" Show the AMBIGUOUS → rewrite → CORRECT steps and the graded sources.
3. Out of scope: "What is the capital of France?" Show the web-search path and cited web sources.

Fallbacks: screenshots of each answer, and the Colab notebook (`CRAG_Colab.ipynb`).

## Likely questions
- *Why is the baseline "yours"?* The original data is gone, so it's re-implemented (dense + bge-reranker), run under the same judge.
- *Judge bias?* Claude-Haiku scores both systems the same way, but it's the same model family as the generator. Not checked against human scores.
- *Does each component help?* Only the combined system's gain is statistically supported. The component split is not measured.
- *Why not abstain on out-of-scope?* Design choice: web search answers with cited sources.
