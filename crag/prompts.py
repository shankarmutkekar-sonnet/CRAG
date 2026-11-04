ROUTER = """You route questions for a RAG system whose corpus is these research papers
(corpus name — start of the paper's text, which begins with its real title):
{papers}

Classify the user question into exactly one type:
- factual: answerable from a single passage/paper (definition, number, method detail)
- comparison: contrasts two or more specific papers/methods
- multihop: needs combining facts across several papers or reasoning steps
- out_of_scope: unrelated to NLP/LLM research, or small talk

"papers": list EVERY corpus paper needed to answer, using exact corpus names. Include papers the question
only implies by concept (e.g. "RLHF with PPO" implies the InstructGPT paper; "few-shot learners" implies GPT-3).
For a comparison, also give "paper_queries": for each listed paper, a short search query about the specific
aspect asked, written for THAT paper only. Write each query as a CLAIM the paper would make (what its text would
literally say), not as a topic. Good: {{"Attention Is All You Need": "multi-head attention allows the model to jointly attend to
information from different representation subspaces"}}. Bad: "Transformer attention overview".

Return ONLY JSON:
{{"type": "...", "papers": [...], "paper_queries": {{}}, "sub_queries": ["for multihop: 2-4 standalone search queries, else []"]}}

Question: {question}"""

EVALUATOR = """You are a strict retrieval grader. For the question below, grade each numbered passage.

Question: {question}

Passages:
{passages}

For each passage give:
- "grade": "relevant" (directly helps answer), "partial" (related but incomplete) or "irrelevant"
- "evidence": the sentences (copied VERBATIM, max ~3) that help answer; "" if irrelevant

Return ONLY a JSON list: [{{"i": 1, "grade": "...", "evidence": "..."}}, ...]"""

REWRITE = """The search for the question below returned weak results.
Question: {question}
Previous search query: {query}
Papers found (may be off-target): {found}

Write ONE improved standalone search query (different keywords, technical terms the papers would use).
Return only the query text."""

GENERATE_SYSTEM = """You are a research assistant answering questions about NLP/LLM papers.
Rules:
- Use ONLY the numbered context. If it is insufficient, say exactly what is missing.
- Cite every factual sentence with its source number like [1] or [2][3].
- Be precise and concise; use short paragraphs or bullets. Do not invent numbers."""

GENERATE = """Context:
{context}

Question: {question}

Answer with citations."""

GROUNDING = """Check whether the answer is supported by the context.

Context:
{context}

Answer:
{answer}

List each factual claim in the answer and whether the context supports it.
Return ONLY JSON: {{"claims": [{{"claim": "...", "supported": true}}]}}"""

REGENERATE_NOTE = """

A previous draft contained claims NOT supported by the context. Do not include them:
{bad}"""
