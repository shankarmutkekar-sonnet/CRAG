# Example traces (real runs)

Pipeline version `v3-claim-style-paperqueries`, mode `adaptive`, Lost-in-the-Middle on.


---
## What are BERT's two pre-training objectives?

**Trace**

1. Router → **factual** · papers: BERT
1. Hybrid (dense + BM25 + RRF) → 8 chunks
1. Agreement gate: dense & BM25 agree → skipped evaluator (saved 1 LLM call)
1. Assembled 6 chunks · Lost-in-the-Middle ordering applied

**Sources**

- [1] BERT, p.2 (ungraded)
- [2] BERT, p.2 (ungraded)
- [3] BERT, p.2 (ungraded)
- [4] BERT, p.2 (ungraded)
- [5] BERT, p.5 (ungraded)
- [6] BERT, p.2 (ungraded)

**Answer**

BERT's two pre-training objectives are the masked language model (MLM) and next sentence prediction (NSP).

- **Masked LM (MLM):** Table 5 describes the "No NSP" variant as a bidirectional model trained with the "masked LM" (MLM) but without NSP [5]. The "LTR & No NSP" variant instead uses a standard left-to-right LM, rather than an MLM [5]. Figure 1 shows "Mask LM" applied to masked Sentence A and Sentence B during pre-training [3].
- **Next sentence prediction (NSP):** Figure 1 lists NSP alongside Mask LM for the pre-training step, using an unlabeled Sentence A and B pair [3]. The ablation also names it as the "next sentence prediction" task [5].

The context does not explain how masking is done or how NSP examples are built, so I can't describe those details.

**Grounding:** 1.0

---
## How do ReAct and Toolformer differ in how they let a language model use tools?

**Trace**

1. Router → **comparison** · papers: ReAct, Toolformer
1.    search for *ReAct*: “ReAct interleaves reasoning traces and task-specific actions so that the language model alternates between thinking and acting, querying external sources such as Wikipedia through an action space”
1.    search for *Toolformer*: “Toolformer teaches a language model in a self-supervised way to decide which APIs to call, when to call them, and what arguments to pass by inserting API call annotations into training text”
1. Per-paper hybrid retrieval over 2 papers → 8 chunks
1. Evaluator → **AMBIGUOUS** (1 relevant · 6 partial · 1 irrelevant)
1. Correction 1: rewrote query → “ReAct reasoning-acting interleaved thought-action traces vs Toolformer self-supervised API call insertion fine-tuning tool use language models”
1. Per-paper hybrid retrieval over 2 papers → 8 chunks
1. Evaluator → **CORRECT** (3 relevant · 7 partial · 1 irrelevant)
1. Assembled 6 chunks · Lost-in-the-Middle ordering applied

**Sources**

- [1] Toolformer, p.1 (relevant)
- [2] Toolformer, p.1 (relevant)
- [3] ReAct, p.1 (partial)
- [4] ReAct, p.1 (partial)
- [5] ReAct, p.1 (partial)
- [6] Toolformer, p.9 (relevant)

**Answer**

**Toolformer: learned tool use through finetuning**
- Toolformer is trained to decide which APIs to call, when to call them, what arguments to pass, and how to incorporate the results into future token prediction. This is done in a self-supervised way [1].
- A self-supervised loss identifies which API calls actually help the model predict future tokens. The LM is then finetuned on the calls it considers useful [2].
- Because of this, it can learn how and when to use tools without a prompt that shows task-specific examples of tool use [6].

**ReAct: prompting that interleaves reasoning and actions**
- ReAct prompts LLMs to generate verbal reasoning traces and actions for a task in an interleaved manner [3]. The aim is greater synergy between reasoning and acting [5].
- It is described as general and flexible. Its thought-action format works across tasks with different action spaces and reasoning needs, such as QA, fact verification, text games, and web navigation [4].

**Key difference**
- Toolformer builds tool use into the model's weights through self-supervised finetuning on useful API calls [1][2]. ReAct elicits tool use through prompting, with explicit reasoning traces interleaved with actions [3].
- The context does not describe ReAct's prompts in detail, so the contrast between the two on prompt requirements rests on the Toolformer statement that it needs no task-specific example prompt [6]. The context also does not compare their performance.

**Grounding:** 1.0

---
## What is the capital of France?

**Trace**

1. Router → **out_of_scope**
1. Fallback: corpus insufficient → web search (4 results)
1. Assembled 4 chunks · Lost-in-the-Middle ordering applied

**Sources**

- [1] Web: What Is the Capital of France? Paris Facts & Guide (https://www.tuambia.blog/what-is-the-capital-of-france) (relevant)
- [2] Web: What Is the Capital of France? A Simple, Clear Guide (https://magazeenpost.com/what-is-the-capital-of-france) (relevant)
- [3] Web: What Is the Capital of France? Paris, Flag & Facts | Flagdex (https://flagdex.net/capital/france) (relevant)
- [4] Web: What is the capital of France? | AI Roundtable by Opper (https://opper.ai/ai-roundtable/questions/what-is-the-capital-of-france-e390bb2b) (relevant)

**Answer**

**The capital of France is Paris.** [1][2][3][4]

- **Role:** Paris is the seat of the national government and the home of the President. [1] It is also France's largest city. [1][3]
- **Institutions:** It hosts the Élysée Palace, the National Assembly, and the Senate. [4]
- **Location:** It lies on the Seine in the Île-de-France region of northern France. [1][2][3]
- **Population:** The city proper has about 2.1 million residents [1], or 2,047,602 by a 2026 estimate. [3] The metro area is roughly 10-12 million [1] or 13,320,752 (2023, Île-de-France). [3]

**Sources disagree on when Paris became the capital:**
- One says 987 CE, under Hugh Capet, with a brief interruption during World War II. [1]
- Another says the 10th century. [2]
- A third says the 12th century. [3]

The context doesn't resolve this, so I can't say which date is correct.

**Grounding:** 1.0