"""Ablation benchmark with cost guards.

SAFE BY DEFAULT: runs only 5 questions on 2 configs unless you pass --full.
Every answer is checkpointed to eval/results/checkpoint.jsonl, so an interrupted run resumes
without repeating (or re-paying for) finished work.

Examples
  python -m eval.run_eval --dry-run                       # show plan + estimated API calls, call nothing
  python -m eval.run_eval                                 # 5 questions x (hybrid, adaptive)
  python -m eval.run_eval --questions eval/questions_new.json --types comparison --limit 4
  python -m eval.run_eval --full --repeats 3              # everything (expensive!)
"""
import argparse
import json
from eval.analyze import load_questions
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HERE = Path(__file__).parent
RESULTS = HERE / "results"
CHECKPOINT = RESULTS / "checkpoint.jsonl"

CONFIGS = {
    "dense": ("dense", False),
    "dense_rerank": ("dense_rerank", False),
    "hybrid": ("hybrid", False),
    "hybrid_litm": ("hybrid", True),
    "hybrid_crag": ("hybrid_crag", False),
    "adaptive": ("adaptive", False),
    "adaptive_litm": ("adaptive", True),
}
# rough LLM calls per answered question, incl. 1 judge call (used only for the cost estimate)
EST_CALLS = {"dense": 2, "dense_rerank": 2, "hybrid": 2, "hybrid_litm": 2,
             "hybrid_crag": 5, "adaptive": 5, "adaptive_litm": 5}

JUDGE = """You are grading a RAG answer.

Question: {q}
Reference answer: {ref}

Retrieved context:
{ctx}

System answer:
{ans}

Score from 0.0 to 1.0:
- "faithfulness": fraction of the answer's claims supported by the retrieved context (1.0 if the answer abstains)
- "correctness": agreement with the reference answer in substance. If the reference is "ABSTAIN", score 1.0 only if the system declines/says it cannot find the answer, else 0.0. If the reference is "WEB_ANSWER", the question is outside the paper corpus and the system is meant to answer it from web search: score 1.0 if it gives a correct, substantive answer that cites web sources, 0.0 if it refuses or answers from nothing.
Return ONLY JSON: {{"faithfulness": x, "correctness": y}}"""


def load_done():
    if not CHECKPOINT.exists():
        return {}
    from crag.config import PIPELINE_VERSION
    rows = [json.loads(l) for l in CHECKPOINT.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {(r["config"], r["repeat"], r["q"]): r for r in rows if r.get("version") == PIPELINE_VERSION}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(HERE / "questions.json"))
    ap.add_argument("--configs", default="hybrid,adaptive")
    ap.add_argument("--types")
    ap.add_argument("--limit", type=int, default=5, help="questions per config (default 5)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--full", action="store_true", help="no question limit and all configs")
    ap.add_argument("--dry-run", action="store_true", help="print plan and cost estimate, call nothing")
    ap.add_argument("--fresh", action="store_true", help="ignore/delete the checkpoint")
    args = ap.parse_args()

    qs = load_questions(args.questions)
    n_all = len(qs)
    qs = [q for q in qs if q.get("ref") and q["ref"] != "TODO" and q.get("status", "reviewed") == "reviewed"]
    if len(qs) < n_all:
        print(f"Skipping {n_all - len(qs)} question(s) not marked status=reviewed (review them first).")
    if args.types:
        qs = [q for q in qs if q["type"] in args.types.split(",")]
    configs = list(CONFIGS) if args.full and args.configs == "hybrid,adaptive" else args.configs.split(",")
    if not args.full:
        qs = qs[:args.limit]
    if args.fresh and CHECKPOINT.exists():
        CHECKPOINT.unlink()
    done = load_done()

    todo = [(c, r, q) for c in configs for r in range(args.repeats) for q in qs
            if (c, r, q["q"]) not in done]
    est = sum(EST_CALLS[c] for c, _, _ in todo)
    print(f"Plan: {len(qs)} questions x {len(configs)} configs {configs} x {args.repeats} repeat(s)")
    print(f"  already checkpointed: {len(done)} | to run now: {len(todo)} answers | ~{est} API calls (mostly Haiku)")
    if args.dry_run or not todo:
        return
    if est > 400 and not args.full:
        sys.exit("Refusing: estimate > 400 calls without --full. Reduce --limit/--configs/--repeats.")

    from crag import llm
    from crag.config import PIPELINE_VERSION
    from crag.pipeline import CRAGPipeline, format_context
    pipe = CRAGPipeline()
    RESULTS.mkdir(exist_ok=True)
    for n, (name, rep, item) in enumerate(todo, 1):
        mode, litm = CONFIGS[name]
        llm.CALLS["n"] = 0
        t0 = time.time()
        out = pipe.answer(item["q"], mode=mode, litm=litm, verify=False)
        latency, calls = time.time() - t0, llm.CALLS["n"]
        ctx = out["state"].get("context", [])
        gold = set(item["papers"])
        hit = recall = precision = None
        if gold:
            got = {d.paper for d in ctx}
            hit = float(bool(gold & got))
            recall = len(gold & got) / len(gold)          # NEW: share of ALL gold papers retrieved
            precision = sum(d.paper in gold for d in ctx) / len(ctx) if ctx else 0.0
        try:
            j = llm.complete_json(JUDGE.format(q=item["q"], ref=item["ref"], ctx=format_context(ctx), ans=out["answer"]))
        except Exception:
            j = {}
        row = {"version": PIPELINE_VERSION, "config": name, "repeat": rep, "type": item["type"], "q": item["q"], "hit": hit,
               "gold_recall": recall, "ctx_precision": precision, "faithfulness": j.get("faithfulness"),
               "correctness": j.get("correctness"), "llm_calls": calls, "latency_s": round(latency, 1),
               "answer": out["answer"]}
        with CHECKPOINT.open("a", encoding="utf-8") as f:   # checkpoint after EVERY answer
            f.write(json.dumps(row) + "\n")
        print(f"[{n}/{len(todo)}] {name} r{rep} recall={recall} corr={j.get('correctness')} calls={calls}", flush=True)

    from eval.analyze import report
    report(questions_file=args.questions)


if __name__ == "__main__":
    main()
