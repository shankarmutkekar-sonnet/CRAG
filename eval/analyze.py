"""Free (no API) analysis: summary tables + paired bootstrap CIs. Run: python -m eval.analyze"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
RESULTS = Path(__file__).parent / "results"
CHECKPOINT = RESULTS / "checkpoint.jsonl"
METRICS = ["gold_recall", "ctx_precision", "faithfulness", "correctness", "llm_calls", "latency_s"]


def load(path=CHECKPOINT) -> pd.DataFrame:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    from crag.config import PIPELINE_VERSION
    if "version" in df:
        df = df[df["version"] == PIPELINE_VERSION]   # ignore rows from older pipeline versions
    return df


def paired_ci(df: pd.DataFrame, a: str, b: str, metric="correctness", n_boot=5000, seed=0):
    """Paired bootstrap of mean(a-b) over questions (repeats averaged first)."""
    piv = df.pivot_table(index="q", columns="config", values=metric, aggfunc="mean")
    if a not in piv or b not in piv:
        return None
    d = (piv[a] - piv[b]).dropna().values
    if len(d) < 3:
        return None
    rng = np.random.default_rng(seed)
    bs = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"diff": d.mean(), "lo": lo, "hi": hi, "n": len(d), "significant": bool(lo > 0 or hi < 0)}


def summary(df):
    return df.groupby("config", sort=False)[[m for m in METRICS if m in df]].mean().round(3)


def comparisons(df, baseline="dense_rerank"):
    out = []
    for c in df.config.unique():
        if c == baseline:
            continue
        r = paired_ci(df, c, baseline)
        if r:
            out.append({"config": c, "vs": baseline, **{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}})
    return pd.DataFrame(out)


def load_questions(path):
    """Read a question set from .json (list) or .jsonl (one object per line)."""
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".jsonl"):
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    return json.loads(text)


def report(path=CHECKPOINT, questions_file=None):
    df = load(path)
    if questions_file:  # restrict to one question set so dev rows never leak into a held-out summary
        keep = {q["q"] for q in load_questions(questions_file)}
        df = df[df["q"].isin(keep)]
    (RESULTS / "latest_meta.json").write_text(json.dumps(
        {"questions_file": str(questions_file or "all rows"), "n_questions": int(df.q.nunique())}), encoding="utf-8")
    s = summary(df)
    s.to_csv(RESULTS / "latest_summary.csv")
    df.groupby(["config", "type"], sort=False)["correctness"].mean().unstack().round(3).to_csv(RESULTS / "latest_by_type.csv")
    cmp_ = comparisons(df)
    if len(cmp_):
        cmp_.to_csv(RESULTS / "latest_comparisons.csv", index=False)
    print("\n=== Summary ===\n", s)
    if len(cmp_):
        print("\n=== Paired difference in correctness vs dense_rerank (95% bootstrap CI) ===\n", cmp_.to_string(index=False))
    print(f"\n(n questions = {df.q.nunique()}, answers = {len(df)}; CIs are only meaningful with n >= ~25)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", help="restrict analysis to the questions in this file")
    report(questions_file=ap.parse_args().questions)
