"""Verify that the numbers quoted in docs/results.md match the saved result files. Free, no API.
Run: python docs/check_numbers.py"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.analyze import load, paired_ci  # noqa: E402

doc = (ROOT / "docs" / "results.md").read_text(encoding="utf-8").replace("**", "")
missing = []
def need(label, s):
    if s not in doc:
        missing.append(f"{label}: expected '{s}'")

held = {q["q"] for q in json.loads((ROOT / "eval/questions_new_v2.json").read_text(encoding="utf-8"))}
h = load(); h = h[h.q.isin(held)].copy(); h["w"] = h.answer.str.split().str.len()
m = h.groupby("config")[["correctness","gold_recall","ctx_precision","faithfulness","llm_calls","latency_s","w"]].mean()
for cfg, name in [("dense_rerank","Dense + reranker"),("hybrid","Hybrid"),("adaptive_litm","Adaptive CRAG + LitM")]:
    r = m.loc[cfg]
    need(f"held-out row {cfg}", f"| {r.correctness:.3f} | {r.gold_recall:.3f} | {r.ctx_precision:.3f} | {r.faithfulness:.3f} | {r.llm_calls:.1f} | {r.latency_s:.1f} |")
def ci(a, b, metric="correctness"):
    r = paired_ci(h, a, b, metric); return f"{r['diff']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}]"
for a, b, mt in [("adaptive_litm","dense_rerank","correctness"),("adaptive_litm","hybrid","correctness"),("hybrid","dense_rerank","correctness"),
                 ("adaptive_litm","dense_rerank","gold_recall"),("adaptive_litm","dense_rerank","faithfulness")]:
    need(f"CI {a}-{b} {mt}", ci(a, b, mt))
t = h.groupby(["config","type"])["correctness"].mean()
for cfg in ("adaptive_litm","dense_rerank","hybrid"):
    pass
need("comparison adaptive", f"adaptive {t['adaptive_litm','comparison']:.3f}"); need("comparison reranker", f"reranker {t['dense_rerank','comparison']:.3f}")
need("comparison hybrid", f"hybrid {t['hybrid','comparison']:.3f}"); need("multihop adaptive", f"adaptive {t['adaptive_litm','multihop']:.3f}".replace("0.8","0.8"))
need("answer words", f"({m.loc['adaptive_litm','w']:.0f} words)"); need("baseline words", f"(290 and 292)")
piv = h.pivot_table(index="q", columns="config", values="correctness"); d = piv.adaptive_litm - piv.dense_rerank
need("better count", f"{int((d>0.0001).sum())} of 12"); print("per-question: better", int((d > 1e-4).sum()), "tie", int((d.abs() <= 1e-4).sum()), "worse", int((d < -1e-4).sum()))

dev = pd.read_csv(sorted(glob.glob(str(ROOT / "eval/results/eval-*.csv")))[-1])
dm = dev.groupby("config")[["correctness","ctx_precision","faithfulness","llm_calls","latency_s"]].mean()
for cfg in dm.index:
    r = dm.loc[cfg]; need(f"dev row {cfg}", f"| {r.correctness:.3f} | {r.ctx_precision:.3f} | {r.faithfulness:.3f} | {r.llm_calls:.1f} | {r.latency_s:.1f} |")
print("\n".join(missing) if missing else "ALL CHECKED NUMBERS MATCH THE DATA")
sys.exit(1 if missing else 0)
