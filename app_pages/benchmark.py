from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parent.parent / "eval" / "results"
LABELS = {
    "dense": "Dense",
    "dense_rerank": "Dense + reranker (old)",
    "hybrid": "Hybrid",
    "hybrid_crag": "Hybrid + CRAG",
    "hybrid_litm": "Hybrid + LitM",
    "adaptive": "Adaptive CRAG",
    "adaptive_litm": "Adaptive CRAG + LitM",
}

st.title("Benchmark")
import json as _json
_meta = RESULTS / "latest_meta.json"
_n = _json.loads(_meta.read_text(encoding="utf-8"))["n_questions"] if _meta.exists() else "?"
st.caption(f"Ablation over {_n} questions. Judged by Claude against reference answers. Single run; see the paired intervals below before drawing conclusions.")

summary_path = RESULTS / "latest_summary.csv"
if not summary_path.exists():
    st.info("No results yet. Run `python -m eval.run_eval` to generate them.", icon=":material/science:")
    st.stop()

summary = pd.read_csv(summary_path, index_col=0).rename(index=LABELS)

best = summary["correctness"].idxmax()
with st.container(horizontal=True):
    st.metric("Best configuration", best, border=True)
    st.metric("Correctness", f"{summary.loc[best, 'correctness']:.0%}", border=True)
    st.metric("Faithfulness", f"{summary.loc[best, 'faithfulness']:.0%}", border=True)
    st.metric("LLM calls / query", f"{summary.loc[best, 'llm_calls']:.1f}", border=True)

st.subheader("Quality by configuration")
qcols = [c for c in ["gold_recall", "hit", "ctx_precision", "faithfulness", "correctness"] if c in summary and summary[c].notna().any()]
st.bar_chart(summary[qcols], horizontal=False)

st.subheader("Cost and latency")
left, right = st.columns(2)
with left:
    st.caption("LLM calls per query")
    st.bar_chart(summary["llm_calls"])
with right:
    st.caption("Latency (seconds)")
    st.bar_chart(summary["latency_s"])

by_type_path = RESULTS / "latest_by_type.csv"
if by_type_path.exists():
    st.subheader("Correctness by question type")
    st.dataframe(pd.read_csv(by_type_path, index_col=0).rename(index=LABELS), width="stretch")

cmp_path = RESULTS / "latest_comparisons.csv"
if cmp_path.exists():
    st.subheader("Paired difference in correctness vs the old-style baseline")
    st.caption("Mean per-question difference with a 95% bootstrap interval. If the interval includes 0, the difference is not statistically established.")
    cmp_df = pd.read_csv(cmp_path)
    cmp_df["config"] = cmp_df["config"].map(lambda c: LABELS.get(c, c))
    st.dataframe(cmp_df.drop(columns=["vs"]), width="stretch", hide_index=True)

with st.expander("Full summary table"):
    st.dataframe(summary, width="stretch")
