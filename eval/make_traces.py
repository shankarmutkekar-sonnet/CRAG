"""Write docs/example_traces.md from REAL pipeline runs (costs a few API calls per question).

  python -m eval.make_traces                       # 3 default questions, about 12 calls
  python -m eval.make_traces "your question" ...   # your own questions (e.g. one that triggers a correction loop)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crag.config import PIPELINE_VERSION  # noqa: E402
from crag.pipeline import CRAGPipeline  # noqa: E402

DEFAULTS = [
    "What are BERT's two pre-training objectives?",                                   # factual, gate likely fires
    "How do ReAct and Toolformer differ in how they let a language model use tools?",  # comparison, per-paper queries
    "What is the capital of France?",                                                  # out of scope, abstains
]

pipe = CRAGPipeline()
out = [f"# Example traces (real runs)\n\nPipeline version `{PIPELINE_VERSION}`, mode `adaptive`, Lost-in-the-Middle on.\n"]
for q in (sys.argv[1:] or DEFAULTS):
    state = {}
    for _n, _u, state in pipe.prepare(q, mode="adaptive", litm=True):
        pass
    ans = "".join(pipe.generate_stream(q, state))
    g = pipe.ground(ans, state)
    out += [f"\n---\n## {q}\n", "**Trace**\n"] + [f"1. {t}" for t in state["trace"]]
    out += ["\n**Sources**\n"] + [f"- [{i}] {d.cite()} ({d.grade or 'ungraded'})" for i, d in enumerate(state.get("context", []), 1)]
    out += [f"\n**Answer**\n\n{ans}\n",
            f"**Grounding:** {g['faithfulness'] if g['faithfulness'] is not None else 'n/a'}"
            + (f" — unsupported: {g['unsupported']}" if g["unsupported"] else "")]
    print("done:", q)
Path(__file__).resolve().parent.parent.joinpath("docs", "example_traces.md").write_text("\n".join(out), encoding="utf-8")
print("wrote docs/example_traces.md")
