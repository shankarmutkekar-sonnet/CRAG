"""Build eval/review_sheet.md: each draft question + reference + the best-matching passage per gold paper.
Free (local retrieval only). Run: python -m eval.review"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crag.retrieval import HybridRetriever  # noqa: E402

HERE = Path(__file__).parent
qs = json.loads((HERE / "questions_new.json").read_text(encoding="utf-8"))
r = HybridRetriever()
out = ["# Review sheet for eval/questions_new.json\n",
       "Passages below are *retrieval aids*, not proof. For anything you cannot confirm here, check the PDF in `Papers/`.\n"]
for n, q in enumerate(qs, 1):
    out += [f"\n---\n## {n}. [{q['type']}] {q['q']}", f"**Status:** `{q.get('status', '')}`\n",
            f"**Reference answer:** {q['ref']}\n", "**Gold papers:** " + "; ".join(q["papers"]) + "\n",
            "- [ ] Gold papers: all needed ones listed, none unnecessary",
            "- [ ] Every claim in the reference is supported by the papers (numbers, names, direction of findings)",
            "- [ ] Question is unambiguous and answerable from the corpus alone",
            "- [ ] Reference is short (1-3 sentences) and contains the key facts a grader should look for\n"]
    for p in q["papers"]:
        out.append(f"**Best-matching passages in _{p}_** (for the reference text):")
        for d in r.hybrid(q["ref"], 2, paper=p):
            out.append(f"> p.{d.page}: {d.text[:420].strip()}…\n")
(HERE / "review_sheet.md").write_text("\n".join(out), encoding="utf-8")
print("wrote", HERE / "review_sheet.md", "-", len(qs), "questions")
