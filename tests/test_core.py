"""Unit tests. No API calls, no model downloads, no index required."""
import numpy as np
import pandas as pd
import pytest

from crag import config, llm
from crag.ingest import HEADING_RE, chunk_section
from crag.pipeline import CRAGPipeline, State, format_context, litm_order, verdict_from
from crag.retrieval import Doc, HybridRetriever, norm, tokenize
from eval.analyze import paired_ci


def D(i, grade="", score=0.0, paper="P", text=None):
    return Doc(f"id{i}", paper, "S", i, text or f"text {i}", score=score, grade=grade)


# ---------------------------------------------------------------- ordering ---
def test_litm_puts_best_at_both_ends():
    docs = [D(i) for i in range(1, 7)]            # best-first: 1 is strongest
    assert [d.page for d in litm_order(docs)] == [1, 3, 5, 6, 4, 2]


def test_litm_keeps_all_docs_and_handles_small_inputs():
    for n in (0, 1, 2, 3, 8):
        docs = [D(i) for i in range(n)]
        assert sorted(d.id for d in litm_order(docs)) == sorted(d.id for d in docs)


# ----------------------------------------------------------------- verdict ---
@pytest.mark.parametrize("grades, expected", [
    (["relevant", "relevant", "irrelevant"], "CORRECT"),
    (["relevant", "irrelevant", "irrelevant"], "AMBIGUOUS"),
    (["partial", "partial", "irrelevant"], "AMBIGUOUS"),
    (["partial", "irrelevant", "irrelevant"], "INCORRECT"),
    (["irrelevant"] * 4, "INCORRECT"),
    ([], "INCORRECT"),
])
def test_verdict_thresholds(grades, expected):
    assert verdict_from([D(i, g) for i, g in enumerate(grades)]) == expected


def test_format_context_numbers_sources_and_prefers_evidence():
    d1 = D(1, text="full text")
    d2 = D(2, text="full text 2"); d2.evidence = "just the evidence"
    out = format_context([d1, d2])
    assert out.startswith("[1] (P, p.1)\nfull text") and "[2] (P, p.2)\njust the evidence" in out


# ------------------------------------------------------------ text handling ---
def test_ligatures_are_folded_so_bm25_can_match():
    assert norm("ﬁne-tuning") == "fine-tuning"
    assert "fine-tuning" in tokenize("We ﬁne-tuning the model")


def test_chunking_respects_size_and_overlaps():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = list(chunk_section(text, 300, 80))
    assert len(chunks) > 3
    assert all(len(c) <= 300 + 40 for c in chunks)          # one trailing sentence may overshoot
    assert any(chunks[i].split(". ")[-1][:15] in chunks[i + 1] for i in range(len(chunks) - 1))  # overlap


def test_heading_regex():
    assert HEADING_RE.match("3.2 Training Procedure")
    assert HEADING_RE.match("Introduction")
    assert not HEADING_RE.match("this is an ordinary lowercase line of body text")
    assert not HEADING_RE.match("We find that the model works well. It does.")


# ------------------------------------------------------ hybrid fusion (RRF) ---
class FusionOnly(HybridRetriever):
    """HybridRetriever with canned dense/sparse rankings, bypassing Chroma and BM25."""
    def __init__(self, dense_ids, sparse_ids):
        self._d, self._s = dense_ids, sparse_ids
        self.rows = {c: {"paper": "P", "section": "S", "page": 1, "text": c} for c in set(dense_ids) | set(sparse_ids)}

    def dense(self, query, k, paper=None):
        return self._d[:k]

    def sparse(self, query, k, paper=None):
        return self._s[:k]


def test_rrf_rewards_agreement_between_retrievers():
    r = FusionOnly(["a", "b", "c"], ["c", "d", "a"])
    ranked = [d.id for d in r.hybrid("q", 4)]
    assert ranked[:2] == ["a", "c"]                        # in both lists -> top
    expected_a = 1 / (config.RRF_K + 1) + 1 / (config.RRF_K + 3)
    assert r.hybrid("q", 4)[0].score == pytest.approx(expected_a)


def test_rrf_includes_items_found_by_only_one_retriever():
    r = FusionOnly(["a"], ["z"])
    assert {d.id for d in r.hybrid("q", 5)} == {"a", "z"}


# ----------------------------------------------- pipeline with fake retriever ---
class FakeRetriever:
    papers = ["Alpha", "Beta"]
    titles = {"Alpha": "Alpha paper", "Beta": ""}
    ids = ["x"]

    def __init__(self, dense=("d1", "d2", "d3"), sparse=("d1", "s2", "s3")):
        self._d, self._s, self.hybrid_calls = list(dense), list(sparse), []

    def _docs(self, ids, paper):
        return [Doc(i, paper or "Alpha", "S", n + 1, f"text {i}", score=1 / (n + 1)) for n, i in enumerate(ids)]

    def hybrid(self, q, k=8, paper=None):
        self.hybrid_calls.append((paper, q))
        return self._docs(([f"{paper or 'g'}-{i}" for i in range(k)]), paper)

    def dense(self, q, k, paper=None):
        return self._d[:k]

    def sparse(self, q, k, paper=None):
        return self._s[:k]

    dense_only = hybrid

    def rerank(self, q, docs, k=6):
        return docs[:k]


@pytest.fixture
def pipe():
    p = object.__new__(CRAGPipeline)
    p.retriever = FakeRetriever()
    p.graph = p._build()
    return p


def run(pipe, q, mode):
    state = {}
    for _n, _u, state in pipe.prepare(q, mode=mode, litm=True):
        pass
    return state


def stub_llm(monkeypatch, router=None, grade="relevant"):
    def fake_json(prompt, **kw):
        if prompt.startswith("You route"):
            return router or {"type": "factual", "papers": [], "sub_queries": []}
        if prompt.startswith("You are a strict"):
            return [{"i": i, "grade": grade, "evidence": f"ev{i}"} for i in range(1, 40)]
        return {"claims": []}
    monkeypatch.setattr(llm, "complete_json", fake_json)
    monkeypatch.setattr(llm, "complete", lambda p, **kw: "rewritten query")


def test_baseline_modes_make_no_llm_calls(pipe, monkeypatch):
    monkeypatch.setattr(llm, "complete_json", lambda *a, **k: pytest.fail("LLM called"))
    monkeypatch.setattr(llm, "complete", lambda *a, **k: pytest.fail("LLM called"))
    for mode in ("dense", "dense_rerank", "hybrid"):
        st = run(pipe, "what is x?", mode)
        assert len(st["context"]) == config.FINAL_K and not st.get("verdict")


def test_agreement_gate_skips_evaluator_when_retrievers_agree(pipe, monkeypatch):
    stub_llm(monkeypatch)                                     # d1 is in both top-3 lists
    st = run(pipe, "what is x?", "adaptive")
    assert st.get("gated") is True and "verdict" not in st
    assert any("skipped evaluator" in t for t in st["trace"])


def test_no_agreement_runs_evaluator(pipe, monkeypatch):
    stub_llm(monkeypatch)
    pipe.retriever = FakeRetriever(dense=("a", "b", "c"), sparse=("x", "y", "z"))
    st = run(pipe, "what is x?", "adaptive")
    assert st["verdict"] == "CORRECT" and not st.get("gated")


def test_corrective_loop_rewrites_twice_then_abstains(pipe, monkeypatch):
    stub_llm(monkeypatch, grade="irrelevant")
    monkeypatch.setattr("crag.pipeline.web_search", lambda q: [])
    st = run(pipe, "obscure?", "hybrid_crag")
    assert st["loops"] == config.MAX_CORRECTION_LOOPS and st["abstain"] is True and st["context"] == []
    assert sum("rewrote query" in t for t in st["trace"]) == config.MAX_CORRECTION_LOOPS


def test_out_of_scope_goes_straight_to_fallback(pipe, monkeypatch):
    stub_llm(monkeypatch, router={"type": "out_of_scope", "papers": [], "sub_queries": []})
    monkeypatch.setattr("crag.pipeline.web_search", lambda q: [])
    st = run(pipe, "capital of France?", "adaptive")
    assert st["abstain"] is True and not pipe.retriever.hybrid_calls     # never touched retrieval


def test_comparison_uses_one_focused_query_per_paper(pipe, monkeypatch):
    stub_llm(monkeypatch, router={"type": "comparison", "papers": ["Alpha", "Beta"],
                                  "paper_queries": {"Alpha": "alpha claim", "Beta": "beta claim"}, "sub_queries": []})
    run(pipe, "compare alpha and beta", "adaptive")
    assert set(pipe.retriever.hybrid_calls[:2]) == {("Alpha", "alpha claim"), ("Beta", "beta claim")}


def test_router_ignores_hallucinated_paper_names(pipe, monkeypatch):
    stub_llm(monkeypatch, router={"type": "comparison", "papers": ["Alpha", "Nonexistent"],
                                  "paper_queries": {"Nonexistent": "x"}, "sub_queries": []})
    st = run(pipe, "compare", "adaptive")
    assert st["papers"] == ["Alpha"] and st["paper_queries"] == {}


def test_router_failure_falls_back_to_factual(pipe, monkeypatch):
    def boom(*a, **k):
        raise ValueError("bad json")
    monkeypatch.setattr(llm, "complete_json", boom)
    st = run(pipe, "q", "adaptive")
    assert st["qtype"] == "factual"


def test_litm_flag_changes_context_order(pipe, monkeypatch):
    plain = [d.id for d in (lambda s: s["context"])((lambda: ([*pipe.prepare("q", "hybrid", False)][-1][2]))())]
    ordered = [d.id for d in run(pipe, "q", "hybrid")["context"]]
    assert sorted(plain) == sorted(ordered) and plain != ordered


# ------------------------------------------------------------- statistics ---
def _df(a, b):
    qs = [f"q{i}" for i in range(len(a))]
    return pd.DataFrame([{"config": "A", "q": q, "correctness": x} for q, x in zip(qs, a)] +
                        [{"config": "B", "q": q, "correctness": x} for q, x in zip(qs, b)])


def test_paired_ci_detects_consistent_gain():
    rng = np.random.default_rng(1)
    base = rng.uniform(0.2, 0.6, 15)
    r = paired_ci(_df(base + 0.3, base), "A", "B")
    assert r["significant"] and r["diff"] == pytest.approx(0.3) and r["n"] == 15


def test_paired_ci_does_not_flag_noise():
    rng = np.random.default_rng(2)
    base = rng.uniform(0.3, 0.7, 20)
    r = paired_ci(_df(base + rng.normal(0, 0.1, 20), base), "A", "B")
    assert not r["significant"]


def test_paired_ci_needs_enough_questions():
    assert paired_ci(_df([0.9, 0.8], [0.1, 0.2]), "A", "B") is None
