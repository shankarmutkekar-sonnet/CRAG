"""Adaptive Corrective RAG as a LangGraph state machine.

Modes (for the ablation study):
  dense         dense retrieval only
  dense_rerank  dense + cross-encoder reranker   (the old project)
  hybrid        dense + BM25 + RRF
  hybrid_crag   hybrid + corrective loop (always evaluates)
  adaptive      router + agreement gate + per-type retrieval + corrective loop
"""
import operator
from typing import Annotated, TypedDict

import requests
from langgraph.graph import END, StateGraph

from . import config, llm, prompts
from .retrieval import Doc, HybridRetriever

MODES = ["dense", "dense_rerank", "hybrid", "hybrid_crag", "adaptive"]


class State(TypedDict, total=False):
    question: str
    mode: str
    litm: bool
    qtype: str
    papers: list[str]
    sub_queries: list[str]
    paper_queries: dict[str, str]
    query: str
    docs: list[Doc]
    verdict: str
    loops: int
    gated: bool
    abstain: bool
    context: list[Doc]
    trace: Annotated[list[str], operator.add]


# ---------------------------------------------------------------- helpers ----
def litm_order(docs: list[Doc]) -> list[Doc]:
    """Lost-in-the-Middle: strongest passages at the start AND end, weakest in the middle."""
    front, back = [], []
    for i, d in enumerate(docs):          # docs are best-first
        (front if i % 2 == 0 else back).append(d)
    return front + back[::-1]


def verdict_from(docs: list[Doc]) -> str:
    rel = sum(d.grade == "relevant" for d in docs)
    par = sum(d.grade == "partial" for d in docs)
    if rel >= 2:
        return "CORRECT"
    if rel >= 1 or par >= 2:
        return "AMBIGUOUS"
    return "INCORRECT"


def format_context(docs: list[Doc]) -> str:
    return "\n\n".join(f"[{i}] ({d.cite()})\n{d.evidence or d.text}" for i, d in enumerate(docs, 1))


def web_search(query: str, n: int = 4) -> list[Doc]:
    if not config.TAVILY_API_KEY:
        return []
    try:
        r = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": config.TAVILY_API_KEY, "query": query, "max_results": n},
            timeout=20,
        )
        r.raise_for_status()
        return [
            Doc(f"web::{i}", f"Web: {x['title'][:60]}", x["url"], 0, x["content"], grade="relevant")
            for i, x in enumerate(r.json().get("results", []))
        ]
    except Exception:
        return []


# ------------------------------------------------------------------ graph ----
class CRAGPipeline:
    def __init__(self):
        self.retriever = HybridRetriever()
        self.graph = self._build()

    # ---- nodes
    def route(self, s: State) -> State:
        if s["mode"] != "adaptive":
            return {"qtype": "factual", "papers": [], "sub_queries": [], "query": s["question"], "loops": 0,
                    "trace": []}
        try:
            r = llm.complete_json(prompts.ROUTER.format(
                papers="\n".join(
                    f'- {p}' + (f' — "{self.retriever.titles[p]}"' if self.retriever.titles[p] else "")
                    for p in self.retriever.papers),
                question=s["question"]))
            qtype = r.get("type", "factual")
            if qtype not in ("factual", "comparison", "multihop", "out_of_scope"):
                qtype = "factual"
            papers = [p for p in r.get("papers", []) if p in self.retriever.papers]
            subs = [q for q in r.get("sub_queries", []) if isinstance(q, str)][:4]
            pq = {p: q for p, q in (r.get("paper_queries") or {}).items() if p in papers and isinstance(q, str)}
        except Exception:
            qtype, papers, subs, pq = "factual", [], [], {}
        return {"qtype": qtype, "papers": papers, "sub_queries": subs, "paper_queries": pq,
                "query": s["question"], "loops": 0,
                "trace": [f"Router → **{qtype}**" + (f" · papers: {', '.join(papers)}" if papers else "")]
                + [f"   search for *{p}*: “{q}”" for p, q in pq.items()]}

    def retrieve(self, s: State) -> State:
        r, q, mode = self.retriever, s["query"], s["mode"]
        qtype = s.get("qtype", "factual")
        if mode == "dense":
            docs = r.dense_only(q, config.FINAL_K)
            note = f"Dense retrieval → {len(docs)} chunks"
        elif mode == "dense_rerank":
            docs = r.rerank(q, r.dense_only(q, config.FUSED_K))
            note = f"Dense + cross-encoder rerank → {len(docs)} chunks"
        elif mode in ("hybrid", "hybrid_crag") or qtype == "factual":
            docs = r.hybrid(q, config.FUSED_K)
            note = f"Hybrid (dense + BM25 + RRF) → {len(docs)} chunks"
        elif qtype == "comparison" and s.get("papers"):
            docs, seen = [], set()
            pq = s.get("paper_queries", {}) if s.get("loops", 0) == 0 else {}   # rewritten query replaces them
            for p in s["papers"]:
                for d in r.hybrid(pq.get(p, q), 4, paper=p):
                    if d.id not in seen:
                        seen.add(d.id)
                        docs.append(d)
            note = f"Per-paper hybrid retrieval over {len(s['papers'])} papers → {len(docs)} chunks"
        elif qtype == "multihop" and s.get("sub_queries") and s.get("loops", 0) == 0:
            fused: dict[str, Doc] = {}
            for sq in s["sub_queries"]:
                for rank, d in enumerate(r.hybrid(sq, 5)):
                    if d.id in fused:
                        fused[d.id].score += 1 / (config.RRF_K + rank + 1)
                    else:
                        d.score = 1 / (config.RRF_K + rank + 1)
                        fused[d.id] = d
            for p in s.get("papers", []):  # coverage: ensure every named paper contributes evidence
                for rank, d in enumerate(r.hybrid(q, 2, paper=p)):
                    if d.id in fused:
                        fused[d.id].score += 1 / (config.RRF_K + rank + 1)
                    else:
                        d.score = 1 / (config.RRF_K + rank + 1)
                        fused[d.id] = d
            docs = sorted(fused.values(), key=lambda d: d.score, reverse=True)[:config.FUSED_K + 2]
            note = f"Sub-query retrieval ×{len(s['sub_queries'])}" + (
                f" + coverage of {len(s['papers'])} named papers" if s.get("papers") else "") + f" → {len(docs)} chunks"
        else:
            docs = r.hybrid(q, config.FUSED_K)
            note = f"Hybrid retrieval → {len(docs)} chunks"
        # keep previously graded good docs when re-retrieving after a rewrite
        prev = [d for d in s.get("docs", []) if d.grade in ("relevant", "partial")]
        have = {d.id for d in prev}
        merged = prev + [d for d in docs if d.id not in have]
        return {"docs": merged[:config.FUSED_K + 4], "trace": [note]}

    def gate_edge(self, s: State) -> str:
        if s.get("qtype") == "out_of_scope":
            return "fallback"
        if s["mode"] in ("dense", "dense_rerank", "hybrid"):
            return "assemble"
        if s["mode"] == "adaptive" and s.get("qtype") == "factual" and s.get("loops", 0) == 0:
            # Agreement gate: if dense and BM25 independently put the same chunk in their top-3,
            # retrieval is confident and we skip the (costly) LLM evaluator.
            top_d = set(self.retriever.dense(s["query"], 3))
            top_s = set(self.retriever.sparse(s["query"], 3))
            if top_d & top_s:
                return "assemble_gated"
        return "evaluate"

    def assemble_gated(self, s: State) -> State:
        out = self.assemble({**s, "docs": s["docs"]})
        out["gated"] = True
        out["trace"] = ["Agreement gate: dense & BM25 agree → skipped evaluator (saved 1 LLM call)"] + out["trace"]
        return out

    def evaluate(self, s: State) -> State:
        docs = s["docs"]
        todo = [d for d in docs if not d.grade]
        if todo:
            passages = "\n\n".join(f"[{i}] {d.text}" for i, d in enumerate(todo, 1))
            try:
                res = llm.complete_json(
                    prompts.EVALUATOR.format(question=s["question"], passages=passages), max_tokens=2500)
                by_i = {int(x["i"]): x for x in res}
            except Exception:
                by_i = {}
            for i, d in enumerate(todo, 1):
                x = by_i.get(i, {})
                d.grade = x.get("grade", "partial") if x.get("grade") in ("relevant", "partial", "irrelevant") else "partial"
                d.evidence = x.get("evidence", "") if d.grade != "irrelevant" else ""
        v = verdict_from(docs)
        n = {g: sum(d.grade == g for d in docs) for g in ("relevant", "partial", "irrelevant")}
        return {"docs": docs, "verdict": v,
                "trace": [f"Evaluator → **{v}** ({n['relevant']} relevant · {n['partial']} partial · {n['irrelevant']} irrelevant)"]}

    def verdict_edge(self, s: State) -> str:
        if s["verdict"] == "CORRECT":
            return "assemble"
        if s["loops"] < config.MAX_CORRECTION_LOOPS:
            return "rewrite"
        return "fallback" if s["verdict"] == "INCORRECT" else "assemble"

    def rewrite(self, s: State) -> State:
        found = ", ".join(sorted({d.paper for d in s["docs"]})[:5])
        q = llm.complete(prompts.REWRITE.format(question=s["question"], query=s["query"], found=found),
                         max_tokens=80).strip().strip('"')
        return {"query": q, "loops": s["loops"] + 1, "trace": [f"Correction {s['loops'] + 1}: rewrote query → “{q}”"]}

    def fallback(self, s: State) -> State:
        docs = web_search(s["question"])
        if docs:
            return {"docs": docs, "trace": [f"Fallback: corpus insufficient → web search ({len(docs)} results)"]}
        return {"abstain": True, "docs": [],
                "trace": ["Fallback: corpus insufficient and web search unavailable → abstaining"]}

    def assemble(self, s: State) -> State:
        docs = s.get("docs", [])
        if s["mode"] in ("hybrid_crag", "adaptive") and any(d.grade for d in docs):
            rank = {"relevant": 0, "partial": 1}
            docs = [d for d in docs if d.grade in rank]
            docs.sort(key=lambda d: (rank[d.grade], -d.score))
        docs = docs[:config.FINAL_K]
        note = f"Assembled {len(docs)} chunks"
        if s.get("litm") and len(docs) > 2:
            docs = litm_order(docs)
            note += " · Lost-in-the-Middle ordering applied"
        return {"context": docs, "trace": [note]}

    def _build(self):
        g = StateGraph(State)
        for name in ("route", "retrieve", "evaluate", "rewrite", "fallback", "assemble", "assemble_gated"):
            g.add_node(name, getattr(self, name))
        g.set_entry_point("route")
        g.add_conditional_edges("route", lambda s: "fallback" if s.get("qtype") == "out_of_scope" else "retrieve",
                                {"fallback": "fallback", "retrieve": "retrieve"})
        g.add_conditional_edges("retrieve", self.gate_edge, {
            "assemble": "assemble", "assemble_gated": "assemble_gated", "evaluate": "evaluate", "fallback": "fallback"})
        g.add_conditional_edges("evaluate", self.verdict_edge, {
            "assemble": "assemble", "rewrite": "rewrite", "fallback": "fallback"})
        g.add_edge("rewrite", "retrieve")
        g.add_edge("fallback", "assemble")
        g.add_edge("assemble", END)
        g.add_edge("assemble_gated", END)
        return g.compile()

    # ---- public API
    def prepare(self, question: str, mode: str = "adaptive", litm: bool = True):
        """Yield (node, update) events as the graph runs; last event carries the full state."""
        state: State = {"question": question, "mode": mode, "litm": litm, "trace": []}
        for event in self.graph.stream(state, stream_mode="updates"):
            for node, upd in event.items():
                for k, v in upd.items():
                    state[k] = state.get(k, []) + v if k == "trace" else v
                yield node, upd, state

    def generate_stream(self, question: str, state: State, bad_claims: list[str] | None = None):
        if state.get("abstain") or not state.get("context"):
            yield ("I couldn't find a reliable answer in the paper corpus"
                   + (" (and web fallback isn't configured)." if not config.TAVILY_API_KEY else "."))
            return
        prompt = prompts.GENERATE.format(context=format_context(state["context"]), question=question)
        if bad_claims:
            prompt += prompts.REGENERATE_NOTE.format(bad="\n".join(f"- {c}" for c in bad_claims))
        yield from llm.stream(prompt, system=prompts.GENERATE_SYSTEM)

    def ground(self, answer: str, state: State) -> dict:
        if state.get("abstain") or not state.get("context"):
            return {"faithfulness": None, "unsupported": []}
        try:
            res = llm.complete_json(prompts.GROUNDING.format(context=format_context(state["context"]), answer=answer))
            claims = res.get("claims", [])
            bad = [c["claim"] for c in claims if not c.get("supported", True)]
            return {"faithfulness": (1 - len(bad) / len(claims)) if claims else 1.0, "unsupported": bad}
        except Exception:
            return {"faithfulness": None, "unsupported": []}

    def answer(self, question: str, mode: str = "adaptive", litm: bool = True, verify: bool = True) -> dict:
        state: State = {}
        for _, _, state in self.prepare(question, mode, litm):
            pass
        text = "".join(self.generate_stream(question, state))
        g = {"faithfulness": None, "unsupported": []}
        if verify and mode in ("hybrid_crag", "adaptive"):
            g = self.ground(text, state)
            if g["unsupported"]:  # one corrective regeneration
                text = "".join(self.generate_stream(question, state, g["unsupported"]))
                g = self.ground(text, state)
        return {"answer": text, "state": state, **g}
