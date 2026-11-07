"""Hybrid retrieval: dense (Chroma) + sparse (BM25) fused with Reciprocal Rank Fusion."""
import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from . import config

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def norm(text: str) -> str:
    """NFKC folds PDF ligatures (ﬁ->fi, ﬂ->fl) so BM25 and the LLM see clean text."""
    return unicodedata.normalize("NFKC", text)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(norm(text).lower())


@dataclass
class Doc:
    id: str
    paper: str
    section: str
    page: int
    text: str
    score: float = 0.0
    grade: str = ""        # filled by the evaluator
    evidence: str = ""     # refined, verbatim evidence

    def cite(self) -> str:
        return f"{self.paper}, p.{self.page}" if self.page else f"{self.paper} ({self.section})"


@lru_cache(maxsize=1)
def _embedder():
    return SentenceTransformer(config.EMBED_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    return CrossEncoder(config.RERANK_MODEL)


class HybridRetriever:
    def __init__(self):
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.col = client.get_collection(config.COLLECTION)
        rows = json.loads(config.BM25_PATH.read_text(encoding="utf-8"))
        for r in rows:
            r["text"], r["section"] = norm(r["text"]), norm(r["section"])
        self.rows = {r["id"]: r for r in rows}
        self.ids = [r["id"] for r in rows]
        self.bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
        self.papers = sorted({r["paper"] for r in rows})
        first = {}
        for r in rows:
            first.setdefault(r["paper"], r["text"])
        # chunk 0 starts with the paper's real title; use it to describe each corpus paper to the router
        boiler = re.compile(r"(?i)^\s*(provided|permission|copyright|©|abstract)")
        self.titles = {p: ("" if boiler.match(t) else re.sub(r"\s+", " ", t[:110]).rsplit(" ", 1)[0])
                       for p, t in first.items()}

    def _doc(self, cid: str, score: float = 0.0) -> Doc:
        r = self.rows[cid]
        return Doc(cid, r["paper"], r["section"], r["page"], r["text"], score)

    # --- individual retrievers -------------------------------------------------
    def dense(self, query: str, k: int, paper: str | None = None) -> list[str]:
        q = _embedder().encode([config.BGE_QUERY_PREFIX + query], normalize_embeddings=True)
        res = self.col.query(
            query_embeddings=q.tolist(),
            n_results=k,
            where={"paper": paper} if paper else None,
        )
        return res["ids"][0]

    def sparse(self, query: str, k: int, paper: str | None = None) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            cid = self.ids[i]
            if paper and self.rows[cid]["paper"] != paper:
                continue
            out.append(cid)
            if len(out) == k:
                break
        return out

    # --- public API ------------------------------------------------------------
    def dense_only(self, query: str, k: int = config.FUSED_K, paper: str | None = None) -> list[Doc]:
        return [self._doc(c, 1 / (1 + i)) for i, c in enumerate(self.dense(query, k, paper))]

    def hybrid(self, query: str, k: int = config.FUSED_K, paper: str | None = None) -> list[Doc]:
        fused: dict[str, float] = {}
        for ranking in (self.dense(query, config.DENSE_K, paper), self.sparse(query, config.SPARSE_K, paper)):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + rank + 1)
        top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [self._doc(c, s) for c, s in top]

    def rerank(self, query: str, docs: list[Doc], k: int = config.FINAL_K) -> list[Doc]:
        """Cross-encoder reranker, used only for the 'dense + reranker' baseline."""
        scores = _reranker().predict([(query, d.text) for d in docs])
        for d, s in zip(docs, scores):
            d.score = float(s)
        return sorted(docs, key=lambda d: d.score, reverse=True)[:k]
