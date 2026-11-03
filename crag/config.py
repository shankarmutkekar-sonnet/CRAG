"""Central configuration. Override via environment variables or .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PAPERS_DIR = ROOT / "Papers"
CHROMA_DIR = ROOT / "chroma_db"
BM25_PATH = ROOT / "chroma_db" / "bm25_corpus.json"
COLLECTION = "papers"

# Local, free models
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Claude models (Haiku = cheap/frequent calls, Sonnet = final answer)
FAST_MODEL = os.getenv("FAST_MODEL", "claude-haiku-5-5")
MAIN_MODEL = os.getenv("MAIN_MODEL", "claude-sonnet-5-5")

# Chunking
CHUNK_CHARS = 1100
CHUNK_OVERLAP = 180

# Retrieval
DENSE_K = 12
SPARSE_K = 12
FUSED_K = 8          # chunks passed to the evaluator
FINAL_K = 6          # chunks kept for generation
RRF_K = 60
MAX_CORRECTION_LOOPS = 2

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# Bump when pipeline behaviour changes, so stale checkpointed eval rows are never mixed in.
PIPELINE_VERSION = "v3-claim-style-paperqueries"
