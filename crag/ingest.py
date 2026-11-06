"""PDF -> section-aware chunks -> ChromaDB (dense) + BM25 corpus (sparse).

Run:  python -m crag.ingest [--reset]
"""
import argparse
import json
import re
from dataclasses import dataclass, asdict

import pymupdf  # PyMuPDF

from . import config

HEADING_RE = re.compile(
    r"^(?:(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[A-Z]\.)\s+[A-Z][^.!?]{2,70}|"
    r"(?:Abstract|Introduction|Related Work|Background|Method(?:s|ology)?|Experiments?|"
    r"Results|Discussion|Conclusions?|Limitations|Appendix[^\n]{0,40})\s*)$"
)
STOP_RE = re.compile(r"^(?:References|REFERENCES|Bibliography)\s*$")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


@dataclass
class Chunk:
    id: str
    paper: str
    section: str
    page: int
    text: str


def paper_title(path) -> str:
    return path.stem


def extract_blocks(pdf_path):
    """Yield (page_no, section, paragraph_text) until the references section."""
    doc = pymupdf.open(pdf_path)
    section = "Front matter"
    buf: list[str] = []
    buf_page = 1

    def flush():
        nonlocal buf
        if buf:
            text = re.sub(r"\s+", " ", " ".join(buf)).strip()
            buf = []
            if len(text) > 40:
                return (buf_page, section, text)
        return None

    for pno, page in enumerate(doc, start=1):
        for line in page.get_text("text").splitlines():
            line = line.strip()
            if not line:
                continue
            if STOP_RE.match(line):
                out = flush()
                if out:
                    yield out
                return
            if HEADING_RE.match(line):
                out = flush()
                if out:
                    yield out
                section = line[:80]
                buf_page = pno
                continue
            if not buf:
                buf_page = pno
            # de-hyphenate line-break splits
            if buf and buf[-1].endswith("-") and line[:1].islower():
                buf[-1] = buf[-1][:-1] + line
            else:
                buf.append(line)
    out = flush()
    if out:
        yield out


def chunk_section(text: str, size: int, overlap: int):
    sents = SENT_SPLIT.split(text)
    cur, cur_len = [], 0
    for s in sents:
        if cur and cur_len + len(s) > size:
            yield " ".join(cur)
            # carry trailing sentences as overlap
            keep, klen = [], 0
            for t in reversed(cur):
                if klen + len(t) > overlap:
                    break
                keep.insert(0, t)
                klen += len(t)
            cur, cur_len = keep, klen
        cur.append(s)
        cur_len += len(s)
    if cur:
        yield " ".join(cur)


def build_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    pdfs = sorted(config.PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {config.PAPERS_DIR}")
    for pdf in pdfs:
        title = paper_title(pdf)
        n = 0
        # merge consecutive blocks of the same section so chunks are not tiny
        merged: list[list] = []
        for page, section, text in extract_blocks(pdf):
            if merged and merged[-1][1] == section and len(merged[-1][2]) < config.CHUNK_CHARS * 3:
                merged[-1][2] += " " + text
            else:
                merged.append([page, section, text])
        for page, section, text in merged:
            for piece in chunk_section(text, config.CHUNK_CHARS, config.CHUNK_OVERLAP):
                if len(piece) < 120:
                    continue
                chunks.append(Chunk(f"{title}::{n}", title, section, page, piece))
                n += 1
        print(f"  {title}: {n} chunks")
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="rebuild the index from scratch")
    args = ap.parse_args()

    import chromadb
    from sentence_transformers import SentenceTransformer

    print("Parsing PDFs...")
    chunks = build_chunks()
    print(f"Total chunks: {len(chunks)}")

    config.CHROMA_DIR.mkdir(exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if args.reset:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})

    print(f"Embedding with {config.EMBED_MODEL} (local)...")
    model = SentenceTransformer(config.EMBED_MODEL)
    texts = [c.text for c in chunks]
    embs = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)

    B = 256
    for i in range(0, len(chunks), B):
        part = chunks[i:i + B]
        col.upsert(
            ids=[c.id for c in part],
            documents=[c.text for c in part],
            embeddings=embs[i:i + B].tolist(),
            metadatas=[{"paper": c.paper, "section": c.section, "page": c.page} for c in part],
        )
    config.BM25_PATH.write_text(json.dumps([asdict(c) for c in chunks]), encoding="utf-8")
    print(f"Indexed {col.count()} chunks into ChromaDB at {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
