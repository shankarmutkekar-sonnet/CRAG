"""Build CRAG_submission.zip (code + Papers + docs + results; no secrets, venv or index)."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
SKIP_DIRS = {".venv", "chroma_db", "__pycache__", ".pytest_cache", ".git"}
SKIP_FILES = {".env", "CRAG_submission.zip", "checkpoint.jsonl"}

out = ROOT / "CRAG_submission.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if p.is_dir() or SKIP_DIRS & set(rel.parts) or p.name in SKIP_FILES:
            continue
        if rel.parts[0] == "Papers" and p.suffix.lower() != ".pdf":
            continue  # only the PDFs belong in the corpus folder
        z.write(p, Path("CRAG") / rel)
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
