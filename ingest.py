"""CLI ingest: python ingest.py [folder]  (default: ./docs)"""

import sys
from pathlib import Path

import rag

folder = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "docs")
files = [p for p in folder.rglob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"}]
if not files:
    sys.exit(f"No .pdf/.txt/.md files in {folder}")
for f in files:
    print(f"{f.name}: {rag.ingest(f)} chunks")
