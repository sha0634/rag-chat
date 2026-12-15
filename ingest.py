"""CLI ingest: python ingest.py [folder]  (default: ./docs)"""

import sys
from pathlib import Path

from rag.documents import ingest_folder

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "docs"
counts = ingest_folder(folder)
if not counts:
    sys.exit(f"No .pdf/.txt/.md files in {folder}")
for name, n in counts.items():
    print(f"{name}: {n} chunks")
