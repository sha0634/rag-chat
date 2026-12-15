import pytest

from rag import config, search
from rag.documents import ingest_folder


@pytest.fixture(scope="session")
def indexed(tmp_path_factory):
    """Index docs/ into a throwaway vector store for the whole test session."""
    config.DB_PATH = tmp_path_factory.mktemp("chroma")
    search.invalidate_bm25()
    counts = ingest_folder(config.ROOT / "docs")
    assert counts, "docs/ should contain sample documents"
    return counts
