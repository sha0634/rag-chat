import pytest

from rag.search import Chunk, bm25_search, rrf, search, tokenize, vector_search


def c(i):
    return Chunk(id=i, text=i, source="s", chunk=0)


def test_tokenize_keeps_codes_searchable():
    assert tokenize("Error ERR-4471!") == ["error", "err", "4471"]


def test_rrf_rewards_items_ranked_high_in_both_lists():
    fused = rrf([[c("a"), c("b"), c("c")], [c("b"), c("d")]])
    assert [x.id for x in fused][:2] == ["b", "a"]
    assert {x.id for x in fused} == {"a", "b", "c", "d"}


def test_bm25_finds_exact_error_code(indexed):
    top = bm25_search("ERR-4471", k=1)[0]
    assert top.source == "product_faq.md" and "ERR-4471" in top.text


def test_vector_finds_paraphrase(indexed):
    results = vector_search("how much vacation do I get", k=2)
    assert any(r.source == "onboarding.md" for r in results)


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid", "hybrid_rerank"])
def test_all_modes_return_k_results(indexed, mode):
    results = search("hotel limit in Zurich", k=3, mode=mode)
    assert 1 <= len(results) <= 3
    assert any(r.source == "expense_policy.md" for r in results)


def test_unknown_mode_raises(indexed):
    with pytest.raises(ValueError):
        search("x", mode="nope")
