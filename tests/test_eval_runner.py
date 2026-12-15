"""The eval runner itself: metrics, answer grading flow, and the CI gate."""

import pytest

from eval import run as ev
from rag import config

QS = [
    {"id": "a", "question": "What does ERR-4471 mean?",
     "evidence": [{"source": "product_faq.md", "text": "ERR-4471"}], "must_contain": ["compressor"]},
    {"id": "b", "question": "zzz unrelated nonsense qqq",
     "evidence": [{"source": "product_faq.md", "text": "this text does not exist"}], "must_contain": ["x"]},
    {"id": "c", "question": "parental leave?", "evidence": [], "expect_unknown": True},
]


def test_retrieval_metrics(indexed):
    report = ev.eval_retrieval(QS, ["bm25"], k=2)
    s = report["summary"]["bm25"]
    assert report["n_questions"] == 2  # unanswerable question excluded
    assert s["hit_rate"] == 0.5 and s["recall"] == 0.5
    assert s["mrr"] == 0.5  # q "a" found at rank 1, q "b" never
    rows = {r["id"]: r for r in report["details"]["bm25"]}
    assert rows["a"]["rank"] == 1 and rows["b"]["rank"] is None


def test_answer_eval_grades_and_records_errors(indexed, monkeypatch):
    replies = {"What does ERR-4471 mean?": "It is compressor protection.",
               "parental leave?": "The documents don't mention that."}

    def fake_answer(backend, question, chunks, history=None):
        if question not in replies:
            raise RuntimeError("model crashed")
        return iter([replies[question]])

    monkeypatch.setattr("rag.llm.answer", fake_answer)
    report = ev.eval_answers(QS, "ollama", agent=False, mode="bm25", k=2, limit=0)
    by_id = {r["id"]: r for r in report["details"]}
    assert by_id["a"]["pass"] and by_id["c"]["pass"]
    assert not by_id["b"]["pass"] and "model crashed" in by_id["b"]["why"]
    assert report["accuracy"] == pytest.approx(2 / 3)


def test_ci_gate_fails_below_threshold(indexed, monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ev, "setup_index", lambda rebuild: None)  # keep the test index
    monkeypatch.setattr(ev, "load_questions", lambda: QS)
    db = config.DB_PATH
    assert ev.main(["--retrieval", "--modes", "bm25", "--k", "2", "--min-hit-rate", "0.4"]) == 0
    assert ev.main(["--retrieval", "--modes", "bm25", "--k", "2", "--min-hit-rate", "0.9"]) == 1
    assert config.DB_PATH == db
    assert len(list(tmp_path.glob("*-retrieval.json"))) == 2


def test_main_requires_a_mode():
    with pytest.raises(SystemExit):
        ev.main([])
