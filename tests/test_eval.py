import json

from eval.run import QUESTIONS, grade_answer


def test_questions_file_is_valid():
    for line in QUESTIONS.read_text().splitlines():
        q = json.loads(line)
        assert q["id"] and q["question"]
        assert q.get("expect_unknown") or (q["evidence"] and q["must_contain"])


def test_grade_requires_all_facts():
    q = {"must_contain": ["Tuesday", "Thursday"]}
    assert grade_answer(q, "Deploys run on tuesday and Thursday.")[0]
    assert not grade_answer(q, "Only Tuesday.")[0]


def test_grade_unknown():
    q = {"expect_unknown": True}
    assert grade_answer(q, "The documents don't mention parental leave.")[0]
    assert not grade_answer(q, "You get 16 weeks.")[0]


def test_grade_accepts_alternatives():
    q = {"must_contain": [["not", "never"]]}
    assert grade_answer(q, "No, alcohol is never reimbursable.")[0]
    assert not grade_answer(q, "Yes, up to 90 EUR.")[0]
