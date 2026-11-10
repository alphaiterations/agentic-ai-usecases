from config.settings import CATEGORIES, coverage_level
from scripts.prepare_data import build_ground_truth, verify_spans

CONTEXT = "This Agreement is governed by the laws of Illinois. Company will carry insurance."


def _doc(present: dict[str, str]) -> dict:
    qas = []
    for cat in CATEGORIES:
        text = present.get(cat["cuad_name"])
        answers = [{"text": text, "answer_start": CONTEXT.index(text)}] if text else []
        qas.append({"id": f"DOC__{cat['cuad_name']}", "answers": answers, "is_impossible": not answers})
    return {"title": "DOC", "paragraphs": [{"context": CONTEXT, "qas": qas}]}


def test_non_empty_answer_means_present():
    gt = build_ground_truth(_doc({"Governing Law": "governed by the laws of Illinois", "Insurance": "carry insurance"}))
    assert gt["clauses"]["governing_law"]["present"]
    assert gt["clauses"]["insurance"]["present"]
    assert not gt["clauses"]["cap_on_liability"]["present"]
    assert gt["coverage_count"] == 2 and gt["coverage_level"] == 1
    assert verify_spans(gt, CONTEXT) == []


def test_coverage_level_mapping():
    assert [coverage_level(n) for n in range(6)] == [0, 0, 1, 2, 3, 4]
