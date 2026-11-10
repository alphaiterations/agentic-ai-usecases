from types import SimpleNamespace

from agents.choice_decision import classify_clauses
from agents.response_agent import ContractReviewReport, _finalise
from agents.retrieval_agent import Retrieval
from agents.score_decision import score_coverage
from config.settings import CATEGORIES
from ingestion.chunker import Chunk


class FakeClient:
    def __init__(self, answers):
        self.calls = []
        self.decisions = SimpleNamespace(create=self._create)
        self._answers = answers

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return {"answers": self._answers(kwargs["questions"]), "usage": {"input_tokens": 10}}


def _retrievals():
    chunk = Chunk("chunk_001", "X", "12", "Governing Law", 0, 10, "Illinois law governs.")
    return {c["key"]: Retrieval(c["key"], "q", [chunk]) for c in CATEGORIES}


def test_choice_batches_all_categories_in_one_call_and_handles_refusal():
    def answers(questions):
        out = []
        for q in questions:
            if q["name"] == "insurance":
                out.append({"type": "refusal", "name": None})
            else:
                out.append({"type": "choice", "name": q["name"], "choice": "PRESENT",
                            "probabilities": [{"value": "PRESENT", "probability": 0.6}, {"value": "ABSENT", "probability": 0.4}],
                            "confidence": 0.55 if q["name"] == "anti_assignment" else 0.9})
        return out

    client = FakeClient(answers)
    choices, usage = classify_clauses(_retrievals(), client=client)
    assert len(client.calls) == 1 and len(client.calls[0]["questions"]) == 5
    assert all(q["type"] == "choice" for q in client.calls[0]["questions"])
    assert choices["governing_law"].label == "PRESENT" and not choices["governing_law"].needs_review
    assert choices["anti_assignment"].needs_review
    assert choices["insurance"].refused and choices["insurance"].display_label == "NEEDS REVIEW"
    assert usage == {"input_tokens": 10}


def test_score_parsing():
    def answers(questions):
        return [{"type": "score", "name": "clause_coverage", "score": 2.3, "confidence": 0.6,
                 "probabilities": [{"value": i, "label": "x", "probability": p} for i, p in enumerate([0, 0.1, 0.5, 0.4, 0])]}]

    score, _ = score_coverage(_retrievals(), client=FakeClient(answers))
    assert score.score == 2.3 and score.argmax_level == 2 and score.rounded_level == 2


def test_finalise_drops_unknown_citations_and_pins_decisions():
    from agents.choice_decision import ChoiceResult

    report = ContractReviewReport.model_validate({
        "findings": [{"category_key": c["key"], "status": "ABSENT", "cited_chunk_ids": ["chunk_001", "chunk_999"],
                      "evidence_quote": "", "explanation": "x"} for c in CATEGORIES],
        "coverage": {"present_count": 0, "level": 0, "level_label": "Very Low"},
        "assessment": "a",
        "recommended_follow_up": [],
    })
    choices = {c["key"]: ChoiceResult(c["key"], "PRESENT", {"PRESENT": 0.9}, 0.9) for c in CATEGORIES}
    out = _finalise(report, _retrievals(), choices, None)
    assert all(f["status"] == "PRESENT" for f in out["findings"])
    assert all([c["chunk_id"] for c in f["citations"]] == ["chunk_001"] for f in out["findings"])
    assert out["coverage"]["level"] == 4 and out["coverage"]["source"] == "choice_count"
