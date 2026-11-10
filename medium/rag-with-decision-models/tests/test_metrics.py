import pytest

from agents.retrieval_agent import Retrieval
from evaluation.choice_evaluator import evaluate_choices
from evaluation.rag_evaluator import evaluate_retrieval
from evaluation.score_evaluator import aggregate_scores, evaluate_score
from ingestion.chunker import Chunk


def _chunk(i, start, end):
    return Chunk(f"chunk_{i:03d}", "X", "", "", start, end, "t")


def _gt(present):
    return {"clauses": {k: {"present": v, "spans": [{"start": 100, "end": 120}] if v else []} for k, v in present.items()}}


def test_choice_metrics():
    gt = _gt({"a": True, "b": True, "c": False, "d": False})
    out = evaluate_choices({"a": "PRESENT", "b": "ABSENT", "c": "PRESENT", "d": "ABSENT"}, gt)
    assert out["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert out["accuracy"] == 0.5 and out["f1"] == 0.5


def test_rag_metrics_use_span_overlap_and_skip_absent():
    gt = _gt({"a": True, "b": False})
    retrievals = {
        "a": Retrieval("a", "q", [_chunk(1, 0, 50), _chunk(2, 90, 110), _chunk(3, 200, 300)]),
        "b": Retrieval("b", "q", [_chunk(1, 0, 50)]),
    }
    s = evaluate_retrieval(retrievals, gt, ks=(1, 3))["summary"]
    assert s["n_categories"] == 1
    assert s["recall@1"] == 0 and s["recall@3"] == 1
    assert s["mrr"] == 0.5
    assert s["precision@3"] == pytest.approx(1 / 3)


def test_score_metrics():
    e = evaluate_score(3, 2)
    assert e["within_one"] and not e["exact"] and e["abs_error"] == 1
    agg = aggregate_scores([e, evaluate_score(2, 2)])
    assert agg["exact_accuracy"] == 0.5 and agg["mae"] == 0.5
