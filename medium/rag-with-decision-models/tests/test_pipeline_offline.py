"""End-to-end run over the real CUAD contract with a fake OpenAI client (no network, no credits)."""

import re
from types import SimpleNamespace

import pytest

import agents.response_agent as response_agent
import services.openai_client as openai_client
from agents.response_agent import ContractReviewReport
from config.settings import CATEGORIES, DEFAULT_CONTRACT_ID, RAW_DIR, contract_slug

pytestmark = pytest.mark.skipif(
    not (RAW_DIR / f"{contract_slug(DEFAULT_CONTRACT_ID)}.txt").exists(), reason="CUAD data not prepared"
)


def _answer(question: dict) -> dict:
    if question["type"] == "choice":
        return {"type": "choice", "name": question["name"], "choice": "PRESENT", "confidence": 0.9,
                "probabilities": [{"value": "PRESENT", "probability": 0.9}, {"value": "ABSENT", "probability": 0.1}]}
    if question["type"] == "score":
        probs = [0.0, 0.1, 0.6, 0.3, 0.0]
        return {"type": "score", "name": question["name"], "score": 2.2, "confidence": 0.5,
                "probabilities": [{"value": i, "label": "x", "probability": p} for i, p in enumerate(probs)]}
    return {"type": "predicate", "name": question["name"], "probability": 0.8}


class FakeOpenAI:
    def __init__(self):
        self.decisions = SimpleNamespace(create=lambda **kw: {"answers": [_answer(q) for q in kw["questions"]], "usage": {}})
        self.responses = SimpleNamespace(parse=self._parse, create=self._create)

    @staticmethod
    def _parse(**kw):
        ids = re.findall(r"chunk_\d{3}", kw["input"][1]["content"])
        report = ContractReviewReport.model_validate({
            "findings": [{"category_key": c["key"], "status": "PRESENT", "cited_chunk_ids": ids[:1] + ["chunk_999"],
                          "evidence_quote": "q", "explanation": "e"} for c in CATEGORIES],
            "coverage": {"present_count": 5, "level": 4, "level_label": "Very High"},
            "assessment": "a",
            "recommended_follow_up": ["f"],
        })
        return SimpleNamespace(output_parsed=report)

    @staticmethod
    def _create(**kw):
        ids = re.findall(r"chunk_\d{3}", kw["input"])
        return SimpleNamespace(output_text=f"Answer citing [{ids[0]}].")


@pytest.fixture(autouse=True)
def fake_openai(monkeypatch):
    fake = FakeOpenAI()
    monkeypatch.setattr(openai_client, "get_client", lambda: fake)
    monkeypatch.setattr(response_agent, "get_client", lambda: fake)
    return fake


@pytest.fixture(scope="module")
def index():
    from ingestion.vector_index import load_index

    return load_index(DEFAULT_CONTRACT_ID)


@pytest.mark.parametrize("experiment", [1, 2, 3])
def test_run_review_and_evaluate(index, experiment):
    from agents.pipeline import run_review
    from evaluation.run_experiments import evaluate_run
    from ingestion.loader import load_contract

    result = run_review(experiment, index=index)
    body = result.to_dict()
    assert set(body["predicted_labels"].values()) == {"PRESENT"}
    assert all("chunk_999" not in [c["chunk_id"] for c in f["citations"]] for f in body["report"]["findings"])
    assert body["report"]["coverage"]["level"] == {1: 4, 2: 4, 3: 2}[experiment]

    ev = evaluate_run(result, load_contract(DEFAULT_CONTRACT_ID).ground_truth)
    assert ev["choice"]["accuracy"] == 0.6
    assert ev["score"]["exact"] == (experiment == 3)
    assert ev["report"]["groundedness"] == pytest.approx(0.8)


def test_ask_runs_choice_for_matched_category(index):
    from agents.pipeline import ask

    res = ask("Which law governs this agreement?", index=index)
    assert res["decision"]["category"] == "governing_law"
    assert res["citations"]


def test_run_experiments_writes_summary(index, monkeypatch):
    import evaluation.run_experiments as rx

    monkeypatch.setattr(rx, "load_index", lambda cid: index)
    out = rx.run([DEFAULT_CONTRACT_ID], [1, 3], n_runs=2, judge=False)
    assert out["experiments"]["3"]["summary"]["consistency"]["label_flip_rate"] == 0
    assert out["rag_summary"]["recall@5"] == 1.0
    assert "| 3 |" in rx.markdown_table(out)


def test_backend(index, monkeypatch):
    from fastapi.testclient import TestClient

    import backend.main as main

    monkeypatch.setattr(main, "load_index", lambda cid: index)
    with TestClient(main.app) as client:
        assert client.get("/health").json()["chunks"] == len(index.chunks)
        r = client.post("/review", json={"experiment": 3})
        assert r.status_code == 200 and r.json()["evaluation"]["score"]["exact"]
        assert client.post("/review", json={"experiment": 7}).status_code == 400
        assert client.post("/ask", json={"question": "Is there an insurance requirement?"}).json()["decision"]
