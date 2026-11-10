"""uvicorn backend.main:app --reload"""

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agents.pipeline import DEFAULT_QUERY, ask, run_review
from config.settings import DEFAULT_CONTRACT_ID, RESULTS_DIR
from evaluation.rag_evaluator import evaluate_retrieval
from evaluation.run_experiments import evaluate_run
from ingestion.loader import load_contract
from ingestion.vector_index import load_index

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["index"] = load_index(DEFAULT_CONTRACT_ID)
    state["ground_truth"] = load_contract(DEFAULT_CONTRACT_ID).ground_truth
    yield


app = FastAPI(title="ContractIQ", lifespan=lifespan)


class ReviewRequest(BaseModel):
    query: str = DEFAULT_QUERY
    experiment: int = 3
    evaluate: bool = True


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "contract_id": DEFAULT_CONTRACT_ID, "chunks": len(state["index"].chunks)}


@app.post("/review")
def review(req: ReviewRequest):
    try:
        result = run_review(req.experiment, req.query, index=state["index"])
    except ValueError as e:
        raise HTTPException(400, str(e))
    body = result.to_dict()
    if req.evaluate and state["ground_truth"]:
        body["evaluation"] = {
            **evaluate_run(result, state["ground_truth"], judge=False),
            "rag": evaluate_retrieval(result.retrievals, state["ground_truth"]),
        }
    return body


@app.post("/ask")
def ask_endpoint(req: AskRequest):
    return ask(req.question, index=state["index"])


@app.get("/evaluation")
def evaluation():
    path = RESULTS_DIR / "experiments.json"
    if not path.exists():
        raise HTTPException(404, "Run `python -m evaluation.run_experiments` first.")
    return json.loads(path.read_text())
