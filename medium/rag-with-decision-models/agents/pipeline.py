import time
from dataclasses import dataclass, field

from agents.choice_decision import classify_clauses
from agents.response_agent import answer_question, generate_report
from agents.retrieval_agent import Retrieval, retrieve, retrieve_for_categories
from agents.score_decision import score_coverage
from config.settings import CATEGORIES, CATEGORY_BY_KEY, DEFAULT_CONTRACT_ID, PRICES_PER_MILLION_TOKENS
from ingestion.vector_index import HybridIndex, load_index

EXPERIMENTS = {
    1: "RAG + Responses",
    2: "RAG + Choice + Responses",
    3: "RAG + Choice + Score + Responses",
}

DEFAULT_QUERY = "Review this agreement for the five selected clause categories and summarise its clause coverage."


@dataclass
class ReviewResult:
    contract_id: str
    experiment: int
    retrievals: dict[str, Retrieval]
    choices: dict | None
    score: object | None
    report: dict
    timings: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)

    @property
    def predicted_labels(self) -> dict[str, str]:
        """PRESENT/ABSENT per category; a refusal counts as ABSENT so metrics stay binary."""
        if self.choices:
            return {k: c.label or "ABSENT" for k, c in self.choices.items()}
        return {f["category_key"]: "PRESENT" if f["status"] == "PRESENT" else "ABSENT" for f in self.report["findings"]}

    @property
    def predicted_level(self) -> int:
        return self.report["coverage"]["level"]

    @property
    def api_calls(self) -> int:
        return len(self.usage)

    @property
    def api_seconds(self) -> float:
        return sum(self.timings.get(k, 0.0) for k in self.usage)

    @property
    def tokens(self) -> dict:
        return {
            "input": sum((u or {}).get("input_tokens") or 0 for u in self.usage.values()),
            "output": sum((u or {}).get("output_tokens") or 0 for u in self.usage.values()),
        }

    @property
    def cost_usd(self) -> float:
        """List-price estimate; ignores prompt-cache discounts and surcharges."""
        total = 0.0
        for call, u in self.usage.items():
            price = PRICES_PER_MILLION_TOKENS["responses" if call == "responses" else "decisions"]
            total += ((u or {}).get("input_tokens") or 0) * price["input"] / 1e6
            total += ((u or {}).get("output_tokens") or 0) * price["output"] / 1e6
        return total

    def to_dict(self) -> dict:
        return {
            "contract_id": self.contract_id,
            "experiment": self.experiment,
            "experiment_name": EXPERIMENTS[self.experiment],
            "retrievals": {
                k: [{"chunk_id": c.chunk_id, "ref": c.ref, "score": s} for c, s in zip(r.chunks, r.scores)]
                for k, r in self.retrievals.items()
            },
            "choices": {k: c.to_dict() for k, c in self.choices.items()} if self.choices else None,
            "score": self.score.to_dict() if self.score else None,
            "report": self.report,
            "predicted_labels": self.predicted_labels,
            "predicted_level": self.predicted_level,
            "timings": self.timings,
            "usage": self.usage,
            "api_calls": self.api_calls,
            "api_seconds": self.api_seconds,
            "tokens": self.tokens,
            "cost_usd": self.cost_usd,
        }


def run_review(
    experiment: int = 3,
    query: str = DEFAULT_QUERY,
    contract_id: str = DEFAULT_CONTRACT_ID,
    index: HybridIndex | None = None,
) -> ReviewResult:
    if experiment not in EXPERIMENTS:
        raise ValueError(f"experiment must be one of {list(EXPERIMENTS)}")
    index = index or load_index(contract_id)
    timings, usage = {}, {}

    t = time.perf_counter()
    retrievals = retrieve_for_categories(index)
    timings["retrieval"] = time.perf_counter() - t

    choices = score = None
    if experiment >= 2:
        t = time.perf_counter()
        choices, usage["choice"] = classify_clauses(retrievals)
        timings["choice"] = time.perf_counter() - t
    if experiment == 3:
        t = time.perf_counter()
        score, usage["score"] = score_coverage(retrievals)
        timings["score"] = time.perf_counter() - t

    t = time.perf_counter()
    report, usage["responses"] = generate_report(query, retrievals, choices, score)
    timings["responses"] = time.perf_counter() - t
    return ReviewResult(contract_id, experiment, retrievals, choices, score, report, timings, usage)


def match_category(question: str) -> str | None:
    q = question.lower()
    for cat in CATEGORIES:
        if any(t in q for t in [cat["name"].lower(), *cat["triggers"]]):
            return cat["key"]
    return None


def ask(question: str, contract_id: str = DEFAULT_CONTRACT_ID, index: HybridIndex | None = None) -> dict:
    index = index or load_index(contract_id)
    chunks = retrieve(index, question)
    category = match_category(question)
    decision = None
    if category:
        category_hits = retrieve_for_categories(index)[category]
        seen = {c.chunk_id for c in chunks}
        chunks += [c for c in category_hits.chunks if c.chunk_id not in seen]
        choices, _ = classify_clauses({category: Retrieval(category, question, chunks)})
        decision = choices[category]
    note = ""
    if decision:
        note = (
            f"Choice decision model says the {CATEGORY_BY_KEY[category]['name']} clause is {decision.display_label} "
            f"(confidence {decision.confidence}). Use this and explain it."
        )
    result = answer_question(question, chunks, note)
    result["decision"] = {"category": category, **decision.to_dict()} if decision else None
    return result
