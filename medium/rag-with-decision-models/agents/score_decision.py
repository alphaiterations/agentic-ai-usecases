from dataclasses import asdict, dataclass

from agents.retrieval_agent import Retrieval, evidence_block
from config.settings import CATEGORIES, COVERAGE_LEVELS
from services.openai_client import create_decision

QUESTION_NAME = "clause_coverage"


@dataclass
class ScoreResult:
    score: float | None
    distribution: list[dict]
    confidence: float | None
    refused: bool = False

    @property
    def argmax_level(self) -> int | None:
        if not self.distribution:
            return None
        return max(self.distribution, key=lambda d: d["probability"])["value"]

    @property
    def rounded_level(self) -> int | None:
        return None if self.score is None else int(round(self.score))

    def to_dict(self) -> dict:
        return {**asdict(self), "argmax_level": self.argmax_level, "rounded_level": self.rounded_level}


def score_question() -> dict:
    names = ", ".join(c["name"] for c in CATEGORIES)
    return {
        "type": "score",
        "name": QUESTION_NAME,
        "instructions": (
            f"How comprehensively does this agreement cover these five contract review categories: {names}? "
            "Judge whether each category is covered by a substantive clause in the evidence. "
            "Retrieved text that is only loosely related, or a heading without an operative clause, does not count. "
            "Do not count the number of retrieved passages."
        ),
        "levels": COVERAGE_LEVELS,
    }


def parse_score(answer: dict | None) -> ScoreResult:
    if not answer or answer.get("type") != "score":
        return ScoreResult(None, [], None, refused=True)
    distribution = [
        {"value": int(p["value"]), "label": p.get("label"), "probability": float(p["probability"])}
        for p in answer.get("probabilities") or []
    ]
    return ScoreResult(float(answer["score"]), distribution, answer.get("confidence"))


def score_coverage(retrievals: dict[str, Retrieval], client=None) -> tuple[ScoreResult, dict]:
    result = create_decision(evidence_block(retrievals), [score_question()], client=client)
    return parse_score(result["answers"].get(QUESTION_NAME)), result["usage"]
