from dataclasses import asdict, dataclass

from agents.retrieval_agent import Retrieval, evidence_block
from config.settings import CATEGORY_BY_KEY, REVIEW_THRESHOLD
from services.openai_client import create_decision

PRESENT, ABSENT = "PRESENT", "ABSENT"


@dataclass
class ChoiceResult:
    category: str
    label: str | None
    probabilities: dict[str, float]
    confidence: float | None
    refused: bool = False

    @property
    def needs_review(self) -> bool:
        return self.refused or self.confidence is None or self.confidence < REVIEW_THRESHOLD

    @property
    def display_label(self) -> str:
        if self.refused or self.label is None:
            return "NEEDS REVIEW"
        return f"{self.label} (review)" if self.needs_review else self.label

    def to_dict(self) -> dict:
        return {**asdict(self), "needs_review": self.needs_review, "display_label": self.display_label}


def choice_question(category_key: str) -> dict:
    cat = CATEGORY_BY_KEY[category_key]
    return {
        "type": "choice",
        "name": category_key,
        "instructions": (
            f"Consider only the evidence under the heading [{cat['name']}]. "
            f"Category definition: {cat['definition']} "
            "Does the contract contain a clause that matches this definition?"
        ),
        "choices": [
            {"value": PRESENT, "description": f"The evidence contains a clause that satisfies the {cat['name']} definition."},
            {"value": ABSENT, "description": f"None of the evidence satisfies the {cat['name']} definition."},
        ],
    }


def parse_choice(category_key: str, answer: dict | None) -> ChoiceResult:
    if not answer or answer.get("type") != "choice":
        return ChoiceResult(category_key, None, {}, None, refused=True)
    probs = {p["value"]: float(p["probability"]) for p in answer.get("probabilities") or []}
    return ChoiceResult(category_key, answer.get("choice"), probs, answer.get("confidence"))


def classify_clauses(retrievals: dict[str, Retrieval], client=None) -> tuple[dict[str, ChoiceResult], dict]:
    keys = list(retrievals)
    result = create_decision(evidence_block(retrievals), [choice_question(k) for k in keys], client=client)
    return {k: parse_choice(k, result["answers"].get(k)) for k in keys}, result["usage"]
