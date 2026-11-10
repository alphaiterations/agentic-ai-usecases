import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from agents.choice_decision import ChoiceResult
from agents.retrieval_agent import Retrieval, evidence_block, format_chunk
from agents.score_decision import ScoreResult
from config.settings import CATEGORIES, COVERAGE_DISCLAIMER, COVERAGE_LEVELS, RESPONSES_MODEL, coverage_level
from ingestion.chunker import Chunk
from services.openai_client import get_client, with_retry

Status = Literal["PRESENT", "ABSENT", "NEEDS_REVIEW"]


class CategoryFinding(BaseModel):
    category_key: str
    status: Status
    cited_chunk_ids: list[str] = Field(description="Only chunk ids that appear in the evidence, e.g. chunk_012.")
    evidence_quote: str = Field(description="Short verbatim quote from a cited chunk, or empty if absent.")
    explanation: str


class Coverage(BaseModel):
    present_count: int
    level: int
    level_label: str


class ContractReviewReport(BaseModel):
    findings: list[CategoryFinding]
    coverage: Coverage
    assessment: str
    recommended_follow_up: list[str]


SYSTEM_PROMPT = (
    "You are a contract review assistant. Base every statement on the supplied contract evidence and cite chunk ids. "
    "Never invent clause text. You are not giving legal advice. " + COVERAGE_DISCLAIMER
)


def _decision_context(choices: dict[str, ChoiceResult] | None, score: ScoreResult | None) -> str:
    if not choices:
        return (
            "No decision-model outputs are available. Decide yourself, for each category, whether the evidence contains "
            "a matching clause (PRESENT/ABSENT), then count the PRESENT categories and map the count to a coverage level."
        )
    lines = ["Decision-model outputs (authoritative; explain them, do not change them):"]
    for key, c in choices.items():
        probs = ", ".join(f"{v}={p:.2f}" for v, p in c.probabilities.items())
        lines.append(f"- {key}: {c.display_label} (confidence={c.confidence}, {probs})")
    if score:
        lines.append(
            f"- coverage score (0-4 scale) = {score.score}, most likely level = {score.argmax_level}, "
            f"distribution = {json.dumps(score.distribution)}"
        )
        if score.argmax_level is not None:
            level = score.argmax_level
            present = sum(1 for c in choices.values() if c.label == "PRESENT")
            lines.append(
                f"The coverage level for this report is {level} ({COVERAGE_LEVELS[level]['label']}), from the score model. "
                "Use exactly this level and label in the assessment."
            )
            if coverage_level(present) != level:
                lines.append(
                    f"The choice model marks {present} categories PRESENT, which would imply level {coverage_level(present)}. "
                    "State this disagreement in the assessment and recommend reviewing the least certain PRESENT category."
                )
    return "\n".join(lines)


def _status(choice: ChoiceResult) -> str:
    return "NEEDS_REVIEW" if choice.refused or choice.label is None else choice.label


def generate_report(
    query: str,
    retrievals: dict[str, Retrieval],
    choices: dict[str, ChoiceResult] | None = None,
    score: ScoreResult | None = None,
    client=None,
) -> tuple[dict, dict]:
    """Returns (final report, token usage of the Responses call)."""
    client = client or get_client()
    response = with_retry(
        client.responses.parse,
        model=RESPONSES_MODEL,
        input=build_report_messages(query, retrievals, choices, score),
        text_format=ContractReviewReport,
    )
    report: ContractReviewReport = response.output_parsed
    usage = getattr(response, "usage", None)
    return _finalise(report, retrievals, choices, score), (usage.model_dump() if usage else {})


def build_report_messages(query, retrievals, choices=None, score=None) -> list[dict]:
    categories = "\n".join(f"- {c['key']}: {c['name']} — {c['definition']}" for c in CATEGORIES)
    levels = "\n".join(f"{i} – {lvl['label']}: {lvl['description']}" for i, lvl in enumerate(COVERAGE_LEVELS))
    user = (
        f"User request: {query}\n\nReview categories:\n{categories}\n\nCoverage levels:\n{levels}\n\n"
        f"{_decision_context(choices, score)}\n\nContract evidence:\n{evidence_block(retrievals)}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _finalise(report, retrievals, choices, score) -> dict:
    """Pins decision outputs into the report and drops any citation that was not in the evidence."""
    chunks = {c.chunk_id: c for r in retrievals.values() for c in r.chunks}
    findings = {f.category_key: f for f in report.findings}
    out = []
    for cat in CATEGORIES:
        f = findings.get(cat["key"])
        status = _status(choices[cat["key"]]) if choices else (f.status if f else "NEEDS_REVIEW")
        cited = [chunks[i] for i in (f.cited_chunk_ids if f else []) if i in chunks]
        out.append(
            {
                "category_key": cat["key"],
                "category": cat["name"],
                "status": status,
                "needs_review": bool(choices and choices[cat["key"]].needs_review),
                "citations": [{"chunk_id": c.chunk_id, "ref": c.ref, "page": c.page} for c in cited],
                "evidence_quote": f.evidence_quote if f else "",
                "explanation": f.explanation if f else "",
            }
        )

    if choices:
        count = sum(1 for f in out if f["status"] == "PRESENT")
        level = coverage_level(count)
        if score and score.argmax_level is not None:
            level = score.argmax_level
        coverage = {"present_count": count, "level": level, "level_label": COVERAGE_LEVELS[level]["label"]}
        coverage["source"] = "score_model" if score else "choice_count"
    else:
        coverage = {**report.coverage.model_dump(), "source": "responses_model"}
        coverage["level"] = max(0, min(4, coverage["level"]))

    return {
        "findings": out,
        "coverage": coverage,
        "assessment": report.assessment,
        "recommended_follow_up": report.recommended_follow_up,
        "disclaimer": COVERAGE_DISCLAIMER,
    }


def answer_question(question: str, chunks: list[Chunk], decision_note: str = "", client=None) -> dict:
    client = client or get_client()
    evidence = "\n\n".join(format_chunk(c) for c in chunks)
    response = with_retry(
        client.responses.create,
        model=RESPONSES_MODEL,
        instructions=SYSTEM_PROMPT + " Answer concisely. Quote the relevant clause and cite chunk ids in square brackets.",
        input=f"Question: {question}\n\n{decision_note}\n\nContract evidence:\n{evidence}",
    )
    text = response.output_text
    by_id = {c.chunk_id: c for c in chunks}
    cited = [by_id[i] for i in dict.fromkeys(re.findall(r"chunk_\d{3}", text)) if i in by_id]
    return {"answer": text, "citations": [{"chunk_id": c.chunk_id, "ref": c.ref, "page": c.page, "text": c.text} for c in cited]}
