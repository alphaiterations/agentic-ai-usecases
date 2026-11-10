from config.settings import CATEGORIES
from evaluation.rag_evaluator import is_relevant
from services.openai_client import create_decision


def citation_accuracy(report: dict, chunks_by_id: dict, ground_truth: dict) -> dict:
    """Share of citations, for categories CUAD marks as present, that overlap an annotated span of that category."""
    good = total = 0
    for f in report["findings"]:
        spans = ground_truth["clauses"][f["category_key"]]["spans"]
        if not spans:
            continue
        for c in f["citations"]:
            total += 1
            good += is_relevant(chunks_by_id[c["chunk_id"]], spans)
    return {"citation_accuracy": good / total if total else None, "n_citations": total}


def completeness(report: dict) -> float:
    covered = {f["category_key"] for f in report["findings"] if f["explanation"].strip()}
    return len(covered) / len(CATEGORIES)


def groundedness(report: dict, chunks_by_id: dict, client=None) -> dict:
    """Model-judged: a Decisions API predicate per finding asks whether the explanation is supported by its cited text."""
    questions, blocks = [], []
    for f in report["findings"]:
        if not f["citations"]:
            continue
        cited = "\n\n".join(chunks_by_id[c["chunk_id"]].text for c in f["citations"])
        blocks.append(f"=== [{f['category_key']}] ===\nCITED TEXT:\n{cited}\n\nEXPLANATION:\n{f['explanation']}\nQUOTE:\n{f['evidence_quote']}")
        questions.append(
            {
                "type": "predicate",
                "name": f["category_key"],
                "instructions": (
                    f"Under the heading [{f['category_key']}], is every factual claim in the EXPLANATION and QUOTE "
                    "supported by the CITED TEXT?"
                ),
            }
        )
    if not questions:
        return {"groundedness": None, "per_category": {}}
    answers = create_decision("\n\n".join(blocks), questions, client=client)["answers"]
    per = {k: a.get("probability") for k, a in answers.items() if a.get("type") == "predicate"}
    return {"groundedness": sum(per.values()) / len(per) if per else None, "per_category": per, "judge": "decisions-api predicate (model-judged)"}
