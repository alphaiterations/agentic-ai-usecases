from agents.retrieval_agent import Retrieval
from ingestion.chunker import Chunk


def is_relevant(chunk: Chunk, spans: list[dict]) -> bool:
    return any(chunk.char_start < s["end"] and s["start"] < chunk.char_end for s in spans)


def evaluate_retrieval(retrievals: dict[str, Retrieval], ground_truth: dict, ks=(1, 3, 5)) -> dict:
    """Recall@K, Precision@K and MRR over categories that have at least one annotated CUAD span."""
    per_category = {}
    for key, r in retrievals.items():
        spans = ground_truth["clauses"][key]["spans"]
        if not spans:
            continue
        rel = [is_relevant(c, spans) for c in r.chunks]
        first = next((i for i, x in enumerate(rel) if x), None)
        per_category[key] = {
            "relevance": rel,
            "reciprocal_rank": 0.0 if first is None else 1 / (first + 1),
            **{f"hit@{k}": float(any(rel[:k])) for k in ks},
            **{f"precision@{k}": sum(rel[:k]) / k for k in ks},
        }

    n = len(per_category)
    summary = {"n_categories": n}
    if n:
        summary["mrr"] = sum(v["reciprocal_rank"] for v in per_category.values()) / n
        for k in ks:
            summary[f"recall@{k}"] = sum(v[f"hit@{k}"] for v in per_category.values()) / n
            summary[f"precision@{k}"] = sum(v[f"precision@{k}"] for v in per_category.values()) / n
    return {"summary": summary, "per_category": per_category}
