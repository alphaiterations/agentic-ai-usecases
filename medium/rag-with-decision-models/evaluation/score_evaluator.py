def evaluate_score(predicted_level: int, gt_level: int, score=None) -> dict:
    result = {
        "predicted_level": predicted_level,
        "ground_truth_level": gt_level,
        "exact": predicted_level == gt_level,
        "within_one": abs(predicted_level - gt_level) <= 1,
        "abs_error": abs(predicted_level - gt_level),
    }
    if score is not None and score.distribution:
        result["continuous_score"] = score.score
        result["continuous_abs_error"] = abs(score.score - gt_level)
        result["gt_probability_mass"] = next((d["probability"] for d in score.distribution if d["value"] == gt_level), 0.0)
        result["distribution"] = score.distribution
        result["confidence"] = score.confidence
    return result


def aggregate_scores(results: list[dict]) -> dict:
    """Ordinal agreement over many contracts. The weighted MAE uses the CUAD level as the weight bucket so rare levels count as much as common ones."""
    if not results:
        return {}
    n = len(results)
    by_level: dict[int, list[int]] = {}
    for r in results:
        by_level.setdefault(r["ground_truth_level"], []).append(r["abs_error"])
    weighted_mae = sum(sum(v) / len(v) for v in by_level.values()) / len(by_level)
    return {
        "n": n,
        "exact_accuracy": sum(r["exact"] for r in results) / n,
        "within_one_accuracy": sum(r["within_one"] for r in results) / n,
        "mae": sum(r["abs_error"] for r in results) / n,
        "macro_weighted_mae": weighted_mae,
    }
