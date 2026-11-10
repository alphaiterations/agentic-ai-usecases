def evaluate_choices(predicted: dict[str, str], ground_truth: dict) -> dict:
    """Binary metrics with PRESENT as the positive class."""
    tp = fp = fn = tn = 0
    rows = []
    for key, label in predicted.items():
        actual = ground_truth["clauses"][key]["present"]
        pred = label == "PRESENT"
        tp += pred and actual
        fp += pred and not actual
        fn += (not pred) and actual
        tn += (not pred) and (not actual)
        rows.append({"category": key, "predicted": label, "ground_truth": "PRESENT" if actual else "ABSENT", "correct": pred == actual})
    return {**binary_metrics(tp, fp, fn, tn), "rows": rows}


def binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
