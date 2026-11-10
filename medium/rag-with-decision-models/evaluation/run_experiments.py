"""Runs the three architectures against CUAD ground truth.

    python -m evaluation.run_experiments --runs 5
    python -m evaluation.run_experiments --runs 1 --all-prepared   # every contract in data/ground_truth
"""

import argparse
import json
import statistics
import time
from collections import Counter

from agents.pipeline import EXPERIMENTS, ReviewResult, run_review
from config.settings import CATEGORIES, DEFAULT_CONTRACT_ID, RESULTS_DIR
from evaluation.choice_evaluator import binary_metrics, evaluate_choices
from evaluation.rag_evaluator import evaluate_retrieval
from evaluation.report_evaluator import citation_accuracy, completeness, groundedness
from evaluation.score_evaluator import aggregate_scores, evaluate_score
from ingestion.loader import list_prepared_contracts, load_contract
from ingestion.vector_index import load_index


def evaluate_run(result: ReviewResult, ground_truth: dict, judge: bool = True) -> dict:
    chunks_by_id = {c.chunk_id: c for r in result.retrievals.values() for c in r.chunks}
    report_eval = {
        **citation_accuracy(result.report, chunks_by_id, ground_truth),
        "completeness": completeness(result.report),
    }
    if judge:
        report_eval.update(groundedness(result.report, chunks_by_id))
    return {
        "choice": evaluate_choices(result.predicted_labels, ground_truth),
        "score": evaluate_score(result.predicted_level, ground_truth["coverage_level"], result.score),
        "report": report_eval,
    }


def consistency(runs: list[ReviewResult]) -> dict:
    """Label flip rate: share of runs that disagree with the majority label, averaged over categories."""
    if len(runs) < 2:
        return {}
    flips = {}
    for cat in CATEGORIES:
        labels = [r.predicted_labels[cat["key"]] for r in runs]
        majority = Counter(labels).most_common(1)[0][1]
        flips[cat["key"]] = 1 - majority / len(labels)
    levels = [r.predicted_level for r in runs]
    out = {
        "label_flip_rate": sum(flips.values()) / len(flips),
        "per_category_flip_rate": flips,
        "level_stdev": statistics.pstdev(levels),
        "levels": levels,
    }
    scores = [r.score.score for r in runs if r.score and r.score.score is not None]
    if len(scores) > 1:
        out["continuous_score_stdev"] = statistics.pstdev(scores)
    return out


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def run(contract_ids: list[str], experiments: list[int], n_runs: int, judge: bool) -> dict:
    output = {"contracts": contract_ids, "runs_per_experiment": n_runs, "experiments": {}, "rag": {}}
    indexes = {cid: load_index(cid) for cid in contract_ids}
    gts = {cid: load_contract(cid).ground_truth for cid in contract_ids}

    for exp in experiments:
        exp_out = {"name": EXPERIMENTS[exp], "per_contract": {}}
        tp = fp = fn = tn = 0
        score_evals, report_evals, consistencies, all_runs = [], [], [], []
        for cid in contract_ids:
            runs, evals = [], []
            for i in range(n_runs):
                print(f"[exp {exp}] {cid} run {i + 1}/{n_runs}", flush=True)
                result = run_review(exp, contract_id=cid, index=indexes[cid])
                runs.append(result)
                all_runs.append(result)
                evals.append(evaluate_run(result, gts[cid], judge=judge))
            if cid not in output["rag"]:
                output["rag"][cid] = evaluate_retrieval(runs[0].retrievals, gts[cid])
            for e in evals:
                c = e["choice"]["confusion"]
                tp, fp, fn, tn = tp + c["tp"], fp + c["fp"], fn + c["fn"], tn + c["tn"]
                score_evals.append(e["score"])
                report_evals.append(e["report"])
            cons = consistency(runs)
            if cons:
                consistencies.append(cons)
            exp_out["per_contract"][cid] = {
                "runs": [r.to_dict() for r in runs],
                "evaluations": evals,
                "consistency": cons,
            }

        exp_out["summary"] = {
            "choice": binary_metrics(tp, fp, fn, tn),
            "score": aggregate_scores(score_evals),
            "report": {
                "citation_accuracy": _mean(r.get("citation_accuracy") for r in report_evals),
                "completeness": _mean(r["completeness"] for r in report_evals),
                "groundedness": _mean(r.get("groundedness") for r in report_evals),
            },
            "consistency": {
                "label_flip_rate": _mean(c["label_flip_rate"] for c in consistencies),
                "level_stdev": _mean(c["level_stdev"] for c in consistencies),
            },
            "per_review": {
                "api_calls": _mean(r.api_calls for r in all_runs),
                "api_seconds": _mean(r.api_seconds for r in all_runs),
                "input_tokens": _mean(r.tokens["input"] for r in all_runs),
                "output_tokens": _mean(r.tokens["output"] for r in all_runs),
                "cost_usd": _mean(r.cost_usd for r in all_runs),
            },
        }
        output["experiments"][str(exp)] = exp_out

    rag = [v["summary"] for v in output["rag"].values() if v["summary"]["n_categories"]]
    output["rag_summary"] = {k: _mean(s.get(k) for s in rag) for k in ("recall@1", "recall@3", "recall@5", "precision@1", "precision@3", "precision@5", "mrr")}
    return output


def markdown_table(results: dict) -> str:
    def fmt(v):
        return "–" if v is None else f"{v:.2f}"

    lines = [
        "| # | Architecture | API calls / review | Latency / review (s) | Tokens in / out | Cost / review (USD) | Choice acc | Choice F1 | Score exact | Score MAE | Citation acc | Groundedness | Label flip rate |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for exp, e in results["experiments"].items():
        s = e["summary"]
        lines.append(
            f"| {exp} | {e['name']} | {s['per_review']['api_calls']:.0f} | {fmt(s['per_review']['api_seconds'])} | "
            f"{s['per_review']['input_tokens']:,.0f} / {s['per_review']['output_tokens']:,.0f} | {s['per_review']['cost_usd']:.5f} | "
            f"{fmt(s['choice']['accuracy'])} | {fmt(s['choice']['f1'])} | "
            f"{fmt(s['score'].get('exact_accuracy'))} | {fmt(s['score'].get('mae'))} | "
            f"{fmt(s['report']['citation_accuracy'])} | {fmt(s['report']['groundedness'])} | "
            f"{fmt(s['consistency']['label_flip_rate'])} |"
        )
    r = results["rag_summary"]
    lines += [
        "",
        "| Retrieval | Recall@1 | Recall@3 | Recall@5 | Precision@5 | MRR |",
        "|---|---|---|---|---|---|",
        f"| Hybrid (FAISS + BM25, RRF) | {fmt(r['recall@1'])} | {fmt(r['recall@3'])} | {fmt(r['recall@5'])} | {fmt(r['precision@5'])} | {fmt(r['mrr'])} |",
    ]
    return "\n".join(lines)


def judge_saved(results: dict) -> dict:
    """Adds the groundedness judge to reports already saved by a --no-judge run, without re-running the pipeline."""
    for exp in results["experiments"].values():
        scores = []
        for cid, pc in exp["per_contract"].items():
            chunks_by_id = {c.chunk_id: c for c in load_index(cid).chunks}
            for run_out, ev in zip(pc["runs"], pc["evaluations"]):
                ev["report"].update(groundedness(run_out["report"], chunks_by_id))
                scores.append(ev["report"].get("groundedness"))
        exp["summary"]["report"]["groundedness"] = _mean(scores)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--experiments", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--all-prepared", action="store_true", help="Evaluate every contract in data/ground_truth")
    parser.add_argument("--no-judge", action="store_true", help="Skip the model-judged groundedness check")
    parser.add_argument("--output", default="experiments")
    parser.add_argument("--judge-saved", action="store_true", help="Run only the groundedness judge on results/<output>.json")
    args = parser.parse_args()

    if args.judge_saved:
        path = RESULTS_DIR / f"{args.output}.json"
        results = judge_saved(json.loads(path.read_text()))
        path.write_text(json.dumps(results, indent=2, default=str))
        table = markdown_table(results)
        (RESULTS_DIR / f"{args.output}.md").write_text(table + "\n")
        print(table)
        return

    contracts = list_prepared_contracts() if args.all_prepared else [DEFAULT_CONTRACT_ID]
    started = time.time()
    results = run(contracts, args.experiments, args.runs, judge=not args.no_judge)
    results["elapsed_seconds"] = time.time() - started

    (RESULTS_DIR / f"{args.output}.json").write_text(json.dumps(results, indent=2, default=str))
    table = markdown_table(results)
    (RESULTS_DIR / f"{args.output}.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
