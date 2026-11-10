"""Builds contract text, PDF and ground-truth JSON from the official CUAD v1 archive.

Usage:
    python scripts/prepare_data.py --archive /path/to/CUAD_v1.zip
    python scripts/prepare_data.py --archive /path/to/CUAD_v1.zip --sample 25 --seed 42
"""

import argparse
import csv
import io
import json
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (  # noqa: E402
    CATEGORIES,
    COVERAGE_DISCLAIMER,
    COVERAGE_LEVELS,
    DEFAULT_CONTRACT_ID,
    GT_DIR,
    RAW_DIR,
    contract_slug,
    coverage_level,
)

csv.field_size_limit(sys.maxsize)


def build_ground_truth(doc: dict) -> dict:
    """`doc` is one entry of CUAD_v1.json["data"]. Non-empty answers mean PRESENT."""
    paragraph = doc["paragraphs"][0]
    qas = {qa["id"].split("__", 1)[1]: qa for qa in paragraph["qas"]}
    clauses = {}
    for cat in CATEGORIES:
        answers = qas[cat["cuad_name"]]["answers"]
        spans = sorted(
            ({"text": a["text"], "start": a["answer_start"], "end": a["answer_start"] + len(a["text"])} for a in answers),
            key=lambda s: s["start"],
        )
        clauses[cat["key"]] = {"category": cat["name"], "cuad_category": cat["cuad_name"], "present": bool(spans), "spans": spans}
    count = sum(c["present"] for c in clauses.values())
    level = coverage_level(count)
    return {
        "contract_id": doc["title"],
        "source": "CUAD v1 (The Atticus Project), CUAD_v1.json expert-annotated spans",
        "license": "CC BY 4.0",
        "disclaimer": COVERAGE_DISCLAIMER,
        "clauses": clauses,
        "coverage_count": count,
        "coverage_level": level,
        "coverage_label": COVERAGE_LEVELS[level]["label"],
    }


def csv_presence(rows: list[dict], contract_id: str) -> dict[str, bool] | None:
    for row in rows:
        if Path(row["Filename"]).stem.lower() == contract_id.lower():
            return {c["key"]: row[c["cuad_name"]].strip() not in ("", "[]") for c in CATEGORIES}
    return None


def find_pdf(names: list[str], contract_id: str) -> str | None:
    for name in names:
        if "full_contract_pdf/" in name and Path(name).stem.lower() == contract_id.lower():
            return name
    return None


def verify_spans(gt: dict, text: str) -> list[str]:
    return [
        f"{key}: span at {s['start']} does not match context"
        for key, clause in gt["clauses"].items()
        for s in clause["spans"]
        if text[s["start"]:s["end"]] != s["text"]
    ]


def prepare(archive: Path, contract_ids: list[str]) -> None:
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        json_name = next(n for n in names if n.endswith("CUAD_v1.json"))
        csv_name = next(n for n in names if n.endswith("master_clauses.csv"))
        data = json.loads(zf.read(json_name))["data"]
        rows = list(csv.DictReader(io.TextIOWrapper(zf.open(csv_name), encoding="utf-8")))
        docs = {d["title"]: d for d in data}

        for contract_id in contract_ids:
            doc = docs[contract_id]
            slug = contract_slug(contract_id)
            text = doc["paragraphs"][0]["context"]
            gt = build_ground_truth(doc)

            problems = verify_spans(gt, text)
            csv_labels = csv_presence(rows, contract_id)
            if csv_labels is None:
                problems.append("contract not found in master_clauses.csv")
            else:
                problems += [
                    f"{k}: JSON present={gt['clauses'][k]['present']} but CSV present={v}"
                    for k, v in csv_labels.items()
                    if v != gt["clauses"][k]["present"]
                ]
            gt["csv_cross_check"] = "ok" if not problems else problems

            (RAW_DIR / f"{slug}.txt").write_text(text, encoding="utf-8")
            pdf_name = find_pdf(names, contract_id)
            if pdf_name:
                (RAW_DIR / f"{slug}.pdf").write_bytes(zf.read(pdf_name))
            (GT_DIR / f"{slug}.json").write_text(json.dumps(gt, indent=2))

            labels = ", ".join(f"{k}={'P' if c['present'] else 'A'}" for k, c in gt["clauses"].items())
            print(f"{contract_id}: {labels} -> {gt['coverage_count']}/5, level {gt['coverage_level']} ({gt['coverage_label']})")
            for p in problems:
                print(f"  WARNING {p}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True, help="Path to CUAD_v1.zip")
    parser.add_argument("--contract-id", default=DEFAULT_CONTRACT_ID)
    parser.add_argument("--sample", type=int, default=0, help="Also prepare N randomly sampled CUAD contracts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ids = [args.contract_id]
    if args.sample:
        with zipfile.ZipFile(args.archive) as zf:
            json_name = next(n for n in zf.namelist() if n.endswith("CUAD_v1.json"))
            titles = sorted(d["title"] for d in json.loads(zf.read(json_name))["data"])
        pool = [t for t in titles if t != args.contract_id]
        ids += random.Random(args.seed).sample(pool, args.sample)
    prepare(args.archive, ids)


if __name__ == "__main__":
    main()
