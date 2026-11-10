import os
import re
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent.parent / ".env")

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
GT_DIR = DATA_DIR / "ground_truth"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"

for _d in (RAW_DIR, GT_DIR, PROCESSED_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DECISIONS_MODEL = os.getenv("DECISIONS_MODEL", "gpt-6-luna")
RESPONSES_MODEL = os.getenv("RESPONSES_MODEL", "gpt-5.4-mini")

DEFAULT_CONTRACT_ID = "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

MAX_CHUNK_CHARS = 1500
MIN_CHUNK_CHARS = 200
TOP_K = 5
RRF_K = 60

REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.7"))

# USD list prices per 1M tokens (third-party listings, Oct 2026). Check OpenAI's pricing page before relying on them.
PRICES_PER_MILLION_TOKENS = {
    "decisions": {"input": 0.10, "output": 0.0},  # gpt-6-luna via the Decisions API: input only
    "responses": {"input": 0.75, "output": 4.50},  # gpt-5.4-mini
}

CATEGORIES = [
    {
        "key": "governing_law",
        "name": "Governing Law",
        "cuad_name": "Governing Law",
        "definition": "A clause stating which state's or country's law governs the interpretation of the contract.",
        "keywords": "governed by the laws of, governing law, jurisdiction, construed in accordance with, venue",
        "triggers": ["governing law", "governs", "governed by", "laws of", "jurisdiction"],
    },
    {
        "key": "cap_on_liability",
        "name": "Cap on Liability",
        "cuad_name": "Cap On Liability",
        # Matches CUAD's definition. Excluding a type of damages (e.g. consequential) is not a cap.
        "definition": (
            "A clause that caps a party's liability upon breach of its obligations. This includes a time limit "
            "for the counterparty to bring claims or a maximum amount for recovery."
        ),
        "keywords": "limitation of liability, liability shall not exceed, aggregate liability, maximum amount, claims must be brought within",
        "triggers": ["liability", "liable", "damages", "cap on"],
    },
    {
        "key": "insurance",
        "name": "Insurance",
        "cuad_name": "Insurance",
        "definition": "A requirement that one party maintain insurance for the benefit of the counterparty.",
        "keywords": "insurance, insured, policy, coverage, additional insured, liability insurance",
        "triggers": ["insurance", "insured"],
    },
    {
        "key": "anti_assignment",
        "name": "Anti-Assignment",
        "cuad_name": "Anti-Assignment",
        "definition": (
            "A clause requiring consent of, or notice to, a party before the contract can be assigned "
            "or transferred to a third party."
        ),
        "keywords": "assign, assignment, transfer, prior written consent, successors and assigns",
        "triggers": ["assign", "transfer"],
    },
    {
        "key": "termination_for_convenience",
        "name": "Termination for Convenience",
        "cuad_name": "Termination For Convenience",
        "definition": (
            "A clause allowing a party to terminate the contract without cause, solely by giving notice "
            "and allowing a waiting period to expire."
        ),
        "keywords": "terminate, termination, without cause, for any reason, upon notice, days written notice",
        "triggers": ["terminat", "convenience", "without cause"],
    },
]

CATEGORY_BY_KEY = {c["key"]: c for c in CATEGORIES}

COVERAGE_LEVELS = [
    {"label": "Very Low", "description": "0 or 1 of the five review categories is covered by a substantive clause."},
    {"label": "Low", "description": "Exactly 2 of the five review categories are covered by a substantive clause."},
    {"label": "Moderate", "description": "Exactly 3 of the five review categories are covered by a substantive clause."},
    {"label": "High", "description": "Exactly 4 of the five review categories are covered by a substantive clause."},
    {"label": "Very High", "description": "All 5 review categories are covered by a substantive clause."},
]

COVERAGE_DISCLAIMER = (
    "Coverage measures whether five selected CUAD clause categories are present. "
    "It is not a legal-risk rating and says nothing about whether a clause is favourable or enforceable."
)


def coverage_level(present_count: int) -> int:
    return max(0, min(4, present_count - 1))


def contract_slug(contract_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", contract_id.lower()).strip("_")
