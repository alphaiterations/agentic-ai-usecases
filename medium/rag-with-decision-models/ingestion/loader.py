import json
import re
from dataclasses import dataclass
from pathlib import Path

from config.settings import GT_DIR, RAW_DIR, contract_slug


@dataclass
class Contract:
    contract_id: str
    text: str
    pdf_path: Path | None
    ground_truth: dict | None


def load_contract(contract_id: str) -> Contract:
    slug = contract_slug(contract_id)
    txt_path = RAW_DIR / f"{slug}.txt"
    if not txt_path.exists():
        raise FileNotFoundError(f"{txt_path} not found. Run scripts/prepare_data.py first.")
    pdf_path = RAW_DIR / f"{slug}.pdf"
    gt_path = GT_DIR / f"{slug}.json"
    return Contract(
        contract_id=contract_id,
        text=txt_path.read_text(encoding="utf-8"),
        pdf_path=pdf_path if pdf_path.exists() else None,
        ground_truth=json.loads(gt_path.read_text()) if gt_path.exists() else None,
    )


def list_prepared_contracts() -> list[str]:
    return sorted(json.loads(p.read_text())["contract_id"] for p in GT_DIR.glob("*.json"))


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def pdf_page_texts(pdf_path: Path) -> list[str]:
    import fitz

    with fitz.open(pdf_path) as doc:
        return [_normalise(page.get_text()) for page in doc]


def find_page(snippet: str, pages: list[str]) -> int | None:
    """Returns the 1-based PDF page that contains the start of `snippet`, trying shorter probes if needed."""
    words = _normalise(snippet).split()
    for n_words in (12, 8, 5):
        if len(words) < n_words and n_words != 5:
            continue
        probe = " ".join(words[:n_words])
        if not probe:
            return None
        for i, page in enumerate(pages):
            if probe in page:
                return i + 1
    return None
