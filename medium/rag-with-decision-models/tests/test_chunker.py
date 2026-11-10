import json

import pytest

from config.settings import DEFAULT_CONTRACT_ID, GT_DIR, RAW_DIR, contract_slug
from ingestion.chunker import chunk_contract

SAMPLE = """DISTRIBUTOR AGREEMENT

This agreement is made between A and B.

1. Appointment. Company appoints Distributor as its exclusive distributor.

2. Term. This agreement lasts five years.

(a) It may be renewed.

(b) Renewal requires notice.

12. GOVERNING LAW. This Agreement is to be construed according to the laws of the State of Illinois.
"""


def test_chunks_preserve_offsets_and_sections():
    chunks = chunk_contract("X", SAMPLE)
    assert chunks
    for c in chunks:
        assert SAMPLE[c.char_start:c.char_end].strip() == c.text
    assert any(c.section_number == "12" for c in chunks)
    assert chunks[0].char_start == 0 and chunks[-1].char_end == len(SAMPLE)


def test_long_sections_are_split():
    text = "1. Long. " + "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(20))
    chunks = chunk_contract("X", text)
    assert len(chunks) > 1
    assert all(len(c.text) <= 1600 for c in chunks)


@pytest.mark.skipif(not (RAW_DIR / f"{contract_slug(DEFAULT_CONTRACT_ID)}.txt").exists(), reason="CUAD data not prepared")
def test_every_ground_truth_span_is_inside_a_chunk():
    slug = contract_slug(DEFAULT_CONTRACT_ID)
    text = (RAW_DIR / f"{slug}.txt").read_text(encoding="utf-8")
    gt = json.loads((GT_DIR / f"{slug}.json").read_text())
    chunks = chunk_contract(DEFAULT_CONTRACT_ID, text)
    for clause in gt["clauses"].values():
        for span in clause["spans"]:
            assert any(c.char_start <= span["start"] and span["end"] <= c.char_end for c in chunks), span["text"][:60]
