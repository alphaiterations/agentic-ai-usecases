from dataclasses import dataclass, field

from config.settings import CATEGORIES, TOP_K
from ingestion.chunker import Chunk
from ingestion.vector_index import HybridIndex


@dataclass
class Retrieval:
    category: str
    query: str
    chunks: list[Chunk]
    scores: list[float] = field(default_factory=list)


def category_query(category: dict) -> str:
    return f"{category['name']}. {category['definition']} {category['keywords']}"


def retrieve_for_categories(index: HybridIndex, k: int = TOP_K) -> dict[str, Retrieval]:
    results = {}
    for cat in CATEGORIES:
        query = category_query(cat)
        hits = index.search(query, k)
        results[cat["key"]] = Retrieval(cat["key"], query, [c for c, _ in hits], [s for _, s in hits])
    return results


def retrieve(index: HybridIndex, query: str, k: int = TOP_K) -> list[Chunk]:
    return [c for c, _ in index.search(query, k)]


def format_chunk(chunk: Chunk) -> str:
    return f"[{chunk.chunk_id} | {chunk.ref}]\n{chunk.text}"


def evidence_block(retrievals: dict[str, Retrieval]) -> str:
    """Groups evidence under a heading per category so each Decisions question can be pointed at its own section."""
    names = {c["key"]: c["name"] for c in CATEGORIES}
    parts = []
    for key, r in retrievals.items():
        body = "\n\n".join(format_chunk(c) for c in r.chunks)
        parts.append(f"=== EVIDENCE FOR [{names[key]}] ===\n{body}")
    return "\n\n".join(parts)
