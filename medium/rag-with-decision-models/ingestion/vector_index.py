import json
import re
from functools import lru_cache

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from config.settings import EMBEDDING_DIM, EMBEDDING_MODEL, PROCESSED_DIR, RRF_K, contract_slug
from ingestion.chunker import Chunk, assign_pages, chunk_contract
from ingestion.loader import load_contract, pdf_page_texts


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    vecs = _embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridIndex:
    """Dense FAISS + sparse BM25 over contract chunks, fused with Reciprocal Rank Fusion."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        self._faiss = faiss.IndexFlatIP(EMBEDDING_DIM)
        self._faiss.add(vectors)
        self._bm25 = BM25Okapi([_tokens(c.text) for c in chunks])

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        return [(hit["chunk"], hit["rrf"]) for hit in self.search_detailed(query, k)]

    def search_detailed(self, query: str, k: int) -> list[dict]:
        """Like `search`, but also returns the 1-based dense and BM25 ranks that were fused."""
        n = len(self.chunks)
        _, dense = self._faiss.search(embed([query]), n)
        dense_rank = {int(idx): rank for rank, idx in enumerate(dense[0]) if idx >= 0}
        sparse = np.argsort(self._bm25.get_scores(_tokens(query)))[::-1]
        sparse_rank = {int(idx): rank for rank, idx in enumerate(sparse)}

        fused = {i: 1 / (RRF_K + dense_rank[i]) + 1 / (RRF_K + sparse_rank[i]) for i in range(n)}
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [
            {"chunk": self.chunks[i], "rrf": fused[i], "dense_rank": dense_rank[i] + 1, "bm25_rank": sparse_rank[i] + 1}
            for i in top
        ]


def _paths(contract_id: str):
    folder = PROCESSED_DIR / contract_slug(contract_id)
    return folder, folder / "contract_chunks.json", folder / "vectors.npy"


def build_index(contract_id: str) -> HybridIndex:
    contract = load_contract(contract_id)
    chunks = chunk_contract(contract_id, contract.text)
    if contract.pdf_path:
        assign_pages(chunks, pdf_page_texts(contract.pdf_path))
    vectors = embed([f"{c.section_title}\n{c.text}" for c in chunks])

    folder, chunks_path, vec_path = _paths(contract_id)
    folder.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(json.dumps([c.to_dict() for c in chunks], indent=2))
    np.save(vec_path, vectors)
    return HybridIndex(chunks, vectors)


def load_index(contract_id: str, rebuild: bool = False) -> HybridIndex:
    _, chunks_path, vec_path = _paths(contract_id)
    if rebuild or not (chunks_path.exists() and vec_path.exists()):
        return build_index(contract_id)
    chunks = [Chunk(**c) for c in json.loads(chunks_path.read_text())]
    return HybridIndex(chunks, np.load(vec_path))
