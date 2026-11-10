| # | Architecture | API calls / review | Latency / review (s) | Tokens in / out | Cost / review (USD) | Choice acc | Choice F1 | Score exact | Score MAE | Citation acc | Groundedness | Label flip rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | RAG + Responses | 1 | 4.35 | 6,288 / 448 | 0.00673 | 0.84 | 0.88 | 0.20 | 0.80 | 1.00 | 0.93 | 0.04 |
| 2 | RAG + Choice + Responses | 2 | 4.62 | 12,853 / 474 | 0.00757 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.96 | 0.00 |
| 3 | RAG + Choice + Score + Responses | 3 | 5.28 | 18,884 / 493 | 0.00837 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.99 | 0.00 |

| Retrieval | Recall@1 | Recall@3 | Recall@5 | Precision@5 | MRR |
|---|---|---|---|---|---|
| Hybrid (FAISS + BM25, RRF) | 1.00 | 1.00 | 1.00 | 0.27 | 1.00 |
