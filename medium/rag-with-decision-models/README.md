# ContractIQ — RAG with OpenAI Decision Models

A contract-review assistant that combines four building blocks and measures each one against expert annotations:

1. **RAG** retrieves the clauses relevant to five review categories.
2. The **Choice decision model** classifies each category as `PRESENT` or `ABSENT`.
3. The **Score decision model** rates overall clause coverage on a 5-level rubric.
4. The **Responses API** writes a structured, cited review report.

The worked example is the **LIMEENERGYCO Distributor Agreement** (`LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT`) from [CUAD v1](https://www.atticusprojectai.org/cuad).

> **Coverage is not legal risk.** CUAD provides expert-labelled clause *spans*, not risk scores. The ground truth here records whether five selected clause categories are present. It says nothing about whether a clause is favourable, enforceable or safe.

## Architecture

```
 CUAD TXT + PDF ─► section-aware chunker ─► FAISS (MiniLM) + BM25 ─► RRF hybrid retrieval
                                                                       │ top-5 chunks per category
                                                                       ▼
                                        ┌──────── Decisions API (gpt-6-luna) ───────┐
                                        │ Choice: 5 questions, one call             │
                                        │ Score : 1 question, 5 ordered levels      │
                                        └───────────────────┬───────────────────────┘
                                                            ▼
                                       Responses API ─► ContractReviewReport (cited)
                                                            ▼
                                     Evaluation vs CUAD spans (RAG, Choice, Score, Report)
```

Each component has one job:

| Component | Question it answers |
|---|---|
| Choice | Is this particular clause present or absent? |
| Score | How comprehensively does the contract cover the five categories? |
| Responses | What does the contract say, what did the system find, and what should a reviewer check? |

The Score call never sees the Choice answers, so the two can disagree, and that disagreement is useful information.

### Review categories

| Key | CUAD category | What is checked |
|---|---|---|
| `governing_law` | Governing Law | Which jurisdiction's law governs the agreement |
| `cap_on_liability` | Cap On Liability | Whether liability is capped, damages excluded, or claims time-limited |
| `insurance` | Insurance | Whether one party must maintain insurance for the other |
| `anti_assignment` | Anti-Assignment | Whether assignment needs consent or notice |
| `termination_for_convenience` | Termination For Convenience | Whether a party can terminate without cause |

### Ground truth (derived from CUAD, not hand-labelled)

`scripts/prepare_data.py` reads `CUAD_v1.json`. A non-empty annotated answer means `PRESENT` and an empty one means `ABSENT`. It also checks the result against `master_clauses.csv`. Coverage is the number of `PRESENT` categories, mapped to a level:

| Present count | 0–1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Level | 0 Very Low | 1 Low | 2 Moderate | 3 High | 4 Very High |

For LIMEENERGYCO: Governing Law, Insurance and Anti-Assignment are present, while Cap on Liability and Termination for Convenience are absent. That gives **3/5, level 2 (Moderate)**.

## Project layout

```
config/settings.py            categories, rubric, models, thresholds
scripts/prepare_data.py       CUAD_v1.zip → data/raw/*.txt|pdf, data/ground_truth/*.json
ingestion/                    loader, section-aware chunker, hybrid FAISS + BM25 index
agents/                       retrieval, choice_decision, score_decision, response_agent, pipeline
services/openai_client.py     Decisions API wrapper with retries and refusal handling
evaluation/                   rag / choice / score / report evaluators, run_experiments
backend/main.py               FastAPI: /review, /ask, /evaluation
frontend/app.py               Streamlit: Review | Decisions | Evaluation
tests/                        pytest (offline, uses fake API clients)
```

## Setup

```bash
cd medium/rag-with-decision-models
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add OPENAI_API_KEY (or keep it in the repo-root .env)

# Download CUAD v1 (~105 MB, CC BY 4.0) and build the ground truth
curl -L -o /tmp/CUAD_v1.zip "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"
python scripts/prepare_data.py --archive /tmp/CUAD_v1.zip
```

The Decisions API is in public beta and only supports `gpt-6-luna`. It needs `openai>=3.26.0`. `RESPONSES_MODEL` selects the model that writes the report.

## Run

```bash
pytest                                            # offline tests
streamlit run frontend/app.py                     # UI (runs the pipeline in-process)
uvicorn backend.main:app --reload                 # optional API
API_URL=http://localhost:8000 streamlit run frontend/app.py
```

## Prompt lab and workflow view

The prompt lab notebook lets you edit Choice, Score, and Responses API instructions. It is dry-run by default and prints the request bodies before making any live call:

```bash
jupyter notebook notebooks/decision_response_prompt_lab.ipynb
```

Set `RUN_LIVE = True` in the notebook only when `OPENAI_API_KEY` is configured. The notebook reuses the prepared local index and does not expose the API key.

For a browser-only end-to-end trace, open [workflow.html](./workflow.html). It follows one review through eight stages (load, chunk, retrieve, Choice, Score, Responses, finalise, evaluate). Each stage shows its input, what the code does, its output, and what it hands to the next stage. A call ledger shows how many API calls each architecture makes: 1, 2 or 3 per review. It also shows that the Choice stage is a single request carrying five questions. The file makes no network requests.

The page is generated from the project code by `scripts/build_workflow_trace.py`. Chunks, retrieval ranks, the evidence block and every request payload are real. By default, the three raw API responses are illustrative and labelled as such. Every later step runs the real parsing, finalising and evaluation code on them. Pass `--live` to record real responses instead:

```bash
python scripts/build_workflow_trace.py            # illustrative API responses
python scripts/build_workflow_trace.py --live     # real API calls; saves results/workflow_trace.json
python scripts/build_workflow_trace.py --replay   # rebuild from the saved trace, no API calls
```

```bash
curl -s localhost:8000/review -H 'content-type: application/json' -d '{"experiment": 3}' | jq .report.coverage
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Does this agreement contain a limitation of liability clause?"}' | jq .answer
```

## Experiments

| # | Architecture | Where the clause labels come from | Where the coverage level comes from |
|---|---|---|---|
| 1 | RAG + Responses | Responses model (structured output) | Responses model |
| 2 | RAG + Choice + Responses | Choice model | Count of `PRESENT` labels |
| 3 | RAG + Choice + Score + Responses | Choice model | Score model (most likely level) |

```bash
python -m evaluation.run_experiments --runs 5     # writes results/experiments.{json,md}
```

| Component | Metrics |
|---|---|
| RAG | Recall@K, Precision@K, MRR. A chunk is relevant when its character range overlaps a CUAD span. |
| Choice | Accuracy, precision, recall, F1 (`PRESENT` = positive), confusion matrix |
| Score | Exact and ±1 level agreement, absolute error, probability mass on the CUAD level, full distribution |
| Report | Citation accuracy, completeness, groundedness (judged by a Decisions API predicate, so a model judges it) |
| Consistency | Label flip rate and level standard deviation across repeated runs |

**Sample size caveat.** One contract yields 5 Choice labels and 1 Score label, so single-contract numbers are illustrative only. For meaningful metrics, prepare more contracts and evaluate all of them:

```bash
python scripts/prepare_data.py --archive /tmp/CUAD_v1.zip --sample 25 --seed 42
python -m evaluation.run_experiments --runs 1 --all-prepared --output experiments_26
```

## Decisions API, in brief

```python
client.decisions.create(
    model="gpt-6-luna",
    input=evidence,
    questions=[
        {"type": "choice", "name": "insurance", "instructions": "...",
         "choices": [{"value": "PRESENT", "description": "..."}, {"value": "ABSENT", "description": "..."}]},
        {"type": "score", "name": "clause_coverage", "instructions": "...",
         "levels": [{"label": "Very Low", "description": "..."}, ...]},
    ],
)
```

- A choice answer returns `choice`, the per-option `probabilities` and `confidence`.
- A score answer returns `score`, which is the probability-weighted mean of the level indices and can fall between levels. It also returns the per-level `probabilities`.
- A refused question returns `type: "refusal"`. ContractIQ shows a refusal as **NEEDS REVIEW**, and does the same for any choice whose confidence is below `REVIEW_THRESHOLD`.

## Data licence

CUAD v1 © The Atticus Project, released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
