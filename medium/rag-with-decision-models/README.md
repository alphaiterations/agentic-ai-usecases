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
                               Responses API (gpt-5.4-mini) ─► ContractReviewReport (cited)
                                                            ▼
                         Finalise (code pins the decisions, drops citations not in the evidence)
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
| `cap_on_liability` | Cap On Liability | Whether liability is capped at a maximum amount, or claims must be brought within a time limit |
| `insurance` | Insurance | Whether one party must maintain insurance for the other |
| `anti_assignment` | Anti-Assignment | Whether assignment needs consent or notice |
| `termination_for_convenience` | Termination For Convenience | Whether a party can terminate without cause |

The definitions in `config/settings.py` follow CUAD's own category descriptions. Keep them that way: an earlier definition of Cap on Liability that also counted "an exclusion of certain damages" made the Choice model label a damages exclusion as a liability cap, disagreeing with the CUAD annotators.

### Ground truth (derived from CUAD, not hand-labelled)

`scripts/prepare_data.py` reads `CUAD_v1.json`. A non-empty annotated answer means `PRESENT` and an empty one means `ABSENT`. It also checks the result against `master_clauses.csv`. Coverage is the number of `PRESENT` categories, mapped to a level:

| Present count | 0–1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Level | 0 Very Low | 1 Low | 2 Moderate | 3 High | 4 Very High |

For LIMEENERGYCO: Governing Law, Insurance and Anti-Assignment are present, while Cap on Liability and Termination for Convenience are absent. That gives **3/5, level 2 (Moderate)**.

## Project layout

```
config/settings.py              categories, rubric, models, review threshold, API prices
scripts/prepare_data.py         CUAD_v1.zip → data/raw/*.txt|pdf, data/ground_truth/*.json
scripts/build_workflow_trace.py generates workflow.html (end-to-end trace of one review)
ingestion/                      loader, section-aware chunker, hybrid FAISS + BM25 index
agents/                         retrieval, choice_decision, score_decision, response_agent, pipeline
services/openai_client.py       Decisions API wrapper with retries (fails fast when quota is exhausted)
evaluation/                     rag / choice / score / report evaluators, run_experiments
backend/main.py                 FastAPI: /health, /review, /ask, /evaluation
frontend/app.py                 Streamlit: Review | Decisions | Evaluation
tests/                          pytest (offline, uses fake API clients)
data/ground_truth/              CUAD-derived labels (committed); data/raw and data/processed are gitignored
results/                        live experiment results and the recorded workflow trace
workflow.html                   browser view of one review, stage by stage
```

Refusals from the Decisions API are handled where the answers are parsed (`agents/choice_decision.py`, `agents/score_decision.py`): a refused question becomes **NEEDS REVIEW**.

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

The Decisions API is in public beta and only supports `gpt-6-luna`. It needs `openai>=3.26.0`.

Settings you may want to change (environment variables or `config/settings.py`):

| Setting | Default | Purpose |
|---|---|---|
| `RESPONSES_MODEL` | `gpt-5.4-mini` | Model that writes the report |
| `DECISIONS_MODEL` | `gpt-6-luna` | Model for the Choice and Score decisions |
| `REVIEW_THRESHOLD` | `0.7` | Choice answers below this confidence are flagged **NEEDS REVIEW** |
| `PRICES_PER_MILLION_TOKENS` (`settings.py` only) | $0.10 in (Decisions); $0.75 in / $4.50 out (Responses) | Used for the cost figures; third-party list prices from Oct 2026, so check OpenAI's pricing page |

## Run

```bash
pytest                                            # offline tests
streamlit run frontend/app.py                     # UI (runs the pipeline in-process)
uvicorn backend.main:app --reload                 # optional API
API_URL=http://localhost:8000 streamlit run frontend/app.py
```

With the API running:

```bash
curl -s localhost:8000/review -H 'content-type: application/json' -d '{"experiment": 3}' | jq .report.coverage
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Does this agreement contain a limitation of liability clause?"}' | jq .answer
```

## Workflow view

For a browser-only end-to-end trace, open [workflow.html](./workflow.html). It follows one review through eight stages (load, chunk, retrieve, Choice, Score, Responses, finalise, evaluate). Each stage shows its input, what the code does, its output, and what it hands to the next stage. A call ledger shows how many API calls each architecture makes: 1, 2 or 3 per review. It also shows that the Choice stage is a single request carrying five questions. The file makes no network requests.

The committed page was generated from a live run of architecture 3 and shows real API requests and responses, with measured tokens and latency. The raw responses are saved in `results/workflow_trace.json`. The page is built from the project code by `scripts/build_workflow_trace.py`:

```bash
python scripts/build_workflow_trace.py --live     # real API calls; saves results/workflow_trace.json
python scripts/build_workflow_trace.py --replay   # rebuild from the saved trace, no API calls
python scripts/build_workflow_trace.py            # no API key needed: illustrative responses, clearly labelled
```

`--replay` refuses to run if the retrieved evidence has changed since the trace was recorded (for example, after changing a category definition or the chunker); record a new trace with `--live` instead.

## Experiments

| # | Architecture | Where the clause labels come from | Where the coverage level comes from |
|---|---|---|---|
| 1 | RAG + Responses | Responses model (structured output) | Responses model |
| 2 | RAG + Choice + Responses | Choice model | Count of `PRESENT` labels |
| 3 | RAG + Choice + Score + Responses | Choice model | Score model (most likely level) |

```bash
python -m evaluation.run_experiments --runs 5                # all three architectures, live; writes results/experiments.{json,md}
python -m evaluation.run_experiments --runs 5 --no-judge     # skip the groundedness judge (one extra Decisions call per review)
python -m evaluation.run_experiments --judge-saved           # add groundedness to an already saved run, without re-running it
```

Each review records its number of API calls, API latency, tokens and cost, and the summary table includes them.

| Component | Metrics |
|---|---|
| RAG | Recall@K, Precision@K, MRR. A chunk is relevant when its character range overlaps a CUAD span. |
| Choice | Accuracy, precision, recall, F1 (`PRESENT` = positive), confusion matrix |
| Score | Exact and ±1 level agreement, absolute error, probability mass on the CUAD level, full distribution |
| Report | Citation accuracy, completeness, groundedness (judged by a Decisions API predicate, so a model judges it) |
| Consistency | Label flip rate and level standard deviation across repeated runs |

### Results on the LIMEENERGYCO contract

Live run, 10 November 2026: 5 reviews per architecture, `--no-judge`, with groundedness added afterwards using `--judge-saved` (full output in `results/experiments.json`).

| | 1 · RAG + Responses | 2 · RAG + Choice + Responses | 3 · RAG + Choice + Score + Responses |
|---|---|---|---|
| API calls per review | 1 | 2 | 3 |
| API latency per review | 4.4 s | 4.6 s | 5.3 s |
| Cost per review | $0.0067 | $0.0076 | $0.0084 |
| Clause answers matching CUAD (25) | 21 (84%) | 25 (100%) | 25 (100%) |
| Coverage level matching CUAD | 1 of 5 runs | 5 of 5 | 5 of 5 |
| Groundedness (model-judged) | 0.93 | 0.96 | 0.99 |
| Label flip rate across runs | 0.04 | 0 | 0 |

Retrieval is shared by all three: Recall@1, Recall@5 and MRR are 1.00, and Precision@5 is 0.27. Architecture 1's errors were all the same one: in 4 of 5 runs it labelled Termination for Convenience as present, misreading §4.4, which describes what happens *if* the company terminates without cause rather than granting that right.

**Sample size caveat.** One contract yields only 5 Choice labels and 1 Score label per review, so single-contract numbers are illustrative only. For meaningful metrics, prepare more contracts and evaluate all of them:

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
