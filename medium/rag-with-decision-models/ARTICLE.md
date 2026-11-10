# Beyond RAG: Building an Intelligent Contract Review Agent with OpenAI's Decision Models

*A hands-on tutorial using hybrid retrieval, Choice models, Score models, and the Responses API*

Retrieval-augmented generation (RAG) is a useful starting point for document intelligence. It lets an application find relevant passages and ask a language model to explain them. But many business workflows need more than a fluent explanation. They need a repeatable decision, a confidence signal, an audit trail, and a way to compare the result with a known label.

Contract review is a good example. A reviewer may ask:

- Does the agreement contain a governing-law clause?
- Is there a limitation or cap on liability?
- Does either party have termination-for-convenience rights?
- How completely does the agreement cover a selected set of provisions?

RAG can retrieve the likely clauses and generate an answer. It does not, by itself, define what “present” means, expose a probability distribution over alternatives, or provide an ordinal coverage score.

This tutorial builds **ContractIQ**, a small contract-review agent that combines:

1. **RAG** to retrieve evidence from a contract.
2. A **Choice decision model** to classify each clause as `PRESENT` or `ABSENT`.
3. A **Score decision model** to assess overall coverage on an ordered five-level rubric.
4. The **Responses API** to turn the evidence and decisions into a cited review report.

The complete implementation is in the repository’s [`medium/rag-with-decision-models`](.) folder. The worked example uses the LIMEENERGYCO Distributor Agreement from CUAD v1.

> **Important:** This tutorial measures clause coverage, not legal risk. CUAD provides expert-labelled clause spans. It does not say whether a clause is favourable, enforceable, or safe.

## 1. Why RAG alone is not enough

A conventional RAG flow looks like this:

```text
question → retrieve passages → generate answer
```

For an open-ended question, that may be exactly what we want. For a review workflow, however, the application often needs a structured output:

```text
question → retrieve evidence → make a decision → explain the decision
```

Consider the question “Does this contract contain an insurance clause?” A generated answer might say “Yes, the agreement requires product-liability insurance.” That is useful, but a production workflow may also need:

- a stable label that can be evaluated;
- probabilities for `PRESENT` and `ABSENT`;
- a confidence threshold that routes uncertain cases to a human;
- the exact evidence chunks supporting the label;
- a report that does not silently change the decision.

This is the role of Decision Models in this example. They are not a replacement for retrieval. They are a structured decision layer over retrieved evidence.

## 2. Choice models, Score models, and the Responses API

### Choice models: one option from a defined set

A Choice question selects one value from a finite list. ContractIQ uses:

```text
PRESENT
ABSENT
```

The question is defined with a category-specific description. For example, “Insurance” means a requirement that one party maintain insurance for the benefit of the counterparty. A heading or an incidental mention of insurance should not automatically count.

A Choice answer contains the selected value, per-choice probabilities, and confidence. The application marks a result as **NEEDS REVIEW** when the model refuses the question or its confidence falls below `REVIEW_THRESHOLD`.

### Score models: an ordered assessment

A Score question evaluates evidence against ordered levels. ContractIQ defines:

| Level | Meaning |
|---:|---|
| 0 | Very Low: 0 or 1 categories covered |
| 1 | Low: exactly 2 categories covered |
| 2 | Moderate: exactly 3 categories covered |
| 3 | High: exactly 4 categories covered |
| 4 | Very High: all 5 categories covered |

The model returns a probability distribution over the levels and a probability-weighted continuous score. The application also keeps the most likely level, or argmax, for comparison with the CUAD-derived ground truth.

The Score question is intentionally independent of the Choice questions. That gives us a useful diagnostic: the clause-by-clause decisions and the holistic coverage assessment can disagree, rather than hiding disagreement behind a forced calculation.

### Responses API: explain, cite, and format

The Responses API has a different responsibility. It receives the retrieved evidence and, when available, the structured decisions. It produces a typed `ContractReviewReport` containing:

- one finding per category;
- cited chunk IDs;
- a short evidence quote;
- an explanation;
- a coverage summary;
- recommended follow-up actions.

The design principle is simple:

> **RAG provides evidence. Decision Models decide. The Responses API explains.**

## 3. The ContractIQ architecture

The pipeline is:

```text
CUAD text/PDF
    ↓
section-aware chunking
    ↓
FAISS embeddings + BM25
    ↓
Reciprocal Rank Fusion
    ↓
top-k evidence per category
    ├── Choice model: five PRESENT/ABSENT questions
    ├── Score model: one five-level coverage question
    └── Responses API: cited ContractReviewReport
    ↓
evaluation against CUAD spans
```

The repository keeps the responsibilities separate:

| Component | Responsibility |
|---|---|
| Ingestion | Load CUAD text and the optional PDF |
| Chunking | Preserve section context and character offsets |
| Hybrid index | Combine dense and lexical retrieval |
| Retrieval agent | Return evidence for each review category |
| Choice agent | Classify individual categories |
| Score agent | Assess overall coverage |
| Response agent | Produce the final report |
| Evaluation | Compare retrieval and decisions with CUAD |

The review categories are:

1. Governing Law
2. Cap on Liability
3. Insurance
4. Anti-Assignment
5. Termination for Convenience

## 4. Preparing CUAD ground truth

CUAD v1 contains commercial contracts with expert-annotated question-answer spans. The preparation script extracts the selected contract, writes its text and PDF, and converts the annotations into a compact ground-truth JSON file.

From the repository root:

```bash
cd medium/rag-with-decision-models
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Download the archive from the official CUAD release and prepare the worked example:

```bash
curl -L -o /tmp/CUAD_v1.zip \
  "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"
python scripts/prepare_data.py --archive /tmp/CUAD_v1.zip
```

`scripts/prepare_data.py` treats a non-empty CUAD answer as `PRESENT` and an empty answer as `ABSENT`. It preserves the annotated text, start offset, and end offset. It also cross-checks the labels against `master_clauses.csv`.

For LIMEENERGYCO, the derived labels are:

| Category | CUAD label |
|---|---|
| Governing Law | PRESENT |
| Cap on Liability | ABSENT |
| Insurance | PRESENT |
| Anti-Assignment | PRESENT |
| Termination for Convenience | ABSENT |

That is 3 of 5 categories, mapped to level 2, **Moderate**. This is a coverage label created by the tutorial. It is not a label supplied by CUAD.

The generated JSON has the following shape:

```json
{
  "contract_id": "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT",
  "clauses": {
    "governing_law": {
      "present": true,
      "spans": [
        {"text": "This Agreement is to be construed ...", "start": 52061, "end": 52151}
      ]
    },
    "cap_on_liability": {"present": false, "spans": []}
  },
  "coverage_count": 3,
  "coverage_level": 2,
  "coverage_label": "Moderate"
}
```

## 5. Building a retrieval pipeline that preserves evidence

### Section-aware chunking

Naively splitting every N characters can separate a clause from its heading or split a provision at an unhelpful boundary. ContractIQ first detects numbered headings, article/section headings, and short all-caps headings. Long sections are then divided into windows of at most 1,500 characters, with paragraph-aware boundaries and overlap where needed.

Each chunk retains:

```python
@dataclass
class Chunk:
    chunk_id: str
    contract_id: str
    section_number: str
    section_title: str
    char_start: int
    char_end: int
    text: str
    page: int | None = None
```

The character offsets matter during evaluation: a retrieved chunk is relevant when its range overlaps an expert-annotated CUAD span.

### Dense plus sparse retrieval

The index combines two complementary signals:

- **FAISS** with normalized `all-MiniLM-L6-v2` embeddings for semantic similarity.
- **BM25** for exact contractual terms such as “assign,” “governed by,” and “additional insured.”

The results are fused with Reciprocal Rank Fusion:

```python
fused = {
    i: 1 / (RRF_K + dense_rank[i])
       + 1 / (RRF_K + sparse_rank[i])
    for i in range(len(chunks))
}
```

For each category, the retriever builds a query from the category name, definition, keywords, and trigger terms. It returns the top five chunks and formats them under an explicit heading:

```text
=== EVIDENCE FOR [Insurance] ===
[chunk_012 | § 12 Insurance, p. 8]
...
```

That heading is important. Each Choice question instructs the model to consider only the evidence under its corresponding category.

## 6. Implementing Choice decisions

The Choice agent constructs one question per category:

```python
{
    "type": "choice",
    "name": "insurance",
    "instructions": (
        "Consider only the evidence under the heading [Insurance]. "
        "Does the contract contain a clause that matches this definition?"
    ),
    "choices": [
        {
            "value": "PRESENT",
            "description": "The evidence contains a clause satisfying the definition."
        },
        {
            "value": "ABSENT",
            "description": "None of the evidence satisfies the definition."
        }
    ]
}
```

All five questions are sent in one Decisions API call:

```python
result = client.decisions.create(
    model=DECISIONS_MODEL,
    input=evidence_block(retrievals),
    questions=[choice_question(key) for key in retrievals],
)
```

The parser keeps the label, probabilities, and confidence. It does not convert an uncertain answer into a confident binary result. Instead, the UI exposes low-confidence choices as `NEEDS REVIEW`.

This is a small but important workflow rule: a classification model can produce a label for downstream metrics while the product can still show the uncertainty to a human reviewer.

## 7. Implementing Score decisions

The Score agent sends one question with the five ordered levels:

```python
{
    "type": "score",
    "name": "clause_coverage",
    "instructions": (
        "How comprehensively does this agreement cover the five contract "
        "review categories? Judge substantive clauses in the evidence."
    ),
    "levels": COVERAGE_LEVELS
}
```

The instructions explicitly say not to count retrieved passages. A contract should not receive a higher coverage score merely because retrieval returned more text.

The returned score has two useful interpretations:

1. **Continuous score:** the probability-weighted mean on the 0–4 scale.
2. **Most likely level:** the level with the largest probability.

For example:

```json
{
  "score": 2.2,
  "probabilities": [
    {"value": 1, "probability": 0.10},
    {"value": 2, "probability": 0.60},
    {"value": 3, "probability": 0.30}
  ]
}
```

The continuous score communicates uncertainty. The argmax level is convenient for comparison with the integer ground-truth level.

## 8. Integrating the Responses API

The final report receives the original request, category definitions, coverage rubric, evidence, and decision outputs. The system prompt requires the model to cite chunk IDs and not invent clause text.

The report schema is deliberately narrow:

```python
class ContractReviewReport(BaseModel):
    findings: list[CategoryFinding]
    coverage: Coverage
    assessment: str
    recommended_follow_up: list[str]
```

After parsing, ContractIQ applies two safeguards:

- citations are dropped if their chunk ID was not present in retrieved evidence;
- Choice and Score outputs are pinned into the report instead of allowing the prose model to silently replace them.

In Experiment 3, the report’s coverage source is therefore `score_model`. In Experiment 2 it is derived from the number of `PRESENT` Choice labels. In Experiment 1, the Responses API supplies both the labels and coverage level.

This post-processing step is what makes the architecture more than “ask a model to return JSON.” The generative model explains the decisions, but the application owns the decision semantics.

## 9. Comparing three architectures

ContractIQ runs the same retrieval and report flow through three configurations:

| Experiment | Architecture | Clause labels | Coverage |
|---:|---|---|---|
| 1 | RAG + Responses | Responses API | Responses API |
| 2 | RAG + Choice + Responses | Choice model | Count of `PRESENT` labels |
| 3 | RAG + Choice + Score + Responses | Choice model | Score model |

This comparison isolates the value of the structured decision layers:

- **Experiment 1** is the simplest baseline.
- **Experiment 2** tests whether explicit binary decisions improve classification consistency.
- **Experiment 3** tests whether an independent ordered assessment adds information beyond counting labels.

Run the offline tests first:

```bash
pytest
```

Then run repeated live experiments:

```bash
python -m evaluation.run_experiments --runs 5
```

To reduce the risk of overinterpreting one contract, prepare a sample of additional contracts:

```bash
python scripts/prepare_data.py \
  --archive /tmp/CUAD_v1.zip \
  --sample 25 \
  --seed 42
python -m evaluation.run_experiments \
  --runs 1 \
  --all-prepared \
  --output experiments_26
```

### Evaluation metrics

Each component is measured separately against CUAD: retrieval, the clause decisions, the coverage level, the report and run-to-run consistency. The [Evaluation](#evaluation-what-we-measured-and-what-we-found) section near the end of this article explains each metric in plain terms and gives the numbers from the live runs.

## 10. A small Streamlit interface

The included UI has three tabs:

- **Review:** ask questions and view the cited report;
- **Decisions:** inspect Choice probabilities and the Score distribution;
- **Evaluation:** compare predictions with CUAD-derived labels.

Start it with:

```bash
streamlit run frontend/app.py
```

The sidebar lets you switch between the three architectures. This makes the central comparison tangible: the same contract, the same retrieval layer, and different decision layers.

For a question such as “Which law governs this agreement?”, the application retrieves relevant chunks, recognizes the governing-law category, runs a Choice decision, and then asks the Responses API for a concise answer with citations. The UI displays the decision separately from the explanation.

An optional FastAPI backend is also available:

```bash
uvicorn backend.main:app --reload
API_URL=http://localhost:8000 streamlit run frontend/app.py
```

## 11. What this architecture teaches us

### Retrieval quality still matters

Decision Models cannot recover evidence that retrieval never supplies. Section-aware chunks, hybrid retrieval, and category-specific queries are not implementation details; they are part of the decision system’s reliability.

### Structured decisions improve observability

`PRESENT`/`ABSENT`, probabilities, confidence, and a defined rubric are easier to test and monitor than free-form prose. They also create clear points for escalation.

### Score is not a risk rating

The five-level score answers “How many of these selected categories are substantively covered?” It does not answer “Is this contract good?” A liability cap may be present but commercially unacceptable. That requires a different rubric, different labels, and likely human review.

### The application must own business rules

The model can estimate a decision, but the application decides what to do with it:

- which confidence threshold triggers review;
- which citations are valid;
- how coverage levels map to labels;
- whether a refusal is displayed as `NEEDS REVIEW`;
- which decision source is authoritative in the final report.

### Explanations should follow decisions

The Responses API is valuable because it can make the result understandable. It should not be allowed to overwrite a structured decision merely because its prose sounds more plausible.

## 12. Next steps

The same architecture can be extended in several directions:

- compare two versions of a contract;
- add a risk-specific rubric with separately labelled training or evaluation data;
- support multi-contract retrieval;
- add human approval for low-confidence decisions;
- store decision distributions for audit and regression testing;
- recommend alternative clauses only after defining a separate, explicit policy.

The broader lesson is that RAG is a foundation, not a complete workflow. When an application needs consistent decisions, uncertainty, evaluation, and explanations, retrieval and generation should be joined by an explicit decision layer.

## Evaluation: what we measured and what we found

A contract reviewer can fail in several places: it can look at the wrong passage, label a clause wrongly, rate the contract wrongly, or write a report that the evidence doesn't support. Each of these is measured separately, so a failure can be traced to the step that caused it.

### The answer key

CUAD is a public dataset in which lawyers highlighted the clauses in 510 real contracts. For our contract, the LIMEENERGYCO distributor agreement, their highlights give this answer key:

| Clause | CUAD answer | What the contract says |
|---|---|---|
| Governing Law | Present | “This Agreement is to be construed according to the laws of the State of Illinois.” |
| Cap on Liability | Absent | No sentence limits how much either party can be made to pay. |
| Insurance | Present | “Company will carry a reasonable amount of product liability insurance … and will name the Distributor as an additional insured.” |
| Anti-Assignment | Present | “No assignment of this Agreement … shall be made by the Distributor … without the prior written consent of the Company.” |
| Termination for Convenience | Absent | Termination is only allowed for a cause, such as bankruptcy or breach. |

Three of the five clauses are present, so the correct coverage level is **2 (Moderate)**.

Each architecture reviewed the contract 5 times with live API calls on 10 November 2026. That gives 25 clause answers (5 clauses × 5 runs) and 5 coverage ratings per architecture.

### 1. Retrieval: did the search find the right passage?

Every later step depends on the evidence it is given, so we first check that the search put the lawyer-highlighted text in front of the models. A retrieved chunk counts as correct if its character range overlaps the highlighted text. Only the three present clauses can be scored this way; an absent clause has no correct passage to find.

| Metric | Plain meaning | Result |
|---|---|---|
| Recall@1 | The correct passage was the top result | 1.00 (3 of 3 clauses) |
| Recall@5 | The correct passage was somewhere in the top 5 | 1.00 (3 of 3) |
| MRR | Average of 1 ÷ rank of the first correct passage | 1.00 |
| Precision@5 | Share of the 5 retrieved passages that contain the highlighted text | 0.27 |

Retrieval is identical across the three architectures, because they share it. The low Precision@5 is expected and is not a failure: each clause sits in one place, so at most one or two of the five passages can contain it. The other passages are related context the models must learn to ignore, and that is exactly what the decision layer is for.

### 2. Clause decisions: was each clause labelled correctly?

This is the core question a reviewer asks: is the clause there or not?

| | 1 · RAG + Responses | 2 · + Choice | 3 · + Choice + Score |
|---|---|---|---|
| Correct answers (out of 25) | 21 | 25 | 25 |
| Accuracy | 0.84 | 1.00 | 1.00 |
| Precision: when it said “present”, was it right? | 0.79 (15 of 19) | 1.00 | 1.00 |
| Recall: did it find every present clause? | 1.00 (15 of 15) | 1.00 | 1.00 |
| F1 (balance of precision and recall) | 0.88 | 1.00 | 1.00 |
| False “present” answers | 4 | 0 | 0 |

Architecture 1 never missed a clause, but it claimed one that isn't there in 4 of 5 runs: Termination for Convenience. The trap is in §4.4: *“If Company terminates the Agreement without cause … it shall repurchase from Distributor any unopened Product.”* That sentence describes what happens after such a termination; it doesn't give anyone the right to terminate without cause. Reading the words “terminates … without cause”, the report model concluded the clause was present.

The Choice model, asked one narrow question with the category definition, gave this clause a 0% probability of being present in all 10 of its runs. Its lowest confidence on any clause was 0.90 (Cap on Liability, correctly absent). That is above the 0.7 review threshold, so no answer was flagged for human review.

### 3. Coverage level: was the overall rating right?

The correct level is 2 (Moderate).

| | 1 · RAG + Responses | 2 · + Choice | 3 · + Choice + Score |
|---|---|---|---|
| Where the level comes from | Report model | Count of “present” answers | Score model |
| Levels in the 5 runs | 3, 3, 2, 3, 3 | 2, 2, 2, 2, 2 | 2, 2, 2, 2, 2 |
| Exact match | 1 of 5 runs | 5 of 5 | 5 of 5 |
| Within one level | 5 of 5 | 5 of 5 | 5 of 5 |
| Mean absolute error (levels) | 0.8 | 0 | 0 |

Architecture 1's wrong rating is a direct consequence of its wrong clause answer: one false “present” turns 3 of 5 into 4 of 5, and Moderate becomes High.

The Score model in architecture 3 gives more than a single level. It returns a probability for every level: 69% Moderate, 26% High, 5% Low, giving a weighted score of 2.21 on the 0–4 scale. Most of its weight sits on the correct level, and the 26% on High shows how uncertain it was.

### 4. The report: is it supported by the evidence?

| | 1 · RAG + Responses | 2 · + Choice | 3 · + Choice + Score |
|---|---|---|---|
| Citation accuracy | 1.00 | 1.00 | 1.00 |
| Completeness | 1.00 | 1.00 | 1.00 |
| Groundedness (model-judged) | 0.93 | 0.96 | 0.99 |

- **Citation accuracy** asks: for the clauses CUAD marks present, does each cited passage contain the lawyer-highlighted text? Every report scored 1.00, with 3 citations each. The metric has a blind spot: it can't check a citation for a clause that is absent. Architecture 1's citation of §4.4 as evidence of termination for convenience is therefore not counted against it.
- **Completeness** asks whether the report explains all five clauses. Every report did.
- **Groundedness** is checked by another model. A Decisions API yes/no question asks, for each finding, “is every claim in this explanation supported by the cited text?”, and the score is the average probability of “yes”. Treat it as a diagnostic, not a measurement, for two reasons seen in these runs:
  - It checks whether the explanation matches the cited text, not whether the answer is right. Architecture 1 made its wrong termination-for-convenience claim in four runs. The judge scored two of them 0.95 and 0.98, because §4.4 really does contain the words “terminates the Agreement without cause”. It scored the other two 0.57 and 0.17. A judge that passes half of the wrong answers can't replace a ground truth.
  - It produced a false alarm: one architecture 2 report scored 0.24 on Anti-Assignment, although its quote appears word for word in the cited passage.

### 5. Consistency: does it give the same answer every time?

A reviewer that changes its answer between runs can't be trusted, even when it is sometimes right.

| | 1 · RAG + Responses | 2 · + Choice | 3 · + Choice + Score |
|---|---|---|---|
| Label flip rate | 0.04 | 0 | 0 |
| Standard deviation of the coverage level | 0.4 | 0 | 0 |

The label flip rate is the share of runs that disagree with the most common answer, averaged over the five clauses. Architecture 1's 0.04 comes from one clause: Termination for Convenience was labelled present in 4 runs and absent in 1. Architectures 2 and 3 gave identical labels and levels in every run, and the Decisions probabilities themselves were identical from run to run.

### Evaluation also tests your instructions

The evaluation caught a mistake in our setup, not just in the models. Our first definition of Cap on Liability said it included “an exclusion of certain damages”. CUAD's definition does not. With our wording, the Choice model correctly followed instructions and marked a damages exclusion for late deliveries as a liability cap, disagreeing with the lawyers. The Score model's independent rating (Moderate, while Choice implied High) flagged the conflict. Rewriting the definition in CUAD's terms fixed it. A decision model is only as good as the question you give it, and comparing against a ground truth is how you find out whether your question is right.

### What this evaluation does not show

- **One contract is not a benchmark.** These numbers show how the method behaves; they do not estimate accuracy on contracts in general. Run the multi-contract experiment in section 9 and report the sample size.
- **Five runs of the same input are not five independent tests.** They measure consistency, not accuracy on new material.
- **CUAD marks whether a clause is present, not whether it is good.** A present liability cap can still be commercially unacceptable.
- **Groundedness is judged by a model**, with the blind spots shown above.

Reproduce these numbers with:

```bash
python -m evaluation.run_experiments --runs 5 --no-judge   # the three architectures, live
python -m evaluation.run_experiments --judge-saved         # add groundedness to the saved reports
```

## Results: the three architectures side by side

All three architectures reviewed the same contract (the LIMEENERGYCO distributor agreement) five times each, using live API calls. Each answer was compared with CUAD, where lawyers have already marked which of the five clauses the contract contains: Governing Law, Insurance and Anti-Assignment are present; Cap on Liability and Termination for Convenience are not. That makes the correct coverage level 2 (Moderate).

| | 1 · RAG + Responses | 2 · RAG + Choice + Responses | 3 · RAG + Choice + Score + Responses |
|---|---|---|---|
| API calls per review | 1 | 2 | 3 |
| Latency per review (API time) | 4.4 s | 4.6 s | 5.3 s |
| Cost per review | $0.0067 | $0.0076 | $0.0084 |
| Clause answers matching CUAD (5 clauses × 5 runs) | 21 / 25 (84%) | 25 / 25 (100%) | 25 / 25 (100%) |
| Coverage level matching CUAD | 1 of 5 runs | 5 of 5 runs | 5 of 5 runs |
| Same answers on every run? | No | Yes | Yes |

**What went wrong in architecture 1.** Asked to label the clauses itself, the Responses model said the contract allows termination for convenience in 4 of the 5 runs. It doesn't: the contract only allows termination for a cause, such as bankruptcy or breach. Each wrong "present" also lifted the coverage level from Moderate to High. Architectures 2 and 3 gave the correct answer every time.

**Where the money and time go.** A Decisions API call costs about $0.0006 (roughly 6,000 input tokens at $0.10 per million, with no charge for output). The Responses call that writes the report costs about $0.0067 and takes about 4 seconds. Adding the Choice model raised the cost per review by about 12% and adding the Score model by about 25%. Each Decisions call took about a third of a second.

**Why keep the Score model when architecture 2 already scores 100%?** On this contract, architectures 2 and 3 produced identical answers. The Score model earns its place as an independent cross-check. In an earlier run, a badly worded Cap on Liability definition led the Choice model to mark it present. Choice then counted 4 of 5 clauses, while the Score model, which never sees the Choice labels, still rated coverage Moderate. That disagreement pointed straight to the faulty definition. Architecture 2 would have reported the wrong level with no warning.

**How to read these numbers.**

- This is one contract and five runs per architecture: enough to show the behaviour, not to claim general accuracy. Run the multi-contract experiment in section 9 before drawing wider conclusions.
- Costs use list prices of $0.10 per million input tokens for `gpt-6-luna` on the Decisions API, and $0.75 / $4.50 per million input / output tokens for `gpt-5.4-mini`. These come from third-party price listings in October 2026. Prompt-cache discounts and surcharges are ignored. Check OpenAI's pricing page before you rely on them.
- Latency is the time spent in API calls, measured from one machine. It includes network time and excludes local retrieval, which takes 0.1–0.3 s once the embedding model is loaded (the very first query also loads the model, which took about 6 s). The Choice and Score calls run one after the other; running them in parallel would remove most of architecture 3's extra latency.
- The model-judged groundedness check was run separately afterwards (`--judge-saved`), so the costs cover only what each architecture itself spends.

Reproduce the table with:

```bash
python -m evaluation.run_experiments --runs 5 --no-judge
```

The full per-run output is written to `results/experiments.json` and a summary table to `results/experiments.md`.

## Running example

The source code, tests, configuration, and evaluation scripts for this article are available in [`medium/rag-with-decision-models`](.). Start with its [README](./README.md), then inspect:

- [`agents/choice_decision.py`](./agents/choice_decision.py)
- [`agents/score_decision.py`](./agents/score_decision.py)
- [`agents/response_agent.py`](./agents/response_agent.py)
- [`ingestion/vector_index.py`](./ingestion/vector_index.py)
- [`evaluation/run_experiments.py`](./evaluation/run_experiments.py)

Use the repository’s current OpenAI SDK and Decisions API documentation when deploying the example, since preview model names and API availability can change.
