"""Generates workflow.html: a stage-by-stage trace of one ContractIQ review, built from the real pipeline code.

    python scripts/build_workflow_trace.py            # illustrative API responses, everything else computed
    python scripts/build_workflow_trace.py --live     # records real Decisions + Responses API outputs

Everything except the raw API responses is produced by the project's own functions (chunking, retrieval,
evidence assembly, request payloads, parsing, finalisation, evaluation). In the default mode the three raw
API responses are illustrative and the page says so.
"""

import argparse
import hashlib
import html
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.choice_decision import choice_question, parse_choice  # noqa: E402
from agents.pipeline import DEFAULT_QUERY, EXPERIMENTS, match_category  # noqa: E402
from agents.response_agent import ContractReviewReport, _finalise, build_report_messages  # noqa: E402
from agents.retrieval_agent import Retrieval, category_query, evidence_block  # noqa: E402
from agents.score_decision import QUESTION_NAME, parse_score, score_question  # noqa: E402
from config.settings import (  # noqa: E402
    BASE_DIR,
    CATEGORIES,
    CATEGORY_BY_KEY,
    COVERAGE_DISCLAIMER,
    COVERAGE_LEVELS,
    DECISIONS_MODEL,
    DEFAULT_CONTRACT_ID,
    MAX_CHUNK_CHARS,
    RESPONSES_MODEL,
    RESULTS_DIR,
    REVIEW_THRESHOLD,
    RRF_K,
    TOP_K,
    coverage_level,
)
from evaluation.choice_evaluator import evaluate_choices  # noqa: E402
from evaluation.rag_evaluator import evaluate_retrieval, is_relevant  # noqa: E402
from evaluation.report_evaluator import citation_accuracy, completeness  # noqa: E402
from evaluation.score_evaluator import evaluate_score  # noqa: E402
from ingestion.loader import load_contract  # noqa: E402
from ingestion.vector_index import load_index  # noqa: E402

ILLUSTRATIVE_CHOICE = {
    "governing_law": ("PRESENT", 0.96),
    "cap_on_liability": ("ABSENT", 0.82),
    "insurance": ("PRESENT", 0.98),
    "anti_assignment": ("PRESENT", 0.94),
    "termination_for_convenience": ("ABSENT", 0.88),
}
ILLUSTRATIVE_SCORE = [0.03, 0.11, 0.64, 0.21, 0.01]
ILLUSTRATIVE_SCORE_CONFIDENCE = 0.81


def esc(value) -> str:
    return html.escape(str(value))


def tokens(chars: int) -> int:
    return round(chars / 4)


def dumps(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


# ── Data collection ──────────────────────────────────────────────────────────


def illustrative_choice_answers() -> list[dict]:
    answers = []
    for key, (label, p) in ILLUSTRATIVE_CHOICE.items():
        answers.append(
            {
                "type": "choice",
                "name": key,
                "choice": label,
                "confidence": p,
                "probabilities": [
                    {"value": "PRESENT", "probability": p if label == "PRESENT" else round(1 - p, 2)},
                    {"value": "ABSENT", "probability": p if label == "ABSENT" else round(1 - p, 2)},
                ],
            }
        )
    return answers


def illustrative_score_answer() -> dict:
    return {
        "type": "score",
        "name": QUESTION_NAME,
        "score": round(sum(i * p for i, p in enumerate(ILLUSTRATIVE_SCORE)), 2),
        "confidence": ILLUSTRATIVE_SCORE_CONFIDENCE,
        "probabilities": [
            {"value": i, "label": lvl["label"], "probability": p} for i, (lvl, p) in enumerate(zip(COVERAGE_LEVELS, ILLUSTRATIVE_SCORE))
        ],
    }


def best_sentence(text: str, category: dict) -> str:
    terms = [t.strip() for t in category["keywords"].split(",")] + category["triggers"]
    sentences = re.split(r"(?<=[.;])\s+", re.sub(r"\s+", " ", text))
    sentences = [s for s in sentences if len(s) >= 40] or sentences
    best = max(sentences, key=lambda s: sum(s.lower().count(t) for t in terms))
    return best[:240] + ("…" if len(best) > 240 else "")


def illustrative_report(retrievals, choices) -> ContractReviewReport:
    findings = []
    for cat in CATEGORIES:
        key = cat["key"]
        top = retrievals[key].chunks[0]
        present = choices[key].label == "PRESENT"
        findings.append(
            {
                "category_key": key,
                "status": choices[key].label,
                "cited_chunk_ids": [top.chunk_id] if present else [],
                "evidence_quote": best_sentence(top.text, cat) if present else "",
                "explanation": (
                    f"{top.ref} contains a clause matching the {cat['name']} definition."
                    if present
                    else f"None of the {len(retrievals[key].chunks)} retrieved passages satisfies the {cat['name']} definition."
                ),
            }
        )
    present = [CATEGORY_BY_KEY[f["category_key"]]["name"] for f in findings if f["status"] == "PRESENT"]
    absent = [CATEGORY_BY_KEY[f["category_key"]]["name"] for f in findings if f["status"] != "PRESENT"]
    count = len(present)
    return ContractReviewReport.model_validate(
        {
            "findings": findings,
            "coverage": {"present_count": count, "level": max(0, count - 1), "level_label": COVERAGE_LEVELS[max(0, count - 1)]["label"]},
            "assessment": f"The agreement covers {count} of the five selected categories ({', '.join(present)}). "
            f"No substantive clause was found for {' or '.join(absent)}.",
            "recommended_follow_up": [f"Confirm with the business owner whether the absence of a {a.lower()} clause is intended." for a in absent]
            + ["Validate each cited clause against the original PDF."],
        }
    )


TRACE_PATH = RESULTS_DIR / "workflow_trace.json"


def collect(mode: str) -> dict:
    """mode: "illustrative", "live" (call the APIs and save the trace) or "replay" (reuse the saved live trace)."""
    live = mode in ("live", "replay")
    contract = load_contract(DEFAULT_CONTRACT_ID)
    gt = contract.ground_truth
    index = load_index(DEFAULT_CONTRACT_ID)

    detailed, retrievals = {}, {}
    for cat in CATEGORIES:
        query = category_query(cat)
        hits = index.search_detailed(query, TOP_K)
        detailed[cat["key"]] = {"query": query, "hits": hits}
        retrievals[cat["key"]] = Retrieval(cat["key"], query, [h["chunk"] for h in hits], [h["rrf"] for h in hits])
    evidence = evidence_block(retrievals)

    choice_request = {"model": DECISIONS_MODEL, "input": evidence, "questions": [choice_question(c["key"]) for c in CATEGORIES]}
    score_request = {"model": DECISIONS_MODEL, "input": evidence, "questions": [score_question()]}

    usage, latency, recorded_at = {}, {}, None
    evidence_hash = hashlib.sha256(evidence.encode()).hexdigest()
    if mode == "replay":
        trace = json.loads(TRACE_PATH.read_text())
        if trace["evidence_sha256"] != evidence_hash:
            raise SystemExit("The evidence block changed since the trace was recorded. Re-run with --live.")
        choice_answers, score_answer = trace["choice_answers"], trace["score_answer"]
        usage, latency, recorded_at = trace["usage"], trace["latency"], trace["recorded_at"]
    elif mode == "live":
        from services.openai_client import get_client

        client = get_client()
        t = time.perf_counter()
        raw_choice = client.decisions.create(**choice_request).model_dump()
        latency["choice"] = time.perf_counter() - t
        t = time.perf_counter()
        raw_score = client.decisions.create(**score_request).model_dump()
        latency["score"] = time.perf_counter() - t
        usage["choice"], usage["score"] = raw_choice.get("usage"), raw_score.get("usage")
        choice_answers, score_answer = raw_choice["answers"], raw_score["answers"][0]
    else:
        choice_answers, score_answer = illustrative_choice_answers(), illustrative_score_answer()

    choices = {a.get("name") or q["name"]: parse_choice(q["name"], a) for q, a in zip(choice_request["questions"], choice_answers)}
    score = parse_score(score_answer)
    messages = build_report_messages(DEFAULT_QUERY, retrievals, choices, score)

    if mode == "replay":
        parsed = ContractReviewReport.model_validate(trace["parsed_report"])
    elif mode == "live":
        t = time.perf_counter()
        response = client.responses.parse(model=RESPONSES_MODEL, input=messages, text_format=ContractReviewReport)
        latency["responses"] = time.perf_counter() - t
        parsed = response.output_parsed
        usage["responses"] = response.usage.model_dump() if response.usage else None
        recorded_at = time.strftime("%Y-%m-%d %H:%M")
        TRACE_PATH.write_text(
            dumps(
                {
                    "recorded_at": recorded_at,
                    "contract_id": DEFAULT_CONTRACT_ID,
                    "models": {"decisions": DECISIONS_MODEL, "responses": RESPONSES_MODEL},
                    "evidence_sha256": evidence_hash,
                    "choice_answers": choice_answers,
                    "score_answer": score_answer,
                    "parsed_report": parsed.model_dump(),
                    "usage": usage,
                    "latency": latency,
                }
            )
        )
    else:
        parsed = illustrative_report(retrievals, choices)
    final = _finalise(parsed, retrievals, choices, score)

    chunks_by_id = {c.chunk_id: c for c in index.chunks}
    labels = {k: c.label or "ABSENT" for k, c in choices.items()}
    evaluation = {
        "rag": evaluate_retrieval(retrievals, gt),
        "choice": evaluate_choices(labels, gt),
        "score": evaluate_score(final["coverage"]["level"], gt["coverage_level"], score),
        "citations": citation_accuracy(final, chunks_by_id, gt),
        "completeness": completeness(final),
    }

    return {
        "live": live,
        "contract": contract,
        "gt": gt,
        "chunks": index.chunks,
        "detailed": detailed,
        "retrievals": retrievals,
        "evidence": evidence,
        "choice_request": choice_request,
        "choice_answers": choice_answers,
        "choices": choices,
        "score_request": score_request,
        "score_answer": score_answer,
        "score": score,
        "messages": messages,
        "messages_arch1": build_report_messages(DEFAULT_QUERY, retrievals),
        "messages_arch2": build_report_messages(DEFAULT_QUERY, retrievals, choices),
        "parsed": parsed.model_dump(),
        "final": final,
        "evaluation": evaluation,
        "usage": usage,
        "latency": latency,
        "recorded_at": recorded_at,
    }


# ── HTML helpers ─────────────────────────────────────────────────────────────


def pre(text: str, cls: str = "") -> str:
    return f'<pre class="{cls}">{esc(text)}</pre>'


def details(summary: str, body: str, open_: bool = False) -> str:
    return f'<details{" open" if open_ else ""}><summary>{summary}</summary><div class="details-body">{body}</div></details>'


def table(headers: list[str], rows: list[list], cls: str = "") -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def call_stats(d: dict, key: str) -> str:
    """Measured usage and latency for one API call, or "" when the page uses illustrative responses."""
    usage = (d["usage"] or {}).get(key) or {}
    latency = (d["latency"] or {}).get(key)
    parts = []
    if usage.get("input_tokens") is not None:
        parts.append(f"{usage['input_tokens']:,} input tokens")
    if usage.get("output_tokens"):
        parts.append(f"{usage['output_tokens']:,} output tokens")
    if latency is not None:
        parts.append(f"{latency:.1f} s")
    return " · ".join(parts)


def measured(d: dict, key: str) -> str:
    stats = call_stats(d, key)
    return f'<br><small class="small">Measured: {esc(stats)}</small>' if stats else ""


def badge(text: str, kind: str) -> str:
    return f'<span class="badge {kind}">{esc(text)}</span>'


def label_badge(label: str) -> str:
    return badge(label, "present" if label == "PRESENT" else "absent" if label == "ABSENT" else "review")


def code(path: str) -> str:
    return f"<code>{esc(path)}</code>"


def stage(num: str, sid: str, title: str, kind: str, where: str, lede: str, io: tuple[str, str, str], body: str, handoff: str) -> str:
    inp, op, out = io
    kind_badge = badge("Local · no API call", "local") if kind == "local" else badge(kind, "api")
    return f"""
<section class="stage" id="{sid}">
  <div class="stage-head"><span class="num">{num}</span><h2>{title}</h2>{kind_badge}</div>
  <p class="where">{where}</p>
  <p class="lede">{lede}</p>
  <div class="io">
    <div class="io-col"><h4>Input</h4>{inp}</div>
    <div class="io-col op"><h4>What happens</h4>{op}</div>
    <div class="io-col"><h4>Output</h4>{out}</div>
  </div>
  {body}
  <div class="handoff"><span>Handed to next stage</span>{handoff}</div>
</section>"""


def highlighted_contract(text: str, gt: dict) -> str:
    spans = sorted(
        ((s["start"], s["end"], CATEGORY_BY_KEY[k]["name"]) for k, c in gt["clauses"].items() for s in c["spans"]),
        key=lambda s: s[0],
    )
    out, cursor = [], 0
    for start, end, name in spans:
        if start < cursor:
            continue
        out.append(esc(text[cursor:start]))
        out.append(f'<mark title="CUAD span: {esc(name)}"><b class="mark-tag">{esc(name)}</b>{esc(text[start:end])}</mark>')
        cursor = end
    out.append(esc(text[cursor:]))
    return f'<pre class="doc">{"".join(out)}</pre>'


# ── Page sections ────────────────────────────────────────────────────────────


def call_ledger(d: dict) -> str:
    ev_chars = len(d["evidence"])
    resp_chars = sum(len(m["content"]) for m in d["messages"])
    calls = {
        "choice": ("Decisions API", "POST /v1/decisions", DECISIONS_MODEL, "5 choice questions (one per category)", "5 answers + probabilities", ev_chars),
        "score": ("Decisions API", "POST /v1/decisions", DECISIONS_MODEL, "1 score question (5 levels)", "score + 5-level distribution", ev_chars),
        "responses": ("Responses API", "POST /v1/responses", RESPONSES_MODEL, "system + user message, JSON schema", "ContractReviewReport", resp_chars),
    }
    paths = {
        "1": ["responses"],
        "2": ["choice", "responses"],
        "3": ["choice", "score", "responses"],
    }
    tabs = "".join(
        f'<button class="arch-tab{" active" if a == "3" else ""}" data-arch="{a}">Architecture {a} · {esc(EXPERIMENTS[int(a)])}</button>' for a in paths
    )
    panels = []
    for arch, seq in paths.items():
        rows = []
        for n, key in enumerate(seq, 1):
            api, endpoint, model, sends, gets, chars = calls[key]
            rows.append([f"<b>#{n}</b>", esc(api), code(endpoint), code(model), esc(sends), esc(gets), f"~{tokens(chars):,}", esc(call_stats(d, key)) or "—"])
        note = {
            "1": "No Decisions API call. The Responses model labels each category and picks the coverage level itself.",
            "2": "The Choice call labels all five categories at once. Coverage is computed locally from the number of PRESENT labels.",
            "3": "Choice and Score are independent calls over the same evidence. The Score model never sees the Choice answers.",
        }[arch]
        panels.append(
            f'<div class="arch-panel" data-arch="{arch}"{" hidden" if arch != "3" else ""}>'
            f'<p class="calls-total"><b>{len(seq)}</b> API call{"s" if len(seq) > 1 else ""} per review. {note}</p>'
            + table(["Call", "API", "Endpoint", "Model", "Sends", "Returns", "Input tokens (est.)", "Measured (architecture 3 run)"], rows)
            + "</div>"
        )

    runs = 5
    per_review = {a: len(s) for a, s in paths.items()}
    total = sum(per_review.values()) * runs + 3 * runs
    experiment_rows = [
        [f"Architecture {a}", f"{per_review[a]} × {runs} runs", f"{per_review[a] * runs}"] for a in paths
    ] + [["Groundedness judge (evaluation only)", f"1 × {runs} runs × 3 architectures", f"{3 * runs}"], ["<b>Total</b>", "", f"<b>{total}</b>"]]

    q = "Does this agreement contain a limitation of liability clause?"
    return f"""
<section class="card" id="calls">
  <h2>How many API calls happen?</h2>
  <p>Retrieval, chunking, parsing and evaluation all run locally. Only the stages below go over the network. The number of calls depends on the architecture you run, and it is <b>per review</b>: every review of the contract makes these calls again.</p>
  <div class="arch-tabs" role="tablist">{tabs}</div>
  {''.join(panels)}

  <div class="explainer">
    <h3>Why the Choice stage is one call, not five</h3>
    <div class="fan">
      <div class="fan-col">
        <div class="fan-box req">1 request<br><small>{code('client.decisions.create(...)')}</small></div>
        <div class="fan-box ev"><b>input</b> = one evidence block<br><small>5 headings × {TOP_K} chunks · {ev_chars:,} chars</small></div>
      </div>
      <div class="fan-arrow">→</div>
      <div class="fan-col">
        {''.join(f'<div class="fan-q"><b>question</b> {code(c["key"])}<br><small>“Consider only the evidence under [{esc(c["name"])}]”</small></div>' for c in CATEGORIES)}
      </div>
      <div class="fan-arrow">→</div>
      <div class="fan-col">
        {''.join(f'<div class="fan-a">answer {code(c["key"])} → PRESENT / ABSENT</div>' for c in CATEGORIES)}
      </div>
    </div>
    <p>The Decisions API accepts up to 400 questions in one request and answers them in order, so ContractIQ sends all five categories together. The trade-off: each question sees the evidence for <i>all</i> categories, and the instructions point it at its own heading. Sending five separate calls would isolate the evidence but cost five round trips.</p>
  </div>

  <div class="grid2">
    <div>
      <h3>Chat questions ({code('POST /ask')})</h3>
      <p>Example: <i>“{esc(q)}”</i> matches category {code(match_category(q) or 'none')}.</p>
      {table(["Call", "What", "Why"], [["#1", "Decisions API · 1 choice question", "Only when the question mentions one of the five categories"], ["#2", "Responses API · free-text answer", "Always; it quotes and cites the retrieved chunks"]])}
      <p class="small">A question that matches no category, such as “What is the price of products?”, makes only the Responses call.</p>
    </div>
    <div>
      <h3>Experiment runner ({code('--runs 5')})</h3>
      {table(["What", "Calls", "Total"], experiment_rows)}
      <p class="small">Add {code('--no-judge')} to skip the groundedness calls.</p>
    </div>
  </div>
</section>"""


def flow_diagram() -> str:
    nodes = [
        ("s1", "1", "Load", "CUAD text + expert spans", "local", ""),
        ("s2", "2", "Chunk", "Section-aware windows", "local", ""),
        ("s3", "3", "Retrieve", "5 hybrid searches", "local", ""),
        ("s4", "4", "Choice", "5 questions, 1 request", "api", "arch-2 arch-3"),
        ("s5", "5", "Score", "1 question, 1 request", "api", "arch-3"),
        ("s6", "6", "Responses", "Cited JSON report", "api", "arch-1 arch-2 arch-3"),
        ("s7", "7", "Finalise", "Pin decisions, check citations", "local", ""),
        ("s8", "8", "Evaluate", "Compare with CUAD", "local", ""),
    ]
    out = []
    for i, (sid, num, title, sub, kind, arch) in enumerate(nodes):
        tag = "API call" if kind == "api" else "local"
        out.append(
            f'<a class="node {kind} {arch}" href="#{sid}"><span class="node-num">{num}</span><b>{title}</b><small>{sub}</small><em>{tag}</em></a>'
        )
    return f'<nav class="flow" aria-label="Pipeline stages">{"".join(out)}</nav>'


def build_html(d: dict) -> str:
    gt, chunks, contract = d["gt"], d["chunks"], d["contract"]
    ev = d["evaluation"]
    choices, score, final = d["choices"], d["score"], d["final"]
    evidence = d["evidence"]
    live = d["live"]

    span_chunks: dict[str, list[str]] = {}
    for c in chunks:
        for k, clause in gt["clauses"].items():
            if is_relevant(c, clause["spans"]):
                span_chunks.setdefault(c.chunk_id, []).append(CATEGORY_BY_KEY[k]["name"])

    provenance = (
        f"<b>Live run recorded {esc(d['recorded_at'])}.</b> Every API request and response on this page is real "
        f"({esc(DECISIONS_MODEL)} for Choice and Score, {esc(RESPONSES_MODEL)} for the report), saved in {code('results/workflow_trace.json')}. "
        "This is one run of architecture 3 on one contract, so the evaluation numbers show the method rather than a benchmark. "
        f"Rebuild without new API calls using {code('--replay')}; record a fresh run with {code('--live')}."
        if live
        else "<b>What is real and what is illustrative.</b> The contract, CUAD annotations, chunks, retrieval ranks, evidence block "
        "and every API <i>request</i> payload are produced by the project code. The three raw API <i>responses</i> "
        f"(stages 4, 5 and 6) are illustrative, marked {badge('illustrative', 'illus')}. Every step after them "
        "(parsing, finalising, evaluation) runs the real code on those responses. "
        f"Regenerate with {code('python scripts/build_workflow_trace.py --live')} to record real outputs."
    )
    illus = "" if live else badge("illustrative", "illus")

    choice_count = sum(c.label == "PRESENT" for c in choices.values())
    choice_level = coverage_level(choice_count)
    disagreement = ""
    if score.argmax_level is not None and score.argmax_level != choice_level:
        disagreement = (
            '<div class="notice"><b>Choice and Score disagree in this run.</b> '
            f"The Choice model labels {choice_count} categories PRESENT, which maps to level {choice_level} "
            f"({esc(COVERAGE_LEVELS[choice_level]['label'])}). The Score model, which never sees those labels, puts its highest "
            f"probability on level {score.argmax_level} ({esc(COVERAGE_LEVELS[score.argmax_level]['label'])}). "
            f"Architecture 3 takes the level from Score and the count from Choice, so the report shows "
            f"{choice_count}/5 present at level {score.argmax_level}. A disagreement like this tells a reviewer to check the borderline category.</div>"
        )

    # Stage 1 ─ Load
    gt_rows = [
        [esc(CATEGORY_BY_KEY[k]["name"]), label_badge("PRESENT" if c["present"] else "ABSENT"), str(len(c["spans"])),
         esc(re.sub(r"\s+", " ", c["spans"][0]["text"])[:140]) + ("…" if c["spans"] and len(c["spans"][0]["text"]) > 140 else "") if c["spans"] else "—"]
        for k, c in gt["clauses"].items()
    ]
    s1 = stage(
        "1", "s1", "Load the contract and its ground truth", "local",
        f"{code('scripts/prepare_data.py')} (run once) → {code('ingestion/loader.py · load_contract()')}",
        "The CUAD archive supplies the contract text and expert-highlighted clause spans. A non-empty span list means the category is PRESENT. These labels are never shown to the models; they are used only in stage 8.",
        (
            f"<p>{code('CUAD_v1.zip')}: contract TXT, PDF, {code('CUAD_v1.json')} spans, {code('master_clauses.csv')} (cross-check)</p>",
            "<ol><li>Copy the contract text and PDF to <code>data/raw/</code></li><li>Turn annotated spans into PRESENT / ABSENT</li><li>Count PRESENT → coverage level</li></ol>",
            f"<p><b>{len(contract.text):,}</b> characters of text<br><b>{gt['coverage_count']}/5</b> present → level <b>{gt['coverage_level']} ({esc(gt['coverage_label'])})</b></p>",
        ),
        table(["Category", "CUAD label", "Spans", "First annotated span"], gt_rows)
        + details("Complete contract text, with CUAD spans highlighted", highlighted_contract(contract.text, gt))
        + details("Ground-truth JSON", pre(dumps(gt))),
        f"The contract text ({len(contract.text):,} chars) goes to the chunker. The ground-truth JSON is set aside for stage 8.",
    )

    # Stage 2 ─ Chunk
    chunk_rows = []
    for c in chunks:
        tags = "".join(badge(n, "gt") for n in span_chunks.get(c.chunk_id, []))
        chunk_rows.append(
            f'<tr class="chunk-row" data-search="{esc((c.chunk_id + " " + c.section_title + " " + c.text).lower())}">'
            f"<td>{code(c.chunk_id)}</td><td>{esc(c.section_number)} {esc(c.section_title)}</td><td>{c.page or '—'}</td>"
            f"<td>{c.char_start:,}–{c.char_end:,}</td><td>{len(c.text):,}</td><td>{tags}</td>"
            f"<td>{details('text', pre(c.text))}</td></tr>"
        )
    sizes = [len(c.text) for c in chunks]
    s2 = stage(
        "2", "s2", "Split into section-aware chunks", "local",
        f"{code('ingestion/chunker.py · chunk_contract()')} → {code('ingestion/vector_index.py · build_index()')}",
        "Numbered headings (1., 1.1, ARTICLE…) start a new section, so clauses stay whole. Long sections are split at paragraph breaks with one paragraph of overlap. Each chunk keeps its character offsets, which is what lets stage 8 check retrieval against the CUAD spans.",
        (
            f"<p>Contract text ({len(contract.text):,} chars) and the PDF for page numbers</p>",
            f"<ol><li>Detect section headings</li><li>Split sections longer than {MAX_CHUNK_CHARS:,} chars</li><li>Map each chunk to a PDF page</li><li>Embed with MiniLM and index in FAISS and BM25</li></ol>",
            f"<p><b>{len(chunks)}</b> chunks · {min(sizes)}–{max(sizes)} chars each<br>{len(span_chunks)} chunks overlap a CUAD span</p>",
        ),
        f'<input id="chunkFilter" type="search" placeholder="Filter chunks by id, section or text…" aria-label="Filter chunks">'
        + f'<div class="table-wrap tall"><table><thead><tr><th>Chunk</th><th>Section</th><th>Page</th><th>Chars</th><th>Length</th><th>Contains CUAD span</th><th></th></tr></thead><tbody>{"".join(chunk_rows)}</tbody></table></div>',
        f"{len(chunks)} chunk records plus a search index (FAISS dense vectors + BM25).",
    )

    # Stage 3 ─ Retrieve
    ret_blocks = []
    for cat in CATEGORIES:
        key = cat["key"]
        spans = gt["clauses"][key]["spans"]
        rows = []
        for rank, h in enumerate(d["detailed"][key]["hits"], 1):
            c = h["chunk"]
            hit = "✓" if spans and is_relevant(c, spans) else ("—" if not spans else "")
            rows.append([str(rank), code(c.chunk_id), esc(c.ref), str(h["dense_rank"]), str(h["bm25_rank"]), f"{h['rrf']:.4f}", hit])
        per = ev["rag"]["per_category"].get(key)
        summary = f"reciprocal rank {per['reciprocal_rank']:.2f}" if per else "no CUAD span (ABSENT) — not scored"
        ret_blocks.append(
            f'<div class="ret"><h3>{esc(cat["name"])} <small>{summary}</small></h3>'
            f'<p class="query"><b>Query:</b> {esc(d["detailed"][key]["query"])}</p>'
            + table(["Rank", "Chunk", "Section", "Dense rank", "BM25 rank", "RRF score", "Overlaps CUAD span"], rows)
            + "</div>"
        )
    s3 = stage(
        "3", "s3", "Retrieve evidence for each category", "local",
        f"{code('agents/retrieval_agent.py · retrieve_for_categories()')} → {code('evidence_block()')}",
        f"Each category gets its own query (name + definition + keywords). Dense and keyword rankings are fused with Reciprocal Rank Fusion: score = 1/({RRF_K}+dense rank) + 1/({RRF_K}+BM25 rank). The top {TOP_K} chunks per category are grouped under a heading in one evidence block.",
        (
            f"<p>{len(chunks)} indexed chunks and 5 category queries</p>",
            f"<ol><li>Run 5 hybrid searches (local, no API)</li><li>Keep the top {TOP_K} chunks per category</li><li>Join them into one evidence block with a heading per category</li></ol>",
            f"<p>5 ranked lists ({5 * TOP_K} chunk slots)<br>Evidence block: <b>{len(evidence):,}</b> chars (~{tokens(len(evidence)):,} tokens)</p>",
        ),
        "".join(ret_blocks) + details(f"Assembled evidence block ({len(evidence):,} chars), the <code>input</code> of stages 4 and 5", pre(evidence)),
        "The same evidence block is the input of the Choice call (stage 4) and the Score call (stage 5).",
    )

    # Stage 4 ─ Choice
    req_view = {**d["choice_request"], "input": f"<evidence block from stage 3: {len(evidence):,} chars>"}
    choice_rows = []
    for key, c in choices.items():
        probs = c.probabilities
        reason = "refused" if c.refused else ("confidence < %.2f" % REVIEW_THRESHOLD if c.needs_review else "confidence ≥ %.2f" % REVIEW_THRESHOLD)
        choice_rows.append(
            [esc(CATEGORY_BY_KEY[key]["name"]), label_badge(c.label or "NEEDS REVIEW"), f"{probs.get('PRESENT', 0):.2f}", f"{probs.get('ABSENT', 0):.2f}",
             f"{c.confidence:.2f}" if c.confidence is not None else "—", label_badge("NEEDS REVIEW") if c.needs_review else "no", esc(reason)]
        )
    s4 = stage(
        "4", "s4", "Choice: is each clause present?", "API call · Decisions API",
        f"{code('agents/choice_decision.py · classify_clauses()')} → {code('services/openai_client.py · create_decision()')}",
        "<b>One request with five questions.</b> Each question names its category, gives the CUAD definition and offers exactly two answers. The API returns a choice per question plus a probability for each option, so the result is a fixed label with a probability attached rather than free text. Treat the probabilities as model estimates, not guarantees.",
        (
            f"<p>Evidence block ({len(evidence):,} chars) and 5 choice questions</p>",
            f"<ol><li>{code('decisions.create')} once with {len(d['choice_request']['questions'])} questions</li><li>Match answers to questions by {code('name')}</li><li>{code('parse_choice()')} → {code('ChoiceResult')}; confidence below {REVIEW_THRESHOLD} → NEEDS REVIEW</li></ol>",
            f"<p>5 labels: <b>{sum(c.label == 'PRESENT' for c in choices.values())} PRESENT</b>, {sum(c.label == 'ABSENT' for c in choices.values())} ABSENT{measured(d, 'choice')}</p>",
        ),
        '<div class="grid2">'
        + f"<div><h4>Request body</h4>{pre(dumps(req_view))}</div>"
        + f"<div><h4>Raw response {illus}</h4>{pre(dumps({'answers': d['choice_answers']}))}</div></div>"
        + "<h4>Parsed by the code</h4>"
        + table(["Category", "Choice", "P(PRESENT)", "P(ABSENT)", "Confidence", "Needs review", "Why"], choice_rows),
        "Five ChoiceResult objects. They go to the Responses call (stage 6) as authoritative labels, but <b>not</b> to the Score call.",
    )

    # Stage 5 ─ Score
    dist = score.distribution
    gt_level = gt["coverage_level"]
    bars = "".join(
        f'<div class="bar{" gt" if p["value"] == gt_level else ""}"><span class="bar-label">{p["value"]} · {esc(p["label"])}</span>'
        f'<span class="bar-track"><span class="bar-fill" style="width:{p["probability"] * 100:.0f}%"></span></span><span class="bar-val">{p["probability"]:.2f}</span></div>'
        for p in dist
    )
    formula = " + ".join(f"{p['value']}×{p['probability']:.2f}" for p in dist)
    req_view = {**d["score_request"], "input": f"<evidence block from stage 3: {len(evidence):,} chars>"}
    s5 = stage(
        "5", "s5", "Score: how complete is the coverage?", "API call · Decisions API",
        f"{code('agents/score_decision.py · score_coverage()')}",
        "<b>A second, independent request with one score question.</b> It rates the whole agreement on the 5-level rubric. Because it never sees the Choice answers, the two can disagree, and a disagreement is itself a signal for human review.",
        (
            f"<p>The same evidence block and 1 score question with {len(COVERAGE_LEVELS)} ordered levels</p>",
            f"<ol><li>{code('decisions.create')} with 1 question</li><li>API returns a probability per level</li><li>{code('score')} = Σ level × probability; the code also keeps the most likely level</li></ol>",
            f"<p>score <b>{score.score:.2f}</b> · most likely level <b>{score.argmax_level} ({esc(COVERAGE_LEVELS[score.argmax_level]['label'])})</b> · confidence {score.confidence:.2f}{measured(d, 'score')}</p>",
        ),
        '<div class="grid2">'
        + f"<div><h4>Request body</h4>{pre(dumps(req_view))}</div>"
        + f"<div><h4>Raw response {illus}</h4>{pre(dumps(d['score_answer']))}</div></div>"
        + f'<h4>Distribution <small>(highlighted bar = CUAD level {gt_level})</small></h4><div class="bars">{bars}</div>'
        + f'<p class="formula">score = {formula} = <b>{sum(p["value"] * p["probability"] for p in dist):.2f}</b> → rounded {score.rounded_level}, most likely {score.argmax_level}</p>'
        + disagreement,
        "One ScoreResult. Its distribution goes into the Responses prompt (stage 6), and its most likely level becomes the coverage level in stage 7.",
    )

    # Stage 6 ─ Responses
    sys_msg, user_msg = d["messages"][0]["content"], d["messages"][1]["content"]
    ctx = lambda msgs: msgs[1]["content"].split("\n\nContract evidence:")[0].split("Coverage levels:")[1].split("\n\n", 1)[1]  # noqa: E731
    s6 = stage(
        "6", "s6", "Responses: write the cited report", "API call · Responses API",
        f"{code('agents/response_agent.py · generate_report()')} → {code('client.responses.parse(text_format=ContractReviewReport)')}",
        "The Responses API turns labels into a report a reviewer can act on: a quote, a cited chunk and an explanation per category, plus an overall assessment and follow-ups. Structured output forces the reply into the Pydantic schema, so the code can validate it.",
        (
            "<p>System prompt, user request, decision outputs from stages 4–5, and the evidence block</p>",
            f"<ol><li>{code('build_report_messages()')} assembles 2 messages</li><li>{code('responses.parse')} with the {code('ContractReviewReport')} schema</li></ol>",
            f"<p>Parsed {code('ContractReviewReport')}: 5 findings, coverage, assessment, follow-ups{measured(d, 'responses')}</p>",
        ),
        "<h4>How the prompt differs by architecture</h4>"
        + '<div class="grid3">'
        + "".join(f"<div><h5>Architecture {a}</h5>{pre(ctx(m))}</div>" for a, m in (("1", d["messages_arch1"]), ("2", d["messages_arch2"]), ("3", d["messages"])))
        + "</div>"
        + details("System message", pre(sys_msg))
        + details(f"User message ({len(user_msg):,} chars)", pre(user_msg))
        + f"<h4>Parsed response {illus}</h4>"
        + pre(dumps(d["parsed"])),
        "The raw report goes to the local finalise step.",
    )

    # Stage 7 ─ Finalise
    fin_rows = []
    parsed_by_key = {f["category_key"]: f for f in d["parsed"]["findings"]}
    for f in final["findings"]:
        p = parsed_by_key.get(f["category_key"], {})
        dropped = [i for i in p.get("cited_chunk_ids", []) if i not in {c["chunk_id"] for c in f["citations"]}]
        fin_rows.append(
            [esc(f["category"]), label_badge(f["status"]), "; ".join(esc(c["ref"]) for c in f["citations"]) or "—",
             ", ".join(dropped) or "none", "yes" if f["needs_review"] else "no"]
        )
    s7 = stage(
        "7", "s7", "Finalise the report", "local",
        f"{code('agents/response_agent.py · _finalise()')}",
        "The model writes the prose; the code owns the facts. Status comes from the Choice model, coverage from the Score model, and any citation to a chunk that was not in the evidence is dropped. Section and page references are attached from the chunk metadata rather than trusted from the model.",
        (
            "<p>Parsed report, the 5 ChoiceResults, the ScoreResult and the retrieved chunks</p>",
            "<ol><li>Overwrite each status with the Choice label</li><li>Keep only citations that were in the evidence</li><li>Attach section and page from chunk metadata</li><li>Set coverage from the Score model</li></ol>",
            f"<p>Final report · coverage <b>{final['coverage']['present_count']}/5</b>, level <b>{final['coverage']['level']} ({esc(final['coverage']['level_label'])})</b> from {code(final['coverage']['source'])}</p>",
        ),
        disagreement
        + table(["Category", "Final status", "Citations (section, page)", "Citations dropped", "Needs review"], fin_rows)
        + f'<div class="report"><p><b>Assessment.</b> {esc(final["assessment"])}</p><p><b>Follow-up</b></p><ul>{"".join(f"<li>{esc(x)}</li>" for x in final["recommended_follow_up"])}</ul><p class="small">{esc(COVERAGE_DISCLAIMER)}</p></div>'
        + details("Final report JSON (what the UI and the API return)", pre(dumps(final))),
        "The final report is shown in the UI and returned by the API. The evaluation compares it with the CUAD labels set aside in stage 1.",
    )

    # Stage 8 ─ Evaluate
    rag = ev["rag"]["summary"]
    ch = ev["choice"]
    sc = ev["score"]
    eval_rows = [
        [esc(CATEGORY_BY_KEY[r["category"]]["name"]), label_badge(r["ground_truth"]), label_badge(r["predicted"]), "✓" if r["correct"] else "✗"]
        for r in ch["rows"]
    ]
    findings_by_key = {f["category_key"]: f for f in final["findings"]}
    mismatch_rows = []
    for r in ch["rows"]:
        if r["correct"]:
            continue
        f = findings_by_key[r["category"]]
        c = choices[r["category"]]
        cited = "; ".join(esc(x["ref"]) for x in f["citations"]) or "—"
        quote = f"<br><i>“{esc(f['evidence_quote'])}”</i>" if f["evidence_quote"] else ""
        mismatch_rows.append(
            [esc(CATEGORY_BY_KEY[r["category"]]["name"]), label_badge(r["predicted"]), f"{c.probabilities.get('PRESENT', 0):.2f}",
             label_badge(r["ground_truth"]), cited + quote]
        )
    mismatches = ""
    if mismatch_rows:
        mismatches = (
            "<h4>Where the pipeline and CUAD disagree</h4>"
            + table(["Category", "Pipeline", "P(PRESENT)", "CUAD", "What the report cited"], mismatch_rows)
            + '<p class="small">CUAD records whether expert annotators highlighted a clause for this category in this contract. '
            "Read the cited text before counting this as a model error: some cases are genuine misses, others are borderline clauses the annotators chose not to label.</p>"
        )

    metrics = [
        ("Retrieval Recall@5", f"{rag['recall@5']:.2f}", f"over {rag['n_categories']} present categories"),
        ("Retrieval MRR", f"{rag['mrr']:.2f}", "1.00 = relevant chunk ranked first"),
        ("Choice accuracy", f"{ch['accuracy']:.2f}", f"F1 {ch['f1']:.2f}"),
        ("Score level", f"{sc['predicted_level']} vs {sc['ground_truth_level']}", "exact match" if sc["exact"] else f"off by {sc['abs_error']}"),
        ("Citation accuracy", f"{ev['citations']['citation_accuracy']:.2f}" if ev["citations"]["citation_accuracy"] is not None else "—", f"{ev['citations']['n_citations']} citations"),
        ("Completeness", f"{ev['completeness']:.2f}", "categories explained"),
    ]
    s8 = stage(
        "8", "s8", "Evaluate against CUAD", "local",
        f"{code('evaluation/*.py')} · {code('python -m evaluation.run_experiments')}",
        "Each component is scored separately so a failure can be traced to its stage. Retrieval is checked by character-offset overlap with the CUAD spans, Choice by label agreement, Score by level agreement, and the report by whether its citations land on annotated text. With one contract these are 5 labels and 1 score, so the numbers illustrate the method rather than prove accuracy.",
        (
            "<p>Final report, retrieval results, and the ground truth from stage 1</p>",
            f"<ol><li>{code('evaluate_retrieval')}: Recall@K, Precision@K, MRR</li><li>{code('evaluate_choices')}: accuracy, P/R/F1</li><li>{code('evaluate_score')}: level agreement</li><li>{code('citation_accuracy')}, {code('completeness')}</li></ol>",
            "<p>Metrics per component. The experiment runner can add one more Decisions call per review: a groundedness judge.</p>",
        ),
        ("" if live else '<div class="notice">Retrieval metrics are measured. Choice, Score, citation and completeness metrics are computed from the <b>illustrative</b> API responses above, so they demonstrate the evaluation code and are <b>not</b> a measured result. Run with <code>--live</code> or <code>python -m evaluation.run_experiments</code> for real numbers.</div>')
        + '<div class="metrics">'
        + "".join(
            f"<div class='metric'><b>{v}</b><span>{esc(k)}</span><small>{esc(s)}</small>{'' if live or k.startswith('Retrieval') else badge('from illustrative output', 'illus')}</div>"
            for k, v, s in metrics
        )
        + "</div>"
        + table(["Category", "CUAD", "Pipeline", "Match"], eval_rows)
        + mismatches
        + details("Evaluation JSON", pre(dumps({k: v for k, v in ev.items()}))),
        "Results are written to <code>results/experiments.json</code> and shown in the Evaluation tab of the Streamlit app.",
    )

    summary_metrics = [
        (f"{len(contract.text):,}", "contract characters"),
        (str(len(chunks)), "chunks"),
        (f"{TOP_K} × 5", "retrieved chunks"),
        ("3", "API calls (architecture 3)"),
        (f"{gt['coverage_count']}/5", "CUAD categories present"),
        (f"{final['coverage']['level']} · {final['coverage']['level_label']}", "pipeline coverage level"),
    ]

    return PAGE.format(
        css=CSS,
        js=JS,
        subtitle=esc(f"{DEFAULT_CONTRACT_ID} · CUAD v1 (CC BY 4.0) · {'live run' if live else 'illustrative API responses'}"),
        provenance=provenance,
        flow=flow_diagram(),
        summary="".join(f"<div class='metric'><b>{esc(v)}</b><span>{esc(k)}</span></div>" for v, k in summary_metrics),
        calls=call_ledger(d),
        stages=s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8,
        generated=time.strftime("%Y-%m-%d %H:%M"),
    )


CSS = """
:root{--bg:#f5f7fb;--panel:#fff;--ink:#16202b;--muted:#5d6b7a;--line:#dde4ec;--soft:#f7f9fc;--accent:#2457d6;--api:#7a3cd1;--api-bg:#f3ecfd;--local:#0f766e;--local-bg:#e7f6f3;--present:#15803d;--present-bg:#e8f6ec;--absent:#b42318;--absent-bg:#fdecea;--review:#a15c00;--review-bg:#fff4e0;--mark:#fff1b8;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#0f141a;--panel:#161d26;--ink:#e6edf3;--muted:#9aa7b4;--line:#2a3542;--soft:#1b2430;--accent:#7aa2ff;--api:#c4a2ff;--api-bg:#2a1f3d;--local:#5eead4;--local-bg:#0f2e2a;--present:#6ee7a0;--present-bg:#123222;--absent:#ff9b8f;--absent-bg:#3a1714;--review:#ffc46b;--review-bg:#3a2a10;--mark:#4a3f12}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
header{padding:32px 16px 24px;background:var(--panel);border-bottom:1px solid var(--line)}
header .inner,main{max-width:1240px;margin:0 auto}
main{padding:0 16px 80px}
h1{margin:0 0 4px;font-size:clamp(24px,3.4vw,34px)}
h2{margin:0;font-size:21px}
h3{font-size:17px;margin:18px 0 8px}
h4{margin:14px 0 6px;font-size:14px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
h5{margin:0 0 4px;font-size:13px}
.sub{color:var(--muted);margin:0}
code{font:12.5px var(--mono);background:var(--soft);border:1px solid var(--line);border-radius:4px;padding:0 4px}
pre{font:12px/1.5 var(--mono);background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:12px;white-space:pre-wrap;word-break:break-word;overflow:auto;max-height:420px;margin:6px 0}
pre.doc{max-height:560px}
mark{background:var(--mark);color:inherit;border-radius:3px;padding:1px 0}
.mark-tag{font:600 10px system-ui;background:var(--accent);color:#fff;border-radius:3px;padding:0 4px;margin-right:4px}
.notice{background:var(--review-bg);border-left:4px solid var(--review);padding:12px 14px;border-radius:6px;margin:18px 0}
.card,.stage{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px;margin:18px 0}
.flow{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:16px;margin:18px 0}
.node{position:relative;display:flex;flex-direction:column;gap:2px;padding:10px;border-radius:10px;border:1.5px solid var(--line);background:var(--panel);color:inherit;text-decoration:none;transition:opacity .2s}
.node small{color:var(--muted);font-size:12px;line-height:1.3}
.node em{font:600 10.5px system-ui;font-style:normal;text-transform:uppercase;letter-spacing:.05em;margin-top:auto}
.node.local em{color:var(--local)}.node.api{border-color:var(--api);background:var(--api-bg)}.node.api em{color:var(--api)}
.node.off{opacity:.25}
.node-num{font:700 12px var(--mono);color:var(--muted)}
.node:not(:last-child)::after{content:'→';position:absolute;right:-13px;top:50%;transform:translateY(-50%);color:var(--muted)}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:10px 0}
.metric{background:var(--soft);border:1px solid var(--line);border-radius:9px;padding:10px 12px;display:flex;flex-direction:column}
.metric b{font-size:20px}.metric span{font-size:13px}.metric small{color:var(--muted);font-size:12px}
.badge{display:inline-block;font:600 11px system-ui;padding:2px 8px;border-radius:999px;white-space:nowrap;margin:1px 2px 1px 0}
.badge.local{background:var(--local-bg);color:var(--local)}.badge.api{background:var(--api-bg);color:var(--api)}
.badge.present{background:var(--present-bg);color:var(--present)}.badge.absent{background:var(--absent-bg);color:var(--absent)}
.badge.review,.badge.illus{background:var(--review-bg);color:var(--review)}.badge.gt{background:var(--soft);border:1px solid var(--line);color:var(--ink)}
.stage-head{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
.num{display:grid;place-items:center;width:32px;height:32px;border-radius:50%;background:var(--accent);color:#fff;font-weight:700}
.where{margin:6px 0 0;color:var(--muted);font-size:13px}
.lede{margin:10px 0 14px;max-width:900px}
.io{display:grid;grid-template-columns:1fr 1.2fr 1fr;gap:10px}
.io-col{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:4px 14px 10px}
.io-col.op{border-color:var(--accent)}
.io-col ol{margin:4px 0;padding-left:18px}.io-col p{margin:4px 0}
.handoff{margin-top:16px;padding:10px 14px;border-radius:8px;border:1px dashed var(--accent);display:flex;gap:10px;flex-wrap:wrap;align-items:baseline}
.handoff span{font:600 11px system-ui;text-transform:uppercase;letter-spacing:.05em;color:var(--accent)}
.table-wrap{overflow-x:auto;margin:8px 0}.table-wrap.tall{max-height:520px;overflow-y:auto}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);vertical-align:top}
th{position:sticky;top:0;background:var(--panel);font-size:12px;color:var(--muted)}
td details summary{font-size:12px}
details{margin:10px 0}
summary{cursor:pointer;color:var(--accent);font-weight:600}
.details-body{margin-top:6px}
input[type=search]{width:100%;max-width:420px;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--ink);font:inherit;margin-top:6px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.ret{border-top:1px solid var(--line);margin-top:10px}.ret h3 small{font-weight:400;color:var(--muted);font-size:13px}
.query{font-size:13px;color:var(--muted);margin:0}
.arch-tabs{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}
.arch-tab{border:1px solid var(--line);background:var(--soft);color:var(--ink);border-radius:999px;padding:6px 12px;font:inherit;font-size:13px;cursor:pointer}
.arch-tab.active{background:var(--accent);border-color:var(--accent);color:#fff}
.calls-total b{font-size:22px;color:var(--api)}
.explainer{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:4px 16px 8px;margin:16px 0}
.fan{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.fan-col{display:flex;flex-direction:column;gap:6px;flex:1 1 200px}
.fan-arrow{font-size:22px;color:var(--muted)}
.fan-box,.fan-q,.fan-a{border-radius:8px;padding:8px 10px;font-size:13px;border:1px solid var(--line);background:var(--panel)}
.fan-box.req{border-color:var(--api);background:var(--api-bg)}
.fan-q small,.fan-box small{color:var(--muted)}
.bars{display:flex;flex-direction:column;gap:6px;max-width:640px}
.bar{display:grid;grid-template-columns:130px 1fr 44px;align-items:center;gap:8px;font-size:13px}
.bar-track{height:14px;background:var(--soft);border:1px solid var(--line);border-radius:7px;overflow:hidden}
.bar-fill{display:block;height:100%;background:var(--muted)}
.bar.gt .bar-fill{background:var(--present)}.bar.gt .bar-label{font-weight:700}
.formula{font:13px var(--mono)}
.report{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:4px 14px;margin:10px 0}
.small{color:var(--muted);font-size:12.5px}
footer{color:var(--muted);font-size:12.5px;text-align:center;padding:20px}
@media (max-width:1000px){.flow{grid-template-columns:repeat(4,minmax(0,1fr))}.node:nth-child(4)::after{display:none}}
@media (max-width:900px){.io,.grid2,.grid3{grid-template-columns:1fr}}
@media (max-width:560px){.flow{grid-template-columns:repeat(2,minmax(0,1fr))}.node::after{display:none}}
"""

JS = """
document.getElementById('chunkFilter').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('.chunk-row').forEach(r=>{r.style.display=r.dataset.search.includes(q)?'':'none'})});
document.querySelectorAll('.arch-tab').forEach(btn=>btn.addEventListener('click',()=>{const a=btn.dataset.arch;
document.querySelectorAll('.arch-tab').forEach(b=>b.classList.toggle('active',b===btn));
document.querySelectorAll('.arch-panel').forEach(p=>p.hidden=p.dataset.arch!==a);
document.querySelectorAll('.node.api').forEach(n=>n.classList.toggle('off',!n.classList.contains('arch-'+a)));}));
"""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ContractIQ Workflow Trace</title><style>{css}</style></head>
<body>
<header><div class="inner">
<h1>ContractIQ: one review, end to end</h1>
<p class="sub">{subtitle}</p>
</div></header>
<main>
<div class="notice">{provenance}</div>
<section class="card">
<h2>The flow at a glance</h2>
<p>Click a stage to jump to it. Purple stages are network calls; the others run locally. Choosing an architecture below dims the API stages it skips.</p>
{flow}
<div class="metrics">{summary}</div>
</section>
{calls}
{stages}
</main>
<footer>Generated {generated} by scripts/build_workflow_trace.py</footer>
<script>{js}</script>
</body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true", help="Call the Decisions and Responses APIs and save results/workflow_trace.json")
    group.add_argument("--replay", action="store_true", help="Rebuild the page from results/workflow_trace.json without calling the APIs")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "workflow.html")
    args = parser.parse_args()
    args.output.write_text(build_html(collect("live" if args.live else "replay" if args.replay else "illustrative")), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
