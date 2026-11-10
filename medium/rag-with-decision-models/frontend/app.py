"""streamlit run frontend/app.py   (set API_URL=http://localhost:8000 to go through the FastAPI backend)"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

from config.settings import (  # noqa: E402
    CATEGORY_BY_KEY,
    COVERAGE_DISCLAIMER,
    COVERAGE_LEVELS,
    DEFAULT_CONTRACT_ID,
    RESULTS_DIR,
)

API_URL = os.getenv("API_URL")

st.set_page_config(page_title="ContractIQ", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Indexing contract…")
def _local():
    from ingestion.loader import load_contract
    from ingestion.vector_index import load_index

    return load_index(DEFAULT_CONTRACT_ID), load_contract(DEFAULT_CONTRACT_ID)


def do_review(experiment: int, query: str) -> dict:
    if API_URL:
        r = requests.post(f"{API_URL}/review", json={"experiment": experiment, "query": query}, timeout=300)
        r.raise_for_status()
        return r.json()
    from agents.pipeline import run_review
    from evaluation.rag_evaluator import evaluate_retrieval
    from evaluation.run_experiments import evaluate_run

    index, contract = _local()
    result = run_review(experiment, query, index=index)
    body = result.to_dict()
    if contract.ground_truth:
        body["evaluation"] = {
            **evaluate_run(result, contract.ground_truth, judge=False),
            "rag": evaluate_retrieval(result.retrievals, contract.ground_truth),
        }
    return body


def do_ask(question: str) -> dict:
    if API_URL:
        r = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=300)
        r.raise_for_status()
        return r.json()
    from agents.pipeline import ask

    return ask(question, index=_local()[0])


def ground_truth() -> dict | None:
    if API_URL:
        return None
    return _local()[1].ground_truth


st.title("ContractIQ — Contract Intelligence Assistant")
st.caption(f"Document: **{DEFAULT_CONTRACT_ID}** (CUAD v1, CC BY 4.0)")

with st.sidebar:
    st.header("Pipeline")
    experiment = st.radio(
        "Architecture",
        [1, 2, 3],
        index=2,
        format_func=lambda e: {1: "1 · RAG + Responses", 2: "2 · RAG + Choice + Responses", 3: "3 · RAG + Choice + Score + Responses"}[e],
    )
    query = st.text_area("Review request", "Review this agreement for the five selected clause categories and summarise its clause coverage.")
    if st.button("Run full review", type="primary", use_container_width=True):
        try:
            with st.spinner("Retrieving evidence and running decisions…"):
                st.session_state["review"] = do_review(experiment, query)
        except Exception as e:
            st.error(f"Review failed: {e}")
    st.info(COVERAGE_DISCLAIMER)

review = st.session_state.get("review")
tab_review, tab_decisions, tab_eval = st.tabs(["Review", "Decisions", "Evaluation"])

with tab_review:
    st.subheader("Ask your contract assistant")
    history = st.session_state.setdefault("chat", [])
    for turn in history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            for c in turn.get("citations", []):
                with st.expander(f"{c['chunk_id']} · {c['ref']}"):
                    st.text(c["text"])
    question = st.chat_input("e.g. Does this agreement contain a limitation of liability clause? What does it say?")
    if question:
        history.append({"role": "user", "content": question})
        try:
            with st.spinner("Thinking…"):
                res = do_ask(question)
        except Exception as e:
            history.append({"role": "assistant", "content": f"⚠️ Request failed: {e}"})
            st.rerun()
        content = res["answer"]
        if res.get("decision"):
            d = res["decision"]
            content = f"**Choice model:** {CATEGORY_BY_KEY[d['category']]['name']} → `{d['display_label']}` (confidence {d['confidence']})\n\n" + content
        history.append({"role": "assistant", "content": content, "citations": res["citations"]})
        st.rerun()

    st.divider()
    st.subheader("Contract review report")
    if not review:
        st.write("Run a full review from the sidebar.")
    else:
        rep = review["report"]
        cov = rep["coverage"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Architecture", review["experiment_name"])
        c2.metric("Clauses present", f"{cov['present_count']} / 5")
        c3.metric("Coverage level", f"{cov['level']} – {cov['level_label']}", help=f"Source: {cov['source']}")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Category": f["category"],
                        "Result": f["status"] + (" ⚠ review" if f["needs_review"] else ""),
                        "Sections": "; ".join(c["ref"] for c in f["citations"]),
                    }
                    for f in rep["findings"]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.markdown(f"**Assessment.** {rep['assessment']}")
        st.markdown("**Recommended follow-up**\n" + "\n".join(f"- {x}" for x in rep["recommended_follow_up"]))
        for f in rep["findings"]:
            with st.expander(f"{f['category']} — {f['status']}"):
                st.write(f["explanation"])
                if f["evidence_quote"]:
                    st.markdown(f"> {f['evidence_quote']}")
                st.caption(", ".join(f"{c['chunk_id']} ({c['ref']})" for c in f["citations"]) or "No citations")

with tab_decisions:
    if not review:
        st.write("Run a full review from the sidebar.")
    else:
        gt = ground_truth()
        st.subheader("Choice decision model — clause classification")
        if review["choices"]:
            rows = []
            for key, c in review["choices"].items():
                row = {
                    "Category": CATEGORY_BY_KEY[key]["name"],
                    "Choice": c["display_label"],
                    "P(PRESENT)": c["probabilities"].get("PRESENT"),
                    "P(ABSENT)": c["probabilities"].get("ABSENT"),
                    "Confidence": c["confidence"],
                }
                if gt:
                    row["CUAD ground truth"] = "PRESENT" if gt["clauses"][key]["present"] else "ABSENT"
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        else:
            st.write("Architecture 1 does not call the Choice model; labels come from the Responses model.")

        st.subheader("Score decision model — clause coverage")
        if review["score"] and review["score"]["distribution"]:
            s = review["score"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Continuous score (0–4)", f"{s['score']:.2f}")
            c2.metric("Most likely level", f"{s['argmax_level']} – {COVERAGE_LEVELS[s['argmax_level']]['label']}")
            c3.metric("Confidence", f"{s['confidence']:.2f}" if s["confidence"] is not None else "–")
            df = pd.DataFrame(s["distribution"])
            df["level"] = df["value"].astype(str) + " – " + df["label"].fillna("")
            df["is_gt"] = df["value"] == (gt["coverage_level"] if gt else -1)
            chart = (
                alt.Chart(df)
                .mark_bar()
                .encode(
                    x=alt.X("level:N", sort=None, title="Coverage level"),
                    y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1])),
                    color=alt.condition("datum.is_gt", alt.value("#2a9d8f"), alt.value("#8d99ae")),
                    tooltip=["level", alt.Tooltip("probability:Q", format=".3f")],
                )
            )
            st.altair_chart(chart, use_container_width=True)
            if gt:
                st.caption(f"Green bar = CUAD-derived level {gt['coverage_level']} ({gt['coverage_label']}).")
        else:
            st.write("Only architecture 3 calls the Score model.")

with tab_eval:
    st.subheader("This review vs CUAD ground truth")
    if review and review.get("evaluation"):
        ev = review["evaluation"]
        ch, sc, rag = ev["choice"], ev["score"], ev["rag"]["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Choice accuracy", f"{ch['accuracy']:.2f}")
        c2.metric("Choice F1", f"{ch['f1']:.2f}")
        c3.metric("Score level", f"{sc['predicted_level']} vs GT {sc['ground_truth_level']}")
        c4.metric("Retrieval Recall@5", f"{rag.get('recall@5', 0):.2f}")
        st.dataframe(pd.DataFrame(ch["rows"]), hide_index=True, use_container_width=True)
        st.json({"rag": rag, "report": ev["report"]}, expanded=False)
    else:
        st.write("Run a full review to evaluate it.")

    st.subheader("Experiments (results/experiments.json)")
    md = RESULTS_DIR / "experiments.md"
    if md.exists():
        st.markdown(md.read_text())
        data = json.loads((RESULTS_DIR / "experiments.json").read_text())
        st.caption(
            f"{len(data['contracts'])} contract(s), {data['runs_per_experiment']} run(s) per architecture. "
            "With one contract the metrics are illustrative: 5 choice labels and 1 score label."
        )
    else:
        st.code("python -m evaluation.run_experiments --runs 5", language="bash")
