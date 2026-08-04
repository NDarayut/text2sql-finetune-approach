"""Lightweight results viewer over eval/results/, built ahead of Phase 7's
full run-launcher/comparison dashboard so there's something to look at while
establishing the Phase 4 baseline. Read-only: browses runs already produced
by eval/runner.py (via a CLI script or src/pipeline.py) rather than
launching them, and shows one run at a time rather than a cross-run
comparison view -- both are Phase 7 scope, once there's a base-vs-finetuned
comparison worth visualizing.

Usage: uv run streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import streamlit as st

RESULTS_ROOT = Path(__file__).parent.parent / "eval" / "results"

st.set_page_config(page_title="Text2SQL results", layout="wide")


def list_runs() -> list[Path]:
    # any dir with a status.json is a real run -- covers both in-progress
    # (predictions.jsonl/summary.json don't exist yet on question 1) and
    # complete runs, unlike checking for summary.json alone
    if not RESULTS_ROOT.exists():
        return []
    return sorted(
        (d for d in RESULTS_ROOT.iterdir() if d.is_dir() and (d / "status.json").exists()),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )


def load_run(run_dir: Path):
    status = json.loads((run_dir / "status.json").read_text())
    summary_path = run_dir / "summary.json"
    predictions_path = run_dir / "predictions.jsonl"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    predictions = (
        [json.loads(line) for line in predictions_path.read_text().splitlines() if line]
        if predictions_path.exists()
        else []
    )
    return status, summary, predictions


st.title("Text2SQL run results")

runs = list_runs()
if not runs:
    st.info(f"No runs found under `{RESULTS_ROOT}`. Run `eval/runner.py` or `src/pipeline.py` to produce one.")
    st.stop()

run_labels = [d.name for d in runs]
selected_label = st.sidebar.selectbox("Run", run_labels)
run_dir = runs[run_labels.index(selected_label)]
status, summary, predictions = load_run(run_dir)

if status["status"] == "running":
    st.warning(f"⏳ Run in progress: {status['n_done']} / {status['n_total']} questions done")
    auto_refresh = st.sidebar.checkbox("Auto-refresh (every 5s)", value=True)
else:
    st.success(f"✅ Run complete: {status['n_done']} questions")
    auto_refresh = False

if summary is not None:
    st.subheader(f"{summary['benchmark']} / {summary['split']}")
    cols = st.columns(5)
    cols[0].metric("Questions so far", summary["n_questions"])
    cols[1].metric("Execution Accuracy", f"{summary['execution_accuracy']:.1%}")
    cols[2].metric("Correct", summary["n_correct"])
    cols[3].metric("Avg latency (s)", f"{summary['avg_latency_seconds']:.1f}")
    cols[4].metric("Avg LLM calls", f"{summary['avg_llm_calls']:.1f}")
else:
    st.info("No questions completed yet -- summary appears after the first one finishes.")

st.divider()

filter_choice = st.radio("Filter", ["All", "Correct only", "Incorrect only"], horizontal=True)
if filter_choice == "Correct only":
    rows = [p for p in predictions if p["ex_correct"]]
elif filter_choice == "Incorrect only":
    rows = [p for p in predictions if not p["ex_correct"]]
else:
    rows = predictions

st.caption(f"{len(rows)} of {len(predictions)} questions shown (most recent first)")

for p in reversed(rows):
    marker = "✅" if p["ex_correct"] else "❌"
    with st.expander(f"{marker} [{p['db_id']}] {p['question'][:100]}"):
        left, right = st.columns(2)
        left.markdown("**Gold SQL**")
        left.code(p["gold_sql"], language="sql")
        right.markdown("**Predicted SQL**")
        right.code(p["predicted_sql"], language="sql")

        if p["execution_error"]:
            st.error(f"Execution error: {p['execution_error']}")

        meta_cols = st.columns(3)
        meta_cols[0].write(f"Latency: {p['latency_seconds']:.1f}s")
        meta_cols[1].write(f"LLM calls: {p['num_llm_calls']}")
        meta_cols[2].write(f"Exploration rounds: {p['num_exploration_rounds']}")

        # the pipeline stage trace -- orchestrator's plan/pruning/semantic
        # linking/profiling/synthesis, then the writer's guidance/explore/
        # per-round confirm-or-retry -- is what actually shows *how* the
        # system arrived at this SQL, not just the end result
        if p.get("stage_trace"):
            st.markdown("**What the system did (stage trace):**")
            for step in p["stage_trace"]:
                st.text(f"  → {step}")

if auto_refresh:
    time.sleep(5)
    st.rerun()
