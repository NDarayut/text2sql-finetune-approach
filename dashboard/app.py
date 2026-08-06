"""Results viewer over eval/results/. Read-only: browses runs produced by
eval/runner.py and scripts/run_bird_dev.py rather than launching them.

Built to watch a run *in flight* -- a full BIRD-dev run is hours long, and the
runner publishes status.json and an incrementally-rewritten summary.json every
5 questions, so accuracy, rate and ETA are live rather than post-mortem.

Usage: uv run streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import streamlit as st

RESULTS_ROOT = Path(__file__).parent.parent / "eval" / "results"

# Fields this viewer renders. Some older directories under eval/results/ were
# written by one-off experiment scripts with their own record shapes -- the 2x2
# ablation arms store greedy_sql/greedy_correct, the diversity probe stores
# neither -- and reading those as benchmark runs raises KeyError. Detect and say
# so rather than crashing the page.
SUMMARY_KEYS = ("execution_accuracy", "n_correct", "n_questions",
                "avg_latency_seconds", "avg_llm_calls")
RECORD_KEYS = ("ex_correct", "db_id", "question", "gold_sql", "predicted_sql")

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
    predictions = []
    if predictions_path.exists():
        for line in predictions_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                predictions.append(json.loads(line))
            except json.JSONDecodeError:
                # a run being appended to right now can leave a partial last line
                continue
    return status, summary, predictions


st.title("Text2SQL run results")

runs = list_runs()
if not runs:
    st.info(f"No runs found under `{RESULTS_ROOT}`. Run `scripts/run_bird_dev.py` to produce one.")
    st.stop()

run_labels = [d.name for d in runs]
selected_label = st.sidebar.selectbox("Run", run_labels)
run_dir = runs[run_labels.index(selected_label)]
status, summary, predictions = load_run(run_dir)

# --- compatibility gate ----------------------------------------------------
missing_summary = [k for k in SUMMARY_KEYS if summary is not None and k not in summary]
missing_record = sorted({k for k in RECORD_KEYS for p in predictions[:50] if k not in p})
if missing_summary or missing_record:
    st.error(
        f"`{run_dir.name}` was written in a different record format and cannot be "
        "rendered here. This viewer expects the benchmark-run shape produced by "
        "`eval/runner.py` and `scripts/run_bird_dev.py`."
    )
    st.caption(
        "Missing from summary.json: "
        + (", ".join(f"`{k}`" for k in missing_summary) or "nothing")
        + " · missing from predictions: "
        + (", ".join(f"`{k}`" for k in missing_record) or "nothing")
    )
    st.caption(
        "These are the one-off experiment runs -- the 2x2 format ablation arms, the "
        "sampling-diversity probe, the CSC replication. Their results are written up "
        "in `docs/experiments.md`; the raw files are still on disk."
    )
    with st.expander("Raw status.json"):
        st.json(status)
    st.stop()

# --- progress --------------------------------------------------------------
n_done = status.get("n_done", len(predictions))
n_total = status.get("n_total") or max(1, n_done)
if status.get("status") == "running":
    eta = status.get("eta_minutes")
    rate = status.get("questions_per_minute")
    bits = [f"{n_done} / {n_total} questions"]
    if rate:
        bits.append(f"{rate:.1f} q/min")
    if eta:
        bits.append(f"ETA {eta / 60:.1f}h" if eta >= 60 else f"ETA {eta:.0f} min")
    st.warning("⏳ Run in progress — " + "  ·  ".join(bits))
    st.progress(min(1.0, n_done / n_total))
    auto_refresh = st.sidebar.checkbox("Auto-refresh (every 10s)", value=True)
else:
    st.success(f"✅ Run complete: {n_done} questions")
    auto_refresh = False

# --- headline --------------------------------------------------------------
if summary is not None:
    heading = f"{summary.get('benchmark', '?')} / {summary.get('split', '?')}"
    if summary.get("writer_model"):
        heading += f"  ·  `{summary['writer_model']}`"
    st.subheader(heading)

    cols = st.columns(4)
    cols[0].metric("Execution Accuracy", f"{summary['execution_accuracy']:.1%}")
    cols[1].metric("Correct", f"{summary['n_correct']} / {summary['n_questions']}")
    cols[2].metric("Avg latency (s)", f"{summary['avg_latency_seconds']:.1f}")
    cols[3].metric("Avg LLM calls", f"{summary['avg_llm_calls']:.1f}")

    # Oracle-over-candidates: is anything lost to selection, or is generation the
    # constraint? Measured 0 across every run so far -- worth watching, not
    # worth assuming.
    if "oracle_execution_accuracy" in summary:
        cols = st.columns(3)
        cols[0].metric("Oracle EX", f"{summary['oracle_execution_accuracy']:.1%}",
                       help="best of all generated candidates")
        cols[1].metric("Lost to selection", summary.get("n_lost_to_selection", 0),
                       help="a candidate was correct but another was picked")
        cols[2].metric("Executes", f"{summary.get('execute_rate', 0):.1%}",
                       help="produced SQL that ran without error")

    def breakdown(block: dict) -> list[dict]:
        return [{"key": k, "n": v["n"], "EX": f"{v['execution_accuracy']:.1%}"}
                for k, v in block.items()]

    if summary.get("by_difficulty"):
        st.caption("By difficulty")
        st.dataframe(breakdown(summary["by_difficulty"]), hide_index=True)
    if summary.get("by_database"):
        with st.expander(f"By database ({len(summary['by_database'])})"):
            st.dataframe(breakdown(summary["by_database"]), hide_index=True)
else:
    st.info("No questions completed yet -- metrics appear after the first one finishes.")

st.divider()

# --- per-question ----------------------------------------------------------
filter_choice = st.radio("Filter", ["All", "Correct only", "Incorrect only"], horizontal=True)
if filter_choice == "Correct only":
    rows = [p for p in predictions if p["ex_correct"]]
elif filter_choice == "Incorrect only":
    rows = [p for p in predictions if not p["ex_correct"]]
else:
    rows = predictions

# A full-dev run is 1,534 questions; rendering an expander for each makes the
# page crawl, and re-rendering all of them every 10s while a run is live is
# worse.
max_rows = st.sidebar.number_input("Max questions rendered", 10, 2000, 100, step=50)
shown = list(reversed(rows))[:max_rows]
st.caption(f"showing {len(shown)} of {len(rows)} matching ({len(predictions)} done), most recent first")

for p in shown:
    marker = "✅" if p["ex_correct"] else "❌"
    with st.expander(f"{marker} [{p['db_id']}] {p['question'][:100]}"):
        left, right = st.columns(2)
        left.markdown("**Gold SQL**")
        left.code(p["gold_sql"], language="sql")
        right.markdown("**Predicted SQL**")
        right.code(p["predicted_sql"] or "(nothing generated)", language="sql")

        if p.get("execution_error"):
            st.error(f"Execution error: {p['execution_error']}")

        meta_cols = st.columns(3)
        meta_cols[0].write(f"Latency: {p.get('latency_seconds', 0):.1f}s")
        meta_cols[1].write(f"LLM calls: {p.get('num_llm_calls', 0)}")
        meta_cols[2].write(f"Executed: {p.get('executed', '?')}")

        # the stage trace -- the schema-budget decision, any deterministic
        # repairs applied, and whether the SQL ran -- is what shows *how* the
        # system arrived at this query, not just the end result
        if p.get("stage_trace"):
            st.markdown("**What the system did (stage trace):**")
            for step in p["stage_trace"]:
                st.text(f"  → {step}")

if auto_refresh:
    time.sleep(10)
    st.rerun()
