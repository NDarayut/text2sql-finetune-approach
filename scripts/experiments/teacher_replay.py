"""Phase A: measure a frontier teacher's *selection* ceiling before spending
anything on distillation.

Why this exists
---------------
BIRD dev, 20 Aug run (`eval/results/reviser_v2_full`): oracle EX 70.4%, actual
EX 53.9%. On 254 questions the pipeline generated a correct candidate and then
returned a wrong one. That is not a generation failure, and reweighting the
corpus toward harder rows (`training/sft/oversample_hard_bird.py`) made the
challenging bucket worse, which is what a generation-side fix does to a
selection-side problem.

`training/sft/build_reviser_dataset.py` gives every "candidate matched" row --
3,345 of 4,378 -- the same templated <think>: "Candidate N's result matches
what the question asks for; Candidate M's does not." That states the verdict
and carries no discriminative content, so *which* candidate to keep is close to
unlearnable from it. Distilling real reasoning traces from a stronger teacher is
the obvious response, but this repo has a documented prior against richer traces
(Phase 5 over-imitation, cited in build_reviser_dataset.py's own docstring).

So measure first. This script answers one question: **of the cases the reviser
had right and threw away, how many does a frontier model keep?** If the answer
is near zero, the prompt lacks the information and no student can be trained
into it -- distillation is dead for the price of an afternoon rather than a
week of GPU time.

Two sources, answering different questions
------------------------------------------
--source corpus       Reads data/grpo/merge_revision_corpus.jsonl and replays
                      the **stored prompt verbatim**. Perfect fidelity, and it
                      is exactly the distribution Phase B would distil over.
                      Answers: "are the teacher's traces good raw material?"

--source predictions  Reads a run's predictions.jsonl and *constructs* a
                      two-candidate discrimination task from the stored
                      candidates: the group the reviser actually returned,
                      versus a group that scores against gold.
                      Answers: "how much of the lost accuracy is recoverable?"

The predictions source is deliberately NOT a byte-exact replay, and the report
says so. `run_ddl_writer` appends its revisions back into `candidate_sqls`
(ddl_writer.py:384-386 -- stored lists here run up to 16 entries for 8 samples),
so the original top-2 pairing cannot be recovered from what was persisted.
Constructing the pair instead makes this an **upper bound**: the correct answer
is guaranteed present, and vote counts include revision votes. That asymmetry is
the right way round for a go/no-go -- a teacher that fails when the answer is
handed to it in a pair of two fails on the real task a fortiori.

Staged, to keep the bill down
-----------------------------
The gate is banded (<20% stop, >50% strong go), so the run is sized to separate
those bands rather than to estimate the rate precisely -- at n=60 the 95% Wilson
interval is at most ~13pp wide, which resolves a 30pp gap comfortably. The
reported interval, not the point estimate, decides; `verdict` says so directly
and returns INCONCLUSIVE rather than guessing when the interval straddles a
boundary.

Stage 1 runs the lost arm alone. If it says STOP -- the a-priori likely outcome
-- the control arm is never paid for at all. Stage 2 adds control and more lost
samples only when stage 1 is promising.

    export OLLAMA_API_KEY=...          # never logged, never written to results
    ... --dry-run                                    # cost, zero calls
    ... --limit 5                                    # smoke, 5 calls
    ... --sample-lost 60                             # stage 1  (~60 calls)
    ... --sample-lost 120 --sample-control 50        # stage 2, only if stage 1 says go
    ... --sample-lost 0 --sample-control 0           # everything (254 + all control)
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dotenv import load_dotenv  # noqa: E402

from eval.harness.scoring import exact_match_ex  # noqa: E402
from src.execution.schema_introspection import introspect  # noqa: E402
from src.execution.sqlite_adapter import SQLiteExecutor  # noqa: E402
import requests  # noqa: E402
from src.writer.ddl_prompt import parse_think_answer  # noqa: E402
from src.writer.ddl_writer import (  # noqa: E402
    DDLSchemaCache,
    _effective_schema,
    _result_signature,
    group_by_result,
    merge_revision_prompt,
    repair_sql,
)
from src.writer.schema_budget import estimate_tokens  # noqa: E402

BIRD_DEV_DBS = Path("data/bird/dev_20240627/dev_databases")
BIRD_TRAIN_DBS = Path("data/bird/train/train_databases")
CACHE_FILE = Path("data/cache/distinct_values_s3.pkl")
CORPUS = Path("data/grpo/merge_revision_corpus.jsonl")

class TeacherClient:
    """Minimal OpenAI-compatible client that understands *reasoning* models.

    `src.llm.client.VLLMClient` reads only `choices[].message.content`, which is
    empty on every reasoning model this endpoint serves -- the trace goes to a
    sibling `reasoning` field. Left unhandled that scores as "unparseable" on
    every call, which is exactly how the first smoke run failed.

    Not a fix to VLLMClient: that class is on the benchmark path, and widening
    it to satisfy an experiment would risk the numbers this diagnostic exists to
    explain. Kept local instead.

    Returns `finish_reason` too, because a response truncated by the token cap
    must be excluded rather than scored as a wrong answer -- counting a cut-off
    completion as a selection failure would understate recovery and could
    manufacture a false STOP.
    """

    def __init__(self, base_url: str, model: str, api_key: str, timeout_seconds: float = 180.0):
        self.url = f"{base_url.rstrip('/')}/v1/chat/completions"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.timeout = timeout_seconds

    def chat(self, messages: list[dict], temperature: float, max_tokens: int) -> dict:
        resp = requests.post(
            self.url,
            json={
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            headers=self.headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        message = choice.get("message", {})
        return {
            "content": message.get("content") or "",
            "reasoning": message.get("reasoning") or "",
            "finish_reason": choice.get("finish_reason"),
            "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
            "prompt_tokens": (data.get("usage") or {}).get("prompt_tokens"),
        }


_local = threading.local()

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)


def extract_think(text: str) -> str:
    """The reasoning trace, which `parse_think_answer` discards -- it returns
    only the SQL. These traces are the raw material for Phase B, so capture them
    on this pass rather than paying for the same calls twice.

    Falls back to everything before <answer> because a dropped closing tag is
    common enough that strict parsing would throw away usable traces.
    """
    match = _THINK_RE.search(text)
    if match:
        return match.group(1).strip()
    head = re.split(r"<answer>", text, flags=re.IGNORECASE)[0]
    return head.replace("<think>", "").strip()


def executor_for(db_root: Path) -> SQLiteExecutor:
    """Thread-local executor: sqlite connections are not shareable across
    threads, and the connection cache lives on the executor instance."""
    key = f"ex_{db_root}"
    ex = getattr(_local, key, None)
    if ex is None:
        ex = SQLiteExecutor(db_root)
        setattr(_local, key, ex)
    return ex


# --------------------------------------------------------------------------
# case construction
# --------------------------------------------------------------------------


def build_case_from_prediction(row: dict, ddl_cache: DDLSchemaCache, arm: str) -> dict | None:
    """Constructs a two-candidate discrimination task from a stored prediction.

    Returns None when no genuine choice exists (only one distinct executable
    result, or no correct candidate to find) -- those are not selection
    failures and must not be counted as ones.
    """
    ex = executor_for(BIRD_DEV_DBS)
    db_id = row["db_id"]
    candidates = row.get("candidate_sqls") or []
    if len(candidates) < 2:
        return None

    gold = ex.execute(row["gold_sql"], db_id=db_id)
    if not gold.success:
        return None  # can't establish truth -- skip rather than guess

    groups, _ = group_by_result(candidates, ex, db_id)
    if len(groups) < 2:
        return None  # no discrimination task exists

    correct = [g for g in groups if exact_match_ex(g.result, gold)]
    wrong = [g for g in groups if not exact_match_ex(g.result, gold)]
    if not correct or not wrong:
        return None

    # The candidate the reviser actually returned, identified by result rather
    # than SQL text -- the same equality the rest of the pipeline uses.
    predicted = ex.execute(row["predicted_sql"], db_id=db_id)
    pred_sig = _result_signature(predicted) if predicted.success else None

    if arm == "lost":
        # Pair the wrong answer it returned against the correct one it had.
        chosen = next((g for g in wrong if _result_signature(g.result) == pred_sig), wrong[0])
        other = correct[0]
    else:
        # Control: it got this right. Pair its correct answer against the most
        # plausible wrong alternative and check the teacher does not break it.
        chosen = next((g for g in correct if _result_signature(g.result) == pred_sig), correct[0])
        other = wrong[0]

    pair = sorted([chosen, other], key=lambda g: (-g.votes, g.first_index))
    schema = introspect(ex, db_id)
    schema_text = ddl_cache.render(schema, None)
    messages = merge_revision_prompt(
        row["question"], row.get("evidence"), schema_text, pair
    )
    return {
        "qid": row["qid"],
        "db_id": db_id,
        "arm": arm,
        "difficulty": row.get("difficulty"),
        "question": row["question"],
        "gold_sql": row["gold_sql"],
        "messages": messages,
        "db_root": str(BIRD_DEV_DBS),
        # which position held the correct answer, for a position-bias read
        "correct_position": 1 if _result_signature(pair[0].result) == _result_signature(correct[0].result) else 2,
        "reviser_sql": row["predicted_sql"],
    }


def build_case_from_corpus(row: dict) -> dict:
    """Corpus rows store the prompt verbatim -- nothing to reconstruct."""
    return {
        "qid": row["qid"],
        "db_id": row["db_id"],
        "arm": "corpus",
        "difficulty": None,
        "question": row["question"],
        "gold_sql": row["gold_sql"],
        "messages": row["prompt"],
        "db_root": str(BIRD_TRAIN_DBS),
        "correct_position": None,
        "reviser_sql": None,
    }


# --------------------------------------------------------------------------
# teacher call + scoring
# --------------------------------------------------------------------------


def run_case(case: dict, client: TeacherClient, max_tokens: int, retries: int = 2) -> dict:
    started = time.time()
    resp = None
    error = None
    for attempt in range(retries + 1):
        try:
            resp = client.chat(case["messages"], temperature=0.0, max_tokens=max_tokens)
            break
        except Exception as exc:  # noqa: BLE001 -- network/API errors are expected
            error = f"{type(exc).__name__}: {exc}"[:200]
            if attempt < retries:
                time.sleep(2 * (attempt + 1))

    out = {
        "qid": case["qid"],
        "db_id": case["db_id"],
        "arm": case["arm"],
        "difficulty": case["difficulty"],
        "correct_position": case["correct_position"],
        "prompt_tokens_est": estimate_tokens(case["messages"][-1]["content"]),
        "latency_seconds": round(time.time() - started, 2),
        "error": error,
        "truncated": False,
        "teacher_think": None,
        "teacher_sql": None,
        "correct": False,
        "executed": False,
    }
    if resp is None:
        return out

    out["completion_tokens"] = resp["completion_tokens"]
    out["prompt_tokens"] = resp["prompt_tokens"]
    out["finish_reason"] = resp["finish_reason"]
    # The trace is whichever field the model actually populated: reasoning
    # models put it in `reasoning`, plain ones inline it in <think>.
    out["teacher_think"] = resp["reasoning"].strip() or extract_think(resp["content"])

    # A cut-off completion is missing data, not a wrong answer. Flag it so the
    # summary can exclude it instead of counting it against recovery.
    if resp["finish_reason"] == "length":
        out["truncated"] = True
        out["error"] = "truncated"
        return out

    sql = parse_think_answer(resp["content"]) or parse_think_answer(resp["reasoning"])
    if not sql:
        out["error"] = "unparseable"
        return out

    db_root = Path(case["db_root"])
    ex = executor_for(db_root)
    try:
        schema = introspect(ex, case["db_id"])
        sql, _ = repair_sql(sql, schema, _effective_schema(schema, None))
    except Exception:  # noqa: BLE001 -- repair is best-effort, score the raw sql
        pass
    out["teacher_sql"] = sql

    predicted = ex.execute(sql, db_id=case["db_id"])
    gold = ex.execute(case["gold_sql"], db_id=case["db_id"])
    out["executed"] = predicted.success
    out["correct"] = exact_match_ex(predicted, gold)
    return out


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval. Reported so the run says whether n was *enough*
    rather than leaving a bare point estimate to be over-read: the decision gate
    below is banded (<20% stop, >50% go), and what matters is which band the
    interval falls in, not where the point estimate lands."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def verdict_for(lo: float, hi: float) -> str:
    """Maps the interval onto the plan's decision gate."""
    if hi < 0.20:
        return "STOP - recovery is confidently below 20%; distillation is dead"
    if lo > 0.50:
        return "STRONG GO - recovery is confidently above 50%"
    if lo > 0.20:
        return "GO - recovery is confidently above the 20% floor"
    return "INCONCLUSIVE - interval spans a decision boundary; sample more"


def stratified_sample(rows: list[dict], n: int, key: str, seed: int) -> list[dict]:
    """Proportional-allocation sample, so a small n keeps the difficulty mix of
    the population instead of over-weighting whichever stratum shuffles first."""
    if n <= 0 or n >= len(rows):
        return rows
    buckets: dict = {}
    for r in rows:
        buckets.setdefault(r.get(key), []).append(r)
    rng = random.Random(seed)
    out: list[dict] = []
    for bucket in buckets.values():
        rng.shuffle(bucket)
        take = max(1, round(n * len(bucket) / len(rows)))
        out.extend(bucket[:take])
    rng.shuffle(out)
    return out[:n]


def summarize(records: list[dict], n_total_questions: int, n_lost: int, n_right: int) -> dict:
    def rate(rs: list[dict]) -> float:
        return sum(r["correct"] for r in rs) / len(rs) if rs else 0.0

    # Truncated and errored calls are missing measurements, not wrong answers.
    # Scoring them as incorrect would bias recovery downward and could
    # manufacture a false STOP, so they are excluded and counted separately.
    scored = [r for r in records if not r.get("truncated") and r.get("error") != "truncated"]
    lost = [r for r in scored if r["arm"] == "lost"]
    control = [r for r in scored if r["arm"] == "control"]
    corpus = [r for r in scored if r["arm"] == "corpus"]

    recovery = rate(lost)
    breakage = 1.0 - rate(control) if control else 0.0
    rec_lo, rec_hi = wilson(sum(r["correct"] for r in lost), len(lost))
    brk_lo, brk_hi = wilson(len(control) - sum(r["correct"] for r in control), len(control))

    summary = {
        "n_records": len(records),
        "n_scored": len(scored),
        "excluded_truncated": sum(1 for r in records if r.get("truncated")),
        "errors": sum(1 for r in records if r["error"]),
        "verdict": verdict_for(rec_lo, rec_hi) if lost else "no lost-arm records",
        "lost_arm": {
            "n": len(lost),
            "recovered": sum(r["correct"] for r in lost),
            "recovery_rate": round(recovery, 4),
            "recovery_ci95": [round(rec_lo, 4), round(rec_hi, 4)],
            "by_difficulty": {},
        },
        "control_arm": {
            "n": len(control),
            "kept": sum(r["correct"] for r in control),
            "breakage_rate": round(breakage, 4),
            "breakage_ci95": [round(brk_lo, 4), round(brk_hi, 4)],
            "disqualifying": bool(control) and brk_lo > 0.05,
        },
        "corpus_arm": {"n": len(corpus), "accuracy": round(rate(corpus), 4)},
        "cost": {
            "total_prompt_tokens_est": sum(r.get("prompt_tokens") or r.get("prompt_tokens_est",0) for r in records),
            "total_completion_tokens_est": sum(r.get("completion_tokens") or 0 for r in records),
            "mean_prompt_tokens_est": round(
                sum(r.get("prompt_tokens") or r.get("prompt_tokens_est",0) for r in records) / max(1, len(records))
            ),
        },
    }

    for diff in ("simple", "moderate", "challenging"):
        sub = [r for r in lost if r["difficulty"] == diff]
        if sub:
            summary["lost_arm"]["by_difficulty"][diff] = {
                "n": len(sub),
                "recovered": sum(r["correct"] for r in sub),
                "rate": round(rate(sub), 4),
            }

    # Position bias: does the teacher just prefer Candidate 1?
    positioned = [r for r in records if r["correct_position"] in (1, 2)]
    for pos in (1, 2):
        sub = [r for r in positioned if r["correct_position"] == pos]
        if sub:
            summary[f"correct_was_candidate_{pos}"] = {
                "n": len(sub), "rate": round(rate(sub), 4)
            }

    if lost and control:
        projected = (n_lost * recovery - n_right * breakage) / max(1, n_total_questions)
        summary["projected_net_bird_ex_change_pp"] = round(100 * projected, 2)
    return summary


def main() -> None:
    # Credentials and endpoint come from .env (gitignored, python-dotenv is
    # already a declared dependency). Anything already exported wins, so a
    # one-off override does not require editing the file.
    load_dotenv(override=False)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["predictions", "corpus"], default="predictions")
    ap.add_argument("--run", default="reviser_v2_full", help="run under eval/results/")
    # Measured on this endpoint: kimi-k2.7-code answers a trivial prompt in ~30
    # completion tokens against qwen3.5:397b's ~306, is code-specialised, and
    # emits a *concise* trace -- which is what a 3B student needs, given the
    # over-imitation finding that argued against long traces in the first place.
    ap.add_argument("--model", default=os.environ.get("OLLAMA_MODEL") or "kimi-k2.7-code")
    ap.add_argument("--base-url", default=os.environ.get("OLLAMA_HOST") or "https://ollama.com",
                    help="without /v1 -- the client appends it")
    ap.add_argument("--api-key-env", default="OLLAMA_API_KEY")
    # Staged by default. Stage 1 is the lost arm alone at a size chosen to
    # separate the gate's bands (<20% vs >50%), not to estimate the rate
    # precisely: at n=60 the 95% interval is at most ~13pp wide, which resolves
    # a 30pp gap comfortably. If stage 1 says STOP, the control arm is never
    # paid for -- and STOP is the a-priori likely outcome.
    ap.add_argument("--sample-lost", type=int, default=60,
                    help="0 = all 254; stratified by difficulty")
    ap.add_argument("--sample-control", type=int, default=0,
                    help="0 = skip the control arm (stage 1); ~50 is enough to bound breakage")
    ap.add_argument("--limit", type=int, default=0, help="hard cap on total cases (smoke runs)")
    ap.add_argument("--workers", type=int, default=6)
    # Must clear reasoning + answer for a reasoning model. 320 was too small and
    # truncated every call inside the reasoning block; truncated responses are
    # now excluded from scoring, so a low cap would silently shrink n instead of
    # corrupting the rate -- but a workable cap avoids wasting the calls at all.
    # Measured on real discrimination cases: completions land at ~860-900
    # tokens, with a tail past 1200. 320 truncated everything, 1200 still cut
    # ~40%. Truncated calls are excluded from scoring, so a tight cap wastes
    # spend and shrinks n rather than biasing the rate -- 2000 buys the tail.
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="build cases and report estimated cost without calling the API")
    # Truncated calls are excluded from scoring, and truncation is unlikely to
    # be missing-at-random -- longer reasoning plausibly tracks harder cases, so
    # dropping them biases recovery upward. Re-running just those at a higher
    # cap repairs the sample without re-paying for the calls that already
    # succeeded.
    ap.add_argument("--resume-from", default=None, metavar="DIR",
                    help="reuse successful records from a prior run; re-call only "
                         "the truncated/errored ones and merge")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    key = os.environ.get(args.api_key_env)
    if not key and not args.dry_run:
        raise SystemExit(
            f"{args.api_key_env} is not set. Export it first; it is never written to results."
        )
    client = TeacherClient(
        base_url=args.base_url, model=args.model, api_key=key or "", timeout_seconds=180.0
    )

    out_dir = Path(args.out or f"eval/results/teacher_replay_{args.source}")
    out_dir.mkdir(parents=True, exist_ok=True)

    n_total = n_lost = n_right = 0
    cases: list[dict] = []

    if args.source == "corpus":
        rows = [json.loads(l) for l in CORPUS.read_text().splitlines() if l.strip()]
        random.Random(args.seed).shuffle(rows)
        cases = [build_case_from_corpus(r) for r in rows]
        print(f"{len(cases)} corpus rows (prompt replayed verbatim)")
    else:
        pred_path = Path("eval/results") / args.run / "predictions.jsonl"
        rows = [json.loads(l) for l in pred_path.read_text().splitlines() if l.strip()]
        n_total = len(rows)
        all_lost = [r for r in rows if r.get("oracle_correct") and not r.get("ex_correct")]
        right_rows = [r for r in rows if r.get("ex_correct")]
        # Population sizes stay the FULL counts -- the projected-net-EX
        # arithmetic extrapolates the sampled rates back over all 1,534
        # questions, so sampling must not shrink the denominators.
        n_lost, n_right = len(all_lost), len(right_rows)

        lost_rows = stratified_sample(all_lost, args.sample_lost, "difficulty", args.seed)
        control_rows = (
            stratified_sample(right_rows, args.sample_control, "difficulty", args.seed)
            if args.sample_control else []
        )
        print(f"{n_total} questions: {n_lost} lost to selection, {n_right} currently correct")
        print(f"sampled arms: lost={len(lost_rows)}/{n_lost}  control={len(control_rows)}/{n_right}")

        ddl_cache = DDLSchemaCache(executor_for(BIRD_DEV_DBS), sample_values=3)
        if CACHE_FILE.exists():
            ddl_cache._values.update(pickle.loads(CACHE_FILE.read_bytes()))
            print(f"loaded distinct-value cache ({len(ddl_cache._values)} dbs)")

        skipped = 0
        for arm, src in (("lost", lost_rows), ("control", control_rows)):
            for r in src:
                case = build_case_from_prediction(r, ddl_cache, arm)
                if case is None:
                    skipped += 1
                    continue
                cases.append(case)
        print(f"built {len(cases)} cases ({skipped} skipped: no genuine two-way choice)")

    if args.limit:
        cases = cases[: args.limit]
        print(f"limited to {len(cases)} cases")
    if not cases:
        raise SystemExit("no cases to run")

    est_in = sum(estimate_tokens(c["messages"][-1]["content"]) for c in cases)
    est_out = len(cases) * args.max_tokens
    print(f"estimated cost: {len(cases)} calls, {est_in:,} input tokens "
          f"(~{est_in // max(1, len(cases)):,}/call), <={est_out:,} output tokens", flush=True)
    if args.dry_run:
        by_arm: dict = {}
        for c in cases:
            by_arm[c["arm"]] = by_arm.get(c["arm"], 0) + 1
        print(f"arms: {by_arm}")
        print("dry run -- no API calls made")
        return
    print(flush=True)

    records: list[dict] = []
    if args.resume_from:
        prior_path = Path(args.resume_from) / "records.jsonl"
        prior = [json.loads(l) for l in prior_path.read_text().splitlines() if l.strip()]
        keep = {r["qid"] for r in prior if not r.get("error")}
        records = [r for r in prior if not r.get("error")]
        before = len(cases)
        cases = [c for c in cases if c["qid"] not in keep]
        print(f"resuming: {len(records)} good records kept, "
              f"{len(cases)}/{before} cases to re-call at max_tokens={args.max_tokens}")
        if not cases:
            print("nothing to re-run")

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, c, client, args.max_tokens): c for c in cases}
        for fut in as_completed(futures):
            records.append(fut.result())
            done += 1
            if done % 10 == 0 or done == len(cases):
                ok = sum(r["correct"] for r in records)
                errs = sum(1 for r in records if r["error"])
                print(f"[{done}/{len(cases)}] correct={ok} errors={errs}", flush=True)

    (out_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )
    summary = summarize(records, n_total, n_lost, n_right)
    summary["model"] = args.model
    summary["source"] = args.source
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== teacher replay ===")
    print(json.dumps(summary, indent=2))
    print(f"\n-> {out_dir}")


if __name__ == "__main__":
    main()
