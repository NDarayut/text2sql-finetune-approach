# Vendored from xlang-ai/Spider2

Copied 11 Aug 2026 from https://github.com/xlang-ai/Spider2
(`spider2-snow/evaluation_suite/`; see LICENSE at the root of that repo).

This is the official grading code for Spider2-Snow: given predicted SQL (or
predicted execution-result CSVs) and the released gold, it executes both
against the shared Snowflake warehouse and compares results (`condition_cols`
+ `ignore_order` per task, from `data/spider2/spider2-snow/evaluation_suite/
gold/spider2snow_eval.jsonl`) or diffs a submitted CSV directly against the
pre-computed gold result.

Vendored rather than reimplemented for the same reason as
`eval/vendor/README_VENDORED.md` (Spider1's test-suite toolkit): so our
number is the *actual* Spider2-Snow methodology, not our own reading of it.

Requires `snowflake_credential.json` (own account, see
`data/spider2/Snowflake_Guideline.md` -- request form + MFA setup, ~12h
turnaround) to run `evaluate.py --mode sql`; `--mode exec_result` only needs
locally-produced result CSVs, no live connection.

Not yet run against our system -- see docs/artifacts leaderboard/handoff docs
for status.
