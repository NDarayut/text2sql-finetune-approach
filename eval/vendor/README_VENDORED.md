# Vendored from taoyds/test-suite-sql-eval

Copied 10 Aug 2026 from https://github.com/taoyds/test-suite-sql-eval
(commit at clone time; Apache 2.0, see LICENSE in this directory).

This is the official evaluation toolkit behind the Spider/SParC/CoSQL
leaderboards (yale-lily.github.io/spider) since Oct 2020 — it computes:

- **Exact Set Match** — the original component-based metric (SELECT/WHERE/
  GROUP BY/etc. compared as sets, order-independent within a clause), broken
  down by hardness (easy/medium/hard/extra hard).
- **Test-suite execution accuracy** — execution accuracy against *multiple*
  synthetically perturbed database instances per schema, not one. This is
  what fixes single-instance EX's known failure mode: two semantically
  different queries can coincidentally return identical rows on one small
  dev database just because that instance's data doesn't happen to
  distinguish them.

Vendored rather than reimplemented so our numbers use the *actual* leaderboard
methodology (value plugging, NULL/float handling, column-order permutation
tolerance in exec comparison, etc.) rather than a reimplementation that could
silently diverge from it. Not modified from upstream — see
`scripts/eval_spider1_official.py` in the repo root for the harness that
converts our predictions.jsonl into this tool's gold/predict file format and
invokes it.

The test-suite databases themselves (too large to vendor here, ~4.9GB) live at
`data/spider1/test_suite_database/`, downloaded from the link in this
directory's `README.md`.
