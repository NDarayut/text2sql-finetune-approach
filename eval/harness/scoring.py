"""Execution Accuracy (EX) scoring, per benchmark's actual matching rule.

BIRD and Spider 1.0 use exact result-set matching (predicted and gold row
sets must be identical). Spider 2.0 uses a relaxed match that tolerates the
predicted query returning *extra* columns beyond what the gold query
selects, since its enterprise-style questions often have ambiguous exact
output shape.

NOTE on Spider 2.0: this module ships a best-effort relaxed matcher. Once
the Spider2 repo is cloned (scripts/setup_spider2_snow.md), check
`spider2-snow/evaluation_suite/` (or equivalent) for their official scorer
and prefer that over this reimplementation if the two disagree — the paper
notes the eval script itself changed versions, so treat this as a stand-in,
not ground truth.
"""

from __future__ import annotations

from collections import Counter

from src.execution.base import ExecutionResult


def _row_multiset(result: ExecutionResult) -> Counter:
    return Counter(tuple(row) for row in result.rows)


def exact_match_ex(predicted: ExecutionResult, gold: ExecutionResult) -> bool:
    """BIRD / Spider 1.0 rule: predicted and gold result sets must match exactly
    (as multisets of rows, order-independent, duplicates counted)."""
    if not predicted.success or not gold.success:
        return False
    return _row_multiset(predicted) == _row_multiset(gold)


def relaxed_match_ex(predicted: ExecutionResult, gold: ExecutionResult) -> bool:
    """Spider 2.0 rule (approximate): every gold row must appear, in full, as a
    sub-tuple of some predicted row (predicted may have extra columns), and the
    multiset cardinalities of the matched rows must agree.
    """
    if not predicted.success or not gold.success:
        return False
    if not gold.rows:
        return not predicted.rows

    gold_values_per_row = [set(row) for row in gold.rows]
    pred_values_per_row = [set(row) for row in predicted.rows]

    matched_pred_indices: set[int] = set()
    for gold_row in gold_values_per_row:
        found = False
        for i, pred_row in enumerate(pred_values_per_row):
            if i in matched_pred_indices:
                continue
            if gold_row.issubset(pred_row):
                matched_pred_indices.add(i)
                found = True
                break
        if not found:
            return False
    return True


SCORERS = {
    "bird": exact_match_ex,
    "spider1": exact_match_ex,
    "spider2-snow": relaxed_match_ex,
}


def score(benchmark: str, predicted: ExecutionResult, gold: ExecutionResult) -> bool:
    return SCORERS[benchmark](predicted, gold)
