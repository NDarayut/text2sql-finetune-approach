"""compare_pandas_table / compare_multi_pandas_table, extracted verbatim from
xlang-ai/Spider2's spider2-lite/evaluation_suite/evaluate.py (see
README_VENDORED.md) into their own side-effect-free module.

Why a separate copy rather than importing evaluate.py directly: that module
does `sys.stdout = TeeOutput("log.txt")` at import time -- fine for a one-shot
CLI invocation (scripts/eval_spider2_lite_local.py runs it via subprocess,
which isolates that), but importing it into scripts/run_spider2_lite_local.py
would hijack the *running benchmark's* stdout globally, mid-run, from a
worker thread. This file is nothing but the two comparison functions, so the
live runner can score every question against the official gold exec_result/
the same way the offline grader does, instead of being blind on the ~111/135
questions that ship no gold_sql text.

Not reimplemented from a description -- copied -- so a divergence between
this and scripts/eval_spider2_lite_local.py's subprocess call to the real
evaluate.py would be a copy-paste bug to fix, not two independent readings
of the same spec drifting apart.
"""

from __future__ import annotations

import math

import pandas as pd


def compare_pandas_table(pred: pd.DataFrame, gold: pd.DataFrame, condition_cols=None, ignore_order: bool = False) -> int:
    tolerance = 1e-2

    def normalize(value):
        if pd.isna(value):
            return 0
        return value

    def vectors_match(v1, v2, tol=tolerance, ignore_order_=False):
        v1 = [normalize(x) for x in v1]
        v2 = [normalize(x) for x in v2]

        if ignore_order_:
            v1 = sorted(v1, key=lambda x: (x is None, str(x), isinstance(x, (int, float))))
            v2 = sorted(v2, key=lambda x: (x is None, str(x), isinstance(x, (int, float))))

        if len(v1) != len(v2):
            return False

        for a, b in zip(v1, v2):
            if pd.isna(a) and pd.isna(b):
                continue
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if not math.isclose(float(a), float(b), abs_tol=tol):
                    return False
            elif a != b:
                return False
        return True

    if condition_cols:
        if not isinstance(condition_cols, (list, tuple)):
            condition_cols = [condition_cols]
        gold_cols = gold.iloc[:, condition_cols]
    else:
        gold_cols = gold

    pred_cols = pred
    t_gold_list = gold_cols.transpose().values.tolist()
    t_pred_list = pred_cols.transpose().values.tolist()
    score = 1

    for gold_vector in t_gold_list:
        if not any(vectors_match(gold_vector, pred_vector, ignore_order_=ignore_order) for pred_vector in t_pred_list):
            score = 0
            break

    return score


def compare_multi_pandas_table(pred: pd.DataFrame, multi_gold, multi_condition_cols=None, multi_ignore_order=False) -> int:
    if not multi_gold:
        return 0

    if multi_condition_cols in (None, [], [[]], [None]):
        multi_condition_cols = [[] for _ in range(len(multi_gold))]
    elif len(multi_gold) > 1 and not all(isinstance(sublist, list) for sublist in multi_condition_cols):
        multi_condition_cols = [multi_condition_cols for _ in range(len(multi_gold))]

    multi_ignore_order = [multi_ignore_order for _ in range(len(multi_gold))]

    for i, gold in enumerate(multi_gold):
        if compare_pandas_table(pred, gold, multi_condition_cols[i], multi_ignore_order[i]):
            return 1
    return 0
