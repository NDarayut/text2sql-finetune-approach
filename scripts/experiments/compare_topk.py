"""Paired comparison of two BIRD dev runs that differ only in --top-k-groups.

The headline EX difference between two runs is not by itself evidence about
top_k, because the writer samples n=8 at temperature 0.8: two runs of the
*same* configuration disagree on individual questions. This script separates
the signal from that noise in three ways.

1. It restricts the paired analysis to the questions where top_k could
   possibly matter -- those with >=3 result groups. Questions with 1 or 2
   groups render an identical prompt under k=2 and k=3 (verified byte-identical
   in ddl_writer.merge_revision_prompt), so any disagreement there is pure
   sampling noise and is reported separately as a noise floor.

2. It reports discordant pairs (fixed / broken) rather than a difference of
   means, and runs an exact binomial test on them -- McNemar's test, which is
   the correct paired test for two binary-outcome runs over the same items.

3. It reports the same statistics on the >=3-group and <=2-group populations
   side by side. The second is a control: a real top_k effect must show up in
   the affected population and NOT in the unaffected one. If both move by
   similar amounts, the run difference is noise, not top_k.
"""

from __future__ import annotations

import argparse
import json
import re
from math import comb
from pathlib import Path

GROUPS_RE = re.compile(r"csc:sampled\d+/\d+:groups(\d+):")


def load(run: str) -> dict:
    path = Path("eval/results") / run / "predictions.jsonl"
    return {r["qid"]: r for r in map(json.loads, path.open())}


def n_groups(record: dict) -> int:
    for trace in record.get("stage_trace", []):
        match = GROUPS_RE.search(trace)
        if match:
            return int(match.group(1))
    return 0


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial p at p=0.5 -- McNemar over the discordant pairs.

    Written out rather than pulled from scipy because it is six lines and this
    repo's eval path has no scipy dependency.
    """
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def report(label: str, base: dict, new: dict, qids: list[str]) -> dict:
    fixed = [q for q in qids if not base[q]["ex_correct"] and new[q]["ex_correct"]]
    broken = [q for q in qids if base[q]["ex_correct"] and not new[q]["ex_correct"]]
    b, n_ = len(broken), len(fixed) + len(broken)
    p = binom_two_sided(len(fixed), n_)
    base_ex = sum(base[q]["ex_correct"] for q in qids) / max(1, len(qids))
    new_ex = sum(new[q]["ex_correct"] for q in qids) / max(1, len(qids))
    print(f"\n--- {label}  (n={len(qids)})")
    print(f"    baseline EX {base_ex*100:5.1f}%   ->   new EX {new_ex*100:5.1f}%"
          f"   ({(new_ex-base_ex)*100:+.1f}pp)")
    print(f"    fixed  {len(fixed):4d}   broken {b:4d}   net {len(fixed)-b:+4d}"
          f"   discordant {n_}")
    print(f"    McNemar exact p = {p:.4f}")
    return {
        "label": label, "n": len(qids), "baseline_ex": base_ex, "new_ex": new_ex,
        "delta_pp": (new_ex - base_ex) * 100, "fixed": len(fixed), "broken": b,
        "mcnemar_p": p, "fixed_qids": fixed[:50], "broken_qids": broken[:50],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, help="run name at the lower top_k")
    ap.add_argument("--new", required=True, help="run name at the higher top_k")
    ap.add_argument("--out", default=None, help="write JSON summary here")
    args = ap.parse_args()

    base, new = load(args.baseline), load(args.new)
    shared = sorted(set(base) & set(new), key=lambda q: int(q) if q.isdigit() else 0)
    print(f"{args.baseline} vs {args.new}: {len(shared)} questions in common")

    # A question is "affected" when EITHER run found >=3 groups: the third
    # candidate only exists to be shown when it exists at all, and sampling
    # decides that independently in each run.
    affected = [q for q in shared if n_groups(base[q]) >= 3 or n_groups(new[q]) >= 3]
    unaffected = [q for q in shared if q not in set(affected)]

    out = {
        "baseline": args.baseline, "new": args.new, "n_shared": len(shared),
        "overall": report("OVERALL", base, new, shared),
        "affected": report("AFFECTED (>=3 groups: top_k can matter)", base, new, affected),
        "unaffected": report("UNAFFECTED (<=2 groups: NOISE FLOOR)", base, new, unaffected),
    }

    # Difficulty breakdown on the affected population only.
    print("\n--- affected population by difficulty")
    for diff in ["simple", "moderate", "challenging"]:
        qs = [q for q in affected if base[q].get("difficulty") == diff]
        if not qs:
            continue
        f = sum(1 for q in qs if not base[q]["ex_correct"] and new[q]["ex_correct"])
        b = sum(1 for q in qs if base[q]["ex_correct"] and not new[q]["ex_correct"])
        print(f"    {diff:12s} n={len(qs):4d}  fixed {f:3d}  broken {b:3d}  net {f-b:+3d}")

    a = out["affected"]
    lo, hi = wilson(a["fixed"], a["fixed"] + a["broken"])
    print(f"\n    Of discordant affected pairs, share that are fixes: "
          f"{a['fixed']}/{a['fixed']+a['broken']} "
          f"[{lo*100:.1f}%, {hi*100:.1f}%]  (50% = no effect)")

    print("\nRead: a real top_k effect shows a positive net in AFFECTED and a "
          "net near zero in UNAFFECTED.\nIf both are positive by similar "
          "amounts, the runs simply differ by sampling noise.")

    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
