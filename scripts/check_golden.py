# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
"""Compare a `rokaiko-lb-run --dump` file with a committed golden fixture (stdlib only).

The golden fixtures in testdata/littlebit/ hold the NumPy float64 reference's
top-16 logits and logsumexp for each position (made with ref_forward.py --save).

  python3 -I scripts/check_golden.py <dump.json> <golden.json> [--tol T]

--tol raises both tolerances, for the tensor-unit prefill path, which rounds
activations to half precision (docs/LITTLEBIT.md, LB-2b). Greedy tokens must
match exactly at any tolerance.
"""

from __future__ import annotations

import json
import sys

LOGIT_TOL = 1e-3   # absolute, in logit units; the engine is ~5e-5 from the reference
LSE_TOL = 1e-3


def main() -> None:
    global LOGIT_TOL, LSE_TOL
    if len(sys.argv) == 5 and sys.argv[3] == "--tol":
        LOGIT_TOL = LSE_TOL = float(sys.argv[4])
    elif len(sys.argv) != 3:
        raise SystemExit(__doc__)
    d = json.load(open(sys.argv[1]))
    g = json.load(open(sys.argv[2]))
    errors = []
    if d["prompt_ids"] != g["prompt_ids"]:
        errors.append("prompt tokenization differs from the fixture")
    if d["generated_ids"] != g["generated_ids"]:
        first = next((i for i, (a, b) in enumerate(zip(d["generated_ids"], g["generated_ids"])) if a != b), None)
        errors.append(f"greedy tokens differ (first at step {first})")
    if len(d["positions"]) != len(g["positions"]):
        errors.append("position count differs")
    worst_logit = worst_lse = 0.0
    for pd, pg in zip(d["positions"], g["positions"]):
        ref = {t: v for t, v in pg["top"]}
        for t, v in pd["top"]:
            if t in ref:
                worst_logit = max(worst_logit, abs(v - ref[t]))
        worst_lse = max(worst_lse, abs(pd["lse"] - pg["lse"]))
    if worst_logit > LOGIT_TOL:
        errors.append(f"logit diff {worst_logit:.2e} > {LOGIT_TOL}")
    if worst_lse > LSE_TOL:
        errors.append(f"logsumexp diff {worst_lse:.2e} > {LSE_TOL}")
    print(f"max logit diff {worst_logit:.2e}, max logsumexp diff {worst_lse:.2e}, "
          f"{len(d['generated_ids'])} greedy tokens")
    for e in errors:
        print("  " + e)
    print("PASS" if not errors else "FAIL")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
