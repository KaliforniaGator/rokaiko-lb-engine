# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
"""Map a LittleBit checkpoint's tensors from its safetensors header (LB-0).

Usage: python3 -I scripts/inspect_checkpoint.py [repo] [revision]
"""

from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lbfmt import QWEN3_PROJECTIONS, RemoteSafetensors, eff_bits  # noqa: E402

REPO = "LittleBitLLM/littlebit-qwen3-8b-0.55bpw"
REVISION = "6b2c47aa9707e624e2e737d16d64a66be8090ae9"

LAYER_SUFFIXES = {
    "U_packed", "U_shape", "V_packed", "V_shape", "U_R_packed", "U_R_shape", "V_R_packed", "V_R_shape",
    "u1", "u2", "v1", "v2", "u1_R", "u2_R", "v1_R", "v2_R",
    "_eff_bit_actual", "_eff_bit_target", "_split_dim_final",
}


def nbytes(t: dict) -> int:
    a, b = t["data_offsets"]
    return b - a


def main() -> None:
    repo = sys.argv[1] if len(sys.argv) > 1 else REPO
    rev = sys.argv[2] if len(sys.argv) > 2 else REVISION
    st = RemoteSafetensors(repo, rev)
    print(f"{repo}@{rev}: {len(st.tensors)} tensors, header {st.header_bytes} bytes, metadata {st.metadata}")

    layers = sorted({int(m.group(1)) for k in st.tensors if (m := re.match(r"model\.layers\.(\d+)\.", k))})
    print(f"decoder layers: {len(layers)} ({layers[0]}..{layers[-1]})")

    # Every quantized projection must carry exactly the expected tensor set.
    shapes: dict[str, set] = collections.defaultdict(set)
    problems = []
    for i in layers:
        for proj in QWEN3_PROJECTIONS:
            p = f"model.layers.{i}.{proj}"
            have = {k[len(p) + 1:] for k in st.tensors if k.startswith(p + ".")}
            if have != LAYER_SUFFIXES:
                problems.append(f"{p}: missing {sorted(LAYER_SUFFIXES - have)} extra {sorted(have - LAYER_SUFFIXES)}")
                continue
            U = st.info(f"{p}.U_packed")["shape"]
            V = st.info(f"{p}.V_packed")["shape"]
            assert st.info(f"{p}.U_R_packed")["shape"] == U and st.info(f"{p}.V_R_packed")["shape"] == V
            d_out = st.info(f"{p}.u1")["shape"][1]
            r = st.info(f"{p}.u2")["shape"][1]
            d_in = st.info(f"{p}.v2")["shape"][1]
            assert U == [d_out, (r + 31) // 32] and V == [r, (d_in + 31) // 32], (p, U, V, d_out, r, d_in)
            shapes[proj].add((d_out, d_in, r))
    for pr in problems:
        print("PROBLEM", pr)

    print("\nprojection        d_out  d_in   rank  U words  pad bits  stored BPW  paper-count BPW")
    for proj in QWEN3_PROJECTIONS:
        for d_out, d_in, r in sorted(shapes[proj]):
            # The training code counts the latent scale once (v1*u2 fused) per path.
            paper = (r * 2 * (d_out + d_in + 16) + 32 * (d_out + d_in)) / (d_out * d_in)
            print(f"{proj:17s} {d_out:5d} {d_in:5d} {r:6d} {(r + 31) // 32:8d} {(-r) % 32:9d} "
                  f"{eff_bits(d_out, d_in, r, True):11.4f} {paper:16.4f}")

    # Bytes by role.
    cat = collections.Counter()
    for k, t in st.tensors.items():
        if k.endswith("_packed"):
            cat["packed sign factors (I32)"] += nbytes(t)
        elif re.search(r"\.(u1|u2|v1|v2)(_R)?$", k):
            cat["LittleBit scale vectors (BF16)"] += nbytes(t)
        elif k in ("model.embed_tokens.weight", "lm_head.weight"):
            cat[f"{k} (BF16)"] += nbytes(t)
        elif k.endswith("norm.weight"):
            cat["norm weights (BF16)"] += nbytes(t)
        else:
            cat["metadata scalars/shapes"] += nbytes(t)
    total = sum(cat.values())
    print(f"\nbytes by role (total {total / 1e9:.3f} GB):")
    for k, v in cat.most_common():
        print(f"  {k:36s} {v / 1e6:10.1f} MB  {100 * v / total:5.1f}%")
    print("PASS" if not problems else "FAIL")


if __name__ == "__main__":
    main()
