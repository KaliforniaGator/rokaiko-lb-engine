# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
"""Validate one real LittleBit layer (LB-0 exit check).

1. Loads one projection from the checkpoint with Range reads and checks its
   internal consistency: shapes, padding bits, rank, stored effective bits.
   It also checks that the paper-form and bit-kernel-form forwards agree on
   real weights.
2. With --base, it reads the same projection from the original BF16 model and
   compares the reconstructed weight with it. If the bit order, sign mapping,
   or a transpose were wrong, the reconstruction would not correlate with the
   original. Wrong decodings are run as negative controls.

Usage:
  python3 -I scripts/validate_layer.py [--layer 0] [--proj self_attn.k_proj] [--base]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lbfmt  # noqa: E402
from lbfmt import RemoteSafetensors, load_linear  # noqa: E402

LB_REPO, LB_REV = "LittleBitLLM/littlebit-qwen3-8b-0.55bpw", "6b2c47aa9707e624e2e737d16d64a66be8090ae9"
BASE_REPO = "Qwen/Qwen3-8B"


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def rel_err(w_hat: np.ndarray, w: np.ndarray) -> float:
    return float(np.linalg.norm(w_hat - w) / np.linalg.norm(w))


def base_tensor(name: str, revision: str) -> np.ndarray:
    import json
    import urllib.request
    url = f"https://huggingface.co/{BASE_REPO}/resolve/{revision}/model.safetensors.index.json"
    req = urllib.request.Request(url, headers={"User-Agent": lbfmt.USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        shard = json.load(r)["weight_map"][name]
    return RemoteSafetensors(BASE_REPO, revision, shard).array(name).astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--proj", default="self_attn.k_proj")
    ap.add_argument("--base", action="store_true", help="compare with the original BF16 weights")
    ap.add_argument("--base-revision", default="main")
    args = ap.parse_args()

    st = RemoteSafetensors(LB_REPO, LB_REV)
    name = f"model.layers.{args.layer}.{args.proj}"
    lin = load_linear(st, name)  # unpack_signs rejects non-zero padding bits
    print(f"{name}: d_out={lin.d_out} d_in={lin.d_in} rank={lin.rank} residual={lin.residual is not None}")
    target = float(st.array(f"{name}._eff_bit_target"))
    print(f"  eff bits stored: actual={lin.eff_bit_actual:.4f} target={target:.4f}")

    for label, p in (("main", lin.main), ("residual", lin.residual)):
        neg = {k: int((getattr(p, k) < 0).sum()) for k in ("u1", "u2", "v1", "v2")}
        print(f"  {label}: frac(-1) U={np.mean(p.U < 0):.3f} V={np.mean(p.V < 0):.3f}; "
              f"negative scales {neg}; |u1| median {np.median(np.abs(p.u1)):.3g}")

    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, lin.d_in))
    y_paper, y_bits = lin.forward(x), lin.forward(x, bits=True)
    d = np.abs(y_paper - y_bits).max() / np.abs(y_paper).max()
    print(f"  paper form vs bit-kernel form, max rel diff: {d:.2e}")
    ok = d < 1e-9

    if args.base:
        w = base_tensor(f"{name}.weight", args.base_revision)
        if w.shape != (lin.d_out, lin.d_in):
            raise SystemExit(f"base shape {w.shape} != {(lin.d_out, lin.d_in)}")
        w_hat = lin.dense()
        w_main = lin.main.dense()
        print(f"  vs {BASE_REPO} BF16 weight:")
        print(f"    reconstruction (main+residual): cos={cos(w_hat, w):.4f} rel_err={rel_err(w_hat, w):.4f}")
        print(f"    main path only:                 cos={cos(w_main, w):.4f} rel_err={rel_err(w_main, w):.4f}")
        xa = rng.standard_normal((64, lin.d_in))
        print(f"    layer outputs on random x:      cos={cos(xa @ w_hat.T, xa @ w.T):.4f}")

        # Negative controls: each wrong decoding must lose the correlation.
        def flip_bits_within_words(s: np.ndarray) -> np.ndarray:  # MSB-first instead of LSB-first
            n = s.shape[1]
            pad = (-n) % 32
            t = np.concatenate([s, np.ones((s.shape[0], pad), dtype=s.dtype)], axis=1)
            t = t.reshape(s.shape[0], -1, 32)[:, :, ::-1].reshape(s.shape[0], -1)
            return t[:, :n]

        controls = {
            "MSB-first bit order": lambda p: lbfmt.Path_(flip_bits_within_words(p.U), flip_bits_within_words(p.V),
                                                         p.u1, p.u2, p.v1, p.v2),
            "V sign inverted (bit 1 = +1 on one factor)": lambda p: lbfmt.Path_(p.U, -p.V, p.u1, p.u2, p.v1, p.v2),
            "U rows shuffled": lambda p: lbfmt.Path_(p.U[rng.permutation(p.U.shape[0])], p.V,
                                                     p.u1, p.u2, p.v1, p.v2),
        }
        worst = 0.0
        for label, f in controls.items():
            wc = f(lin.main).dense() + f(lin.residual).dense()
            c = cos(wc, w)
            worst = max(worst, abs(c)) if "inverted" not in label else worst
            print(f"    control, {label:44s} cos={c:+.4f}")
        good = cos(w_hat, w)
        ok = ok and good > 0.5 and worst < 0.2
        print(f"  decoded cos {good:.4f} vs best wrong-order |cos| {worst:.4f}")

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
