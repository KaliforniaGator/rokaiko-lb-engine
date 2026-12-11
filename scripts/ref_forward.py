# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
"""Independent NumPy float64 forward pass of a LittleBit model (LB-1 oracle, LB-7 families).

Base architectures: qwen3 (per-head q/k RMSNorm), llama (no q/k norm, optional
Llama 3 RoPE scaling) and qwen2 (llama plus q/k/v biases); tied embeddings
use the embedding matrix as lm_head. Written from the paper and the standard
Hugging Face definitions of these architectures, not from the C++
engine or the SamsungLabs code. It runs the whole token sequence in a single
teacher-forced pass, with no KV cache, so it also checks the engine's
incremental decoding.

  python3 -I scripts/ref_forward.py <model.safetensors> <dump.json> [--save fixture.json]

<dump.json> comes from `rokaiko-lb-run --dump`. The script compares, at every
position, the engine's top-16 logits and logsumexp with the reference, and
checks that every greedy token is the reference argmax.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lbfmt import Path_, unpack_signs  # noqa: E402


class LocalSafetensors:
    def __init__(self, path: Path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        self.hdr = hdr
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.base = 8 + n

    def raw(self, name: str) -> np.ndarray:
        a, b = self.hdr[name]["data_offsets"]
        return self.mm[self.base + a:self.base + b]

    def array(self, name: str) -> np.ndarray:
        t = self.hdr[name]
        raw = self.raw(name)
        if t["dtype"] == "BF16":
            return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(t["shape"])
        if t["dtype"] in ("F16", "F32"):
            return raw.view("<f2" if t["dtype"] == "F16" else "<f4").astype(np.float64).reshape(t["shape"])
        return raw.view({"I32": "<i4", "I64": "<i8"}[t["dtype"]]).reshape(t["shape"])

    def bf16_rows(self, name: str, rows) -> np.ndarray:
        t = self.hdr[name]
        m = self.raw(name).view("<u2").reshape(t["shape"])
        return (m[rows].astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def linear(st: LocalSafetensors, p: str, x: np.ndarray) -> np.ndarray:
    y = 0.0
    for s in ("", "_R"):
        us = st.array(f"{p}.U{s}_shape")
        vs = st.array(f"{p}.V{s}_shape")
        U = unpack_signs(st.array(f"{p}.U{s}_packed"), int(us[1]))
        V = unpack_signs(st.array(f"{p}.V{s}_packed"), int(vs[1]))
        vec = lambda k: st.array(f"{p}.{k}{s}").reshape(-1)
        y = y + Path_(U, V, vec("u1"), vec("u2"), vec("v1"), vec("v2")).forward(x)
    return y


def rms(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def rope_inv_freq(cfg: dict, D: int) -> np.ndarray:
    """HF rotary inverse frequencies, with the Llama 3 scaling rule when configured."""
    inv = 1.0 / cfg.get("rope_theta", 10000.0) ** (np.arange(0, D, 2) / D)
    rs = cfg.get("rope_scaling")
    if rs:
        if rs.get("rope_type", rs.get("type")) != "llama3":
            raise SystemExit(f"unsupported rope_scaling {rs}")
        factor, lo, hi = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"]
        orig = rs["original_max_position_embeddings"]
        wl = 2 * np.pi / inv
        smooth = (orig / wl - lo) / (hi - lo)
        scaled = np.where(wl > orig / lo, inv / factor, inv)
        mid = (wl >= orig / hi) & (wl <= orig / lo)
        inv = np.where(mid, (1 - smooth) * inv / factor + smooth * inv, scaled)
    return inv


def forward(st: LocalSafetensors, cfg: dict, ids: list[int]) -> np.ndarray:
    n = len(ids)
    arch = cfg["model_type"]
    E, H = cfg["hidden_size"], cfg["num_attention_heads"]
    Hk = cfg.get("num_key_value_heads", H)
    D = cfg.get("head_dim") or E // H
    eps = cfg["rms_norm_eps"]
    h = st.bf16_rows("model.embed_tokens.weight", np.array(ids))

    inv = rope_inv_freq(cfg, D)
    ang = np.arange(n)[:, None] * inv[None, :]
    cos, sin = np.cos(ang), np.sin(ang)

    def rope(x):  # x: [n, heads, D]; rotate_half convention
        x1, x2 = x[..., :D // 2], x[..., D // 2:]
        c, s = cos[:, None, :], sin[:, None, :]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

    mask = np.triu(np.full((n, n), -np.inf), 1)
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        x = rms(h, st.array(p + "input_layernorm.weight"), eps)
        q = linear(st, p + "self_attn.q_proj", x)
        k = linear(st, p + "self_attn.k_proj", x)
        v = linear(st, p + "self_attn.v_proj", x)
        if arch == "qwen2":
            q = q + st.array(p + "self_attn.q_proj.bias")
            k = k + st.array(p + "self_attn.k_proj.bias")
            v = v + st.array(p + "self_attn.v_proj.bias")
        q, k, v = q.reshape(n, H, D), k.reshape(n, Hk, D), v.reshape(n, Hk, D)
        if arch == "qwen3":
            q = rms(q, st.array(p + "self_attn.q_norm.weight"), eps)
            k = rms(k, st.array(p + "self_attn.k_norm.weight"), eps)
        q, k = rope(q), rope(k)
        k = np.repeat(k, H // Hk, axis=1)
        v = np.repeat(v, H // Hk, axis=1)
        sc = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(D) + mask
        sc = np.exp(sc - sc.max(axis=-1, keepdims=True))
        sc /= sc.sum(axis=-1, keepdims=True)
        att = np.einsum("hij,jhd->ihd", sc, v).reshape(n, H * D)
        h = h + linear(st, p + "self_attn.o_proj", att)
        x = rms(h, st.array(p + "post_attention_layernorm.weight"), eps)
        g = linear(st, p + "mlp.gate_proj", x)
        u = linear(st, p + "mlp.up_proj", x)
        h = h + linear(st, p + "mlp.down_proj", g / (1 + np.exp(-g)) * u)
        print(f"  layer {l + 1}/{cfg['num_hidden_layers']}", end="\r", file=sys.stderr)
    x = rms(h, st.array("model.norm.weight"), eps)

    V = cfg["vocab_size"]
    logits = np.empty((n, V))
    for a in range(0, V, 16384):
        b = min(V, a + 16384)
        head = "model.embed_tokens.weight" if cfg.get("tie_word_embeddings") else "lm_head.weight"
        logits[:, a:b] = x @ st.bf16_rows(head, slice(a, b)).T
    return logits


def lse(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=-1, keepdims=True)))[:, 0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("dump")
    ap.add_argument("--save", help="write a golden fixture with the reference's top-16 and logsumexp")
    ap.add_argument("--rel-tol", type=float, default=1e-3,
                    help="max logit diff relative to the logit std (tensor-unit prefill needs ~2e-2)")
    args = ap.parse_args()

    model = Path(args.model)
    cfg = json.loads((model.parent / "config.json").read_text())
    st = LocalSafetensors(model)
    d = json.loads(Path(args.dump).read_text())
    ids = d["prompt_ids"] + d["generated_ids"][:-1]
    if len(d["positions"]) != len(ids):
        raise SystemExit(f"dump has {len(d['positions'])} positions for {len(ids)} tokens")

    t0 = time.time()
    ref = forward(st, cfg, ids)
    ref_lse = lse(ref)
    print(f"reference forward over {len(ids)} positions: {time.time() - t0:.1f} s", file=sys.stderr)

    n_prompt = len(d["prompt_ids"])
    worst_logit, worst_lse, worst_logit_rel = 0.0, 0.0, 0.0
    greedy_ok, margins = True, []
    for i, rec in enumerate(d["positions"]):
        top = np.array(rec["top"])
        tid = top[:, 0].astype(int)
        diff = np.abs(top[:, 1] - ref[i, tid]).max()
        worst_logit = max(worst_logit, diff)
        worst_logit_rel = max(worst_logit_rel, diff / ref[i].std())
        worst_lse = max(worst_lse, abs(rec["lse"] - ref_lse[i]))
        if i >= n_prompt - 1:  # this position chose generated token i - n_prompt + 1
            want = int(np.argmax(ref[i]))
            got = d["generated_ids"][i - n_prompt + 1]
            s = np.sort(ref[i])
            margins.append(s[-1] - s[-2])
            if got != want:
                greedy_ok = False
                print(f"  greedy mismatch at step {i - n_prompt + 1}: engine {got}, reference {want}, "
                      f"reference margin {s[-1] - s[-2]:.4g}")
    print(f"positions {len(ids)} (prompt {n_prompt}, generated {len(d['generated_ids'])})")
    print(f"max |logit diff| on engine top-16: {worst_logit:.3e} ({worst_logit_rel:.2e} of the logit std)")
    print(f"max |logsumexp diff|: {worst_lse:.3e}")
    print(f"greedy tokens identical to reference argmax: {greedy_ok}; smallest reference top-1 margin "
          f"{min(margins):.4g}")
    ok = greedy_ok and worst_logit_rel < args.rel_tol and worst_lse < 10 * args.rel_tol

    if args.save:
        k = 16
        fx = {"prompt_text": d["prompt_text"], "prompt_ids": d["prompt_ids"], "generated_ids": d["generated_ids"],
              "positions": []}
        for i in range(len(ids)):
            top = np.argsort(-ref[i])[:k]
            fx["positions"].append({"top": [[int(t), float(ref[i, t])] for t in top], "lse": float(ref_lse[i])})
        Path(args.save).write_text(json.dumps(fx) + "\n")
        print(f"wrote {args.save}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
