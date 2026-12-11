# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
"""Write a small synthetic LittleBit checkpoint for engine parity tests (LB-7).

Random weights in the HF LittleBit layout (docs/LITTLEBIT.md) for any base
architecture the engine runs, so each family can be checked against the
float64 reference before a trained checkpoint of that family exists. The
model is meaningless as a language model; only the arithmetic is tested.

  python3 -I scripts/make_synthetic.py <out_dir> --family qwen3|llama|qwen2
      [--tied] [--rope-scaling] [--scale-dtype BF16|F16|F32] [--positive-scales]
      [--head-dim 128] [--hidden E] [--ff F] [--heads H] [--kv-heads K] [--seed 0]

--positive-scales gives every scale vector a non-negative value, as a
LittleBit-2 (Joint-ITQ + Dual-SVID) initialization produces; the default
keeps random signs, as the community LittleBit checkpoint has.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lbfmt import pack_signs  # noqa: E402


def bf16_bytes(a: np.ndarray) -> bytes:
    """Round to nearest even BF16."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype("<u2").tobytes()


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Standard safetensors: JSON header padded to 8 bytes, tensors back to back."""
    hdr, off, blobs = {}, 0, []
    for name, (dtype, shape, data) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
        blobs.append(data)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--family", choices=["qwen3", "llama", "qwen2"], required=True)
    ap.add_argument("--tied", action="store_true")
    ap.add_argument("--rope-scaling", action="store_true", help="Llama 3 RoPE scaling (llama only)")
    ap.add_argument("--scale-dtype", choices=["BF16", "F16", "F32"], default="BF16")
    ap.add_argument("--positive-scales", action="store_true")
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, help="hidden size (default 512, or 256 for head_dim 64)")
    ap.add_argument("--ff", type=int, help="MLP size (default 2*hidden+64)")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    D = a.head_dim
    H, Hk, L, V = a.heads, a.kv_heads, 2, 1000
    E = a.hidden or (512 if D == 128 else 256)
    FF = a.ff or 2 * E + 64  # default: a multiple of 32 that is not a multiple of 256
    ranks = {"q": 72, "k": 40, "v": 40, "o": 72, "gate": 104, "up": 104, "down": 104}  # padded ranks in U

    def vec_bytes(x: np.ndarray) -> tuple[str, bytes]:
        if a.scale_dtype == "BF16":
            return "BF16", bf16_bytes(x)
        if a.scale_dtype == "F16":
            return "F16", x.astype("<f2").tobytes()
        return "F32", x.astype("<f4").tobytes()

    T: dict[str, tuple[str, list[int], bytes]] = {}

    def vec(name: str, x: np.ndarray, shape: list[int]) -> None:
        dt, b = vec_bytes(x)
        T[name] = (dt, shape, b)

    def scale(n: int, mag: float) -> np.ndarray:
        s = mag * rng.uniform(0.7, 1.3, n)
        if not a.positive_scales:
            s *= rng.choice([-1.0, 1.0], n)
        return s

    def linear(p: str, d_out: int, d_in: int, r: int) -> None:
        T[p + "._split_dim_final"] = ("I64", [], struct.pack("<q", r))
        for s, mag in (("", 1.0), ("_R", 0.5)):
            U = rng.choice(np.array([-1, 1], dtype=np.int8), (d_out, r))
            Vm = rng.choice(np.array([-1, 1], dtype=np.int8), (r, d_in))
            T[f"{p}.U{s}_packed"] = ("I32", [d_out, (r + 31) // 32], pack_signs(U).tobytes())
            T[f"{p}.V{s}_packed"] = ("I32", [r, (d_in + 31) // 32], pack_signs(Vm).tobytes())
            T[f"{p}.U{s}_shape"] = ("I64", [2], struct.pack("<2q", d_out, r))
            T[f"{p}.V{s}_shape"] = ("I64", [2], struct.pack("<2q", r, d_in))
            vec(f"{p}.u1{s}", scale(d_out, mag / np.sqrt(r)), [1, d_out])
            vec(f"{p}.u2{s}", scale(r, 1.0), [1, r])
            vec(f"{p}.v1{s}", scale(r, 1.0 / np.sqrt(d_in)), [1, r])
            vec(f"{p}.v2{s}", scale(d_in, 1.0), [1, d_in])

    T["model.embed_tokens.weight"] = ("BF16", [V, E], bf16_bytes(rng.normal(0, 1, (V, E))))
    if not a.tied:
        T["lm_head.weight"] = ("BF16", [V, E], bf16_bytes(rng.normal(0, 1, (V, E))))  # wide logits: clear greedy margins
    vec("model.norm.weight", rng.uniform(0.8, 1.2, E), [E])
    for l in range(L):
        p = f"model.layers.{l}."
        vec(p + "input_layernorm.weight", rng.uniform(0.8, 1.2, E), [E])
        vec(p + "post_attention_layernorm.weight", rng.uniform(0.8, 1.2, E), [E])
        if a.family == "qwen3":
            vec(p + "self_attn.q_norm.weight", rng.uniform(0.8, 1.2, D), [D])
            vec(p + "self_attn.k_norm.weight", rng.uniform(0.8, 1.2, D), [D])
        if a.family == "qwen2":
            vec(p + "self_attn.q_proj.bias", rng.normal(0, 0.3, H * D), [H * D])
            vec(p + "self_attn.k_proj.bias", rng.normal(0, 0.3, Hk * D), [Hk * D])
            vec(p + "self_attn.v_proj.bias", rng.normal(0, 0.3, Hk * D), [Hk * D])
        linear(p + "self_attn.q_proj", H * D, E, ranks["q"])
        linear(p + "self_attn.k_proj", Hk * D, E, ranks["k"])
        linear(p + "self_attn.v_proj", Hk * D, E, ranks["v"])
        linear(p + "self_attn.o_proj", E, H * D, ranks["o"])
        linear(p + "mlp.gate_proj", FF, E, ranks["gate"])
        linear(p + "mlp.up_proj", FF, E, ranks["up"])
        linear(p + "mlp.down_proj", E, FF, ranks["down"])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_safetensors(out / "model.safetensors", T)
    cfg = {
        "model_type": a.family, "residual": True, "tie_word_embeddings": a.tied,
        "hidden_size": E, "intermediate_size": FF, "num_hidden_layers": L,
        "num_attention_heads": H, "num_key_value_heads": Hk, "head_dim": D,
        "vocab_size": V, "max_position_embeddings": 4096, "rms_norm_eps": 1e-6,
        "rope_theta": 500000.0 if a.family == "llama" else 1000000.0,
        "synthetic": True,
    }
    if a.rope_scaling:
        cfg["rope_scaling"] = {"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                               "high_freq_factor": 4.0, "original_max_position_embeddings": 64}
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {out}: {a.family}{' tied' if a.tied else ''}, {len(T)} tensors")


if __name__ == "__main__":
    main()
