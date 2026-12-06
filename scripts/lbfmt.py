# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
"""LittleBit checkpoint format: remote reader, unpacker and reference layer (LB-0).

Written for Rokaiko from the LittleBit paper (arXiv:2506.13771) and the
observed checkpoint layout documented in docs/LITTLEBIT.md. It does not use or
copy the SamsungLabs code. It needs only the Python standard library and NumPy.

Tensors are read with HTTP Range requests from a pinned Hugging Face revision
and cached on disk, so a single layer can be studied without downloading the
whole checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

USER_AGENT = "rokaiko-dev/0.1"
CACHE_DIR = Path(os.environ.get("ROKAIKO_LB_CACHE", Path.home() / ".cache" / "rokaiko" / "littlebit"))

# Linear projections LittleBit replaces in a Qwen3 decoder layer.
QWEN3_PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)

_NP_DTYPES = {"I32": np.dtype("<i4"), "I64": np.dtype("<i8"), "F32": np.dtype("<f4"), "F16": np.dtype("<f2")}


def _get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    if start is not None and len(data) != end - start + 1:
        raise IOError(f"short range read: wanted {end - start + 1} bytes, got {len(data)} (Range ignored?)")
    return data


def bf16_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    return (u16 << 16).view(np.float32)


@dataclass
class RemoteSafetensors:
    """Read individual tensors of a remote .safetensors file."""

    repo: str
    revision: str
    filename: str = "model.safetensors"

    def __post_init__(self) -> None:
        self.url = f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.filename}"
        key = hashlib.sha256(f"{self.repo}@{self.revision}/{self.filename}".encode()).hexdigest()[:16]
        self.cache = CACHE_DIR / key
        self.cache.mkdir(parents=True, exist_ok=True)
        hdr_path = self.cache / "header.json"
        if hdr_path.exists():
            raw = json.loads(hdr_path.read_text())
        else:
            n = struct.unpack("<Q", _get(self.url, 0, 7))[0]
            if n > 100 * 1024 * 1024:
                raise ValueError(f"implausible safetensors header size {n}")
            raw = json.loads(_get(self.url, 8, 8 + n - 1))
            raw["__header_bytes__"] = n
            hdr_path.write_text(json.dumps(raw))
        self.header_bytes = raw.pop("__header_bytes__")
        self.metadata = raw.pop("__metadata__", None)
        self.tensors: dict[str, dict] = raw

    def info(self, name: str) -> dict:
        return self.tensors[name]

    def raw(self, name: str) -> bytes:
        t = self.tensors[name]
        a, b = t["data_offsets"]
        path = self.cache / (hashlib.sha256(name.encode()).hexdigest()[:24] + ".bin")
        if path.exists() and path.stat().st_size == b - a:
            return path.read_bytes()
        base = 8 + self.header_bytes
        data = _get(self.url, base + a, base + b - 1) if b > a else b""
        path.write_bytes(data)
        return data

    def array(self, name: str) -> np.ndarray:
        """Tensor as NumPy. BF16 is widened to float32 exactly."""
        t = self.tensors[name]
        raw = self.raw(name)
        shape = tuple(t["shape"])
        if t["dtype"] == "BF16":
            return bf16_to_f32(raw).reshape(shape)
        return np.frombuffer(raw, dtype=_NP_DTYPES[t["dtype"]]).reshape(shape)


# ---------------------------------------------------------------- packing

def unpack_signs(packed: np.ndarray, n_cols: int) -> np.ndarray:
    """Packed int32 words -> {-1,+1} int8 matrix (rows, n_cols).

    Layout (docs/LITTLEBIT.md): each row is ceil(n_cols/32) little-endian
    int32 words; column j is bit (j % 32) of word (j // 32), least significant
    bit first; bit 1 means -1, bit 0 means +1; padding bits are 0 (+1).
    """
    rows, words = packed.shape
    if words != (n_cols + 31) // 32:
        raise ValueError(f"packed width {words} words does not fit {n_cols} columns")
    u = packed.astype("<i4").view("<u4")
    bits = (u[:, :, None] >> np.arange(32, dtype=np.uint32)) & 1
    bits = bits.reshape(rows, words * 32)
    if words * 32 > n_cols and bits[:, n_cols:].any():
        raise ValueError("non-zero padding bits")
    return (1 - 2 * bits[:, :n_cols].astype(np.int8)).astype(np.int8)


def pack_signs(signs: np.ndarray) -> np.ndarray:
    """Inverse of unpack_signs, for round-trip tests."""
    rows, n_cols = signs.shape
    words = (n_cols + 31) // 32
    bits = np.zeros((rows, words * 32), dtype=np.uint32)
    bits[:, :n_cols] = (signs < 0)
    bits = bits.reshape(rows, words, 32) << np.arange(32, dtype=np.uint32)
    return bits.sum(axis=2, dtype=np.uint64).astype(np.uint32).view("<i4")


# ---------------------------------------------------------------- layer

@dataclass
class Path_:
    """One factorized path: W_path = diag(u1) . U . diag(v1*u2) . V . diag(v2)."""

    U: np.ndarray   # (d_out, r) int8 in {-1,+1}
    V: np.ndarray   # (r, d_in) int8 in {-1,+1}
    u1: np.ndarray  # (d_out,)  row scale (paper: h)
    u2: np.ndarray  # (r,)      latent scale, U side
    v1: np.ndarray  # (r,)      latent scale, V side (paper: l = v1*u2)
    v2: np.ndarray  # (d_in,)   column scale (paper: g)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Paper Eq. 5 order, float64: ((((x*v2) V^T) * v1u2) U^T) * u1."""
        x = x.astype(np.float64)
        t = (x * self.v2) @ self.V.T.astype(np.float64)
        t = t * (self.v1 * self.u2)
        return (t @ self.U.T.astype(np.float64)) * self.u1

    def forward_bits(self, x: np.ndarray) -> np.ndarray:
        """Kernel-style form: x . s = sum(x) - 2 * sum(x where sign is -1)."""
        x = x.astype(np.float64)
        a = x * self.v2
        neg_v = (self.V < 0)
        t = a.sum(axis=-1, keepdims=True) - 2.0 * (a @ neg_v.T)
        t = t * (self.v1 * self.u2)
        neg_u = (self.U < 0)
        y = t.sum(axis=-1, keepdims=True) - 2.0 * (t @ neg_u.T)
        return y * self.u1

    def dense(self) -> np.ndarray:
        return (self.u1[:, None] * self.U) @ ((self.v1 * self.u2)[:, None] * self.V * self.v2[None, :])


@dataclass
class LittleBitLinear:
    name: str
    d_out: int
    d_in: int
    rank: int
    main: Path_
    residual: Path_ | None
    eff_bit_actual: float

    def forward(self, x: np.ndarray, bits: bool = False) -> np.ndarray:
        f = (lambda p: p.forward_bits(x)) if bits else (lambda p: p.forward(x))
        y = f(self.main)
        return y + f(self.residual) if self.residual is not None else y

    def dense(self) -> np.ndarray:
        w = self.main.dense()
        return w + self.residual.dense() if self.residual is not None else w


def load_linear(st: RemoteSafetensors, prefix: str) -> LittleBitLinear:
    """Load one LittleBitLinear (e.g. 'model.layers.0.self_attn.q_proj')."""

    def path(sfx: str) -> Path_:
        u_shape = tuple(int(v) for v in st.array(f"{prefix}.U{sfx}_shape"))
        v_shape = tuple(int(v) for v in st.array(f"{prefix}.V{sfx}_shape"))
        U = unpack_signs(st.array(f"{prefix}.U{sfx}_packed"), u_shape[1])
        V = unpack_signs(st.array(f"{prefix}.V{sfx}_packed"), v_shape[1])
        if U.shape != u_shape or V.shape != v_shape or u_shape[1] != v_shape[0]:
            raise ValueError(f"{prefix}{sfx}: inconsistent shapes U{u_shape} V{v_shape}")
        vec = lambda n: st.array(f"{prefix}.{n}{sfx}").reshape(-1).astype(np.float64)
        return Path_(U, V, vec("u1"), vec("u2"), vec("v1"), vec("v2"))

    main = path("")
    residual = path("_R") if f"{prefix}.U_R_packed" in st.tensors else None
    rank = int(st.array(f"{prefix}._split_dim_final"))
    if rank != main.U.shape[1]:
        raise ValueError(f"{prefix}: _split_dim_final {rank} != rank {main.U.shape[1]}")
    eff = float(st.array(f"{prefix}._eff_bit_actual"))
    return LittleBitLinear(prefix, main.U.shape[0], main.V.shape[1], rank, main, residual, eff)


def eff_bits(d_out: int, d_in: int, r: int, residual: bool) -> float:
    """Storage bits per weight: 1-bit factors plus 16-bit scale vectors, per path."""
    paths = 2 if residual else 1
    return paths * (r * (d_out + d_in) + 16 * (d_out + d_in + 2 * r)) / (d_out * d_in)
