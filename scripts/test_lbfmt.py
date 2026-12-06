# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
"""Offline tests for the LittleBit reference (no network).

Run: python3 -I scripts/test_lbfmt.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lbfmt import LittleBitLinear, Path_, pack_signs, unpack_signs  # noqa: E402


def test_bit_layout_known_words() -> None:
    # Column 0 is the least significant bit; bit 1 means -1.
    packed = np.array([[0b101, 0]], dtype="<i4")
    s = unpack_signs(packed, 40)
    assert s[0, 0] == -1 and s[0, 1] == 1 and s[0, 2] == -1 and (s[0, 3:] == 1).all()
    # Bit 31 (the int32 sign bit) maps to column 31.
    packed = np.array([[np.int32(-2**31)]], dtype="<i4")
    s = unpack_signs(packed, 32)
    assert s[0, 31] == -1 and (s[0, :31] == 1).all()
    # All bits set: every column -1.
    assert (unpack_signs(np.array([[-1]], dtype="<i4"), 32) == -1).all()


def test_padding_must_be_zero() -> None:
    packed = np.array([[1 << 20]], dtype="<i4")  # bit 20 set, but only 16 columns
    try:
        unpack_signs(packed, 16)
    except ValueError:
        return
    raise AssertionError("non-zero padding accepted")


def test_round_trip(rng: np.random.Generator) -> None:
    for cols in (1, 31, 32, 33, 208, 544, 824, 4096):
        s = rng.choice(np.array([-1, 1], dtype=np.int8), size=(7, cols))
        p = pack_signs(s)
        assert p.shape == (7, (cols + 31) // 32)
        assert (unpack_signs(p, cols) == s).all(), cols


def random_layer(rng: np.random.Generator, d_out: int, d_in: int, r: int) -> LittleBitLinear:
    def path() -> Path_:
        sign = lambda *sh: rng.choice(np.array([-1, 1], dtype=np.int8), size=sh)
        pos = lambda n: rng.uniform(0.01, 0.2, size=n)
        return Path_(sign(d_out, r), sign(r, d_in), pos(d_out), pos(r), pos(r), pos(d_in))

    return LittleBitLinear("t", d_out, d_in, r, path(), path(), 0.0)


def test_forward_forms_agree(rng: np.random.Generator) -> None:
    for d_out, d_in, r in ((48, 64, 13), (1024, 4096, 208)):
        layer = random_layer(rng, d_out, d_in, r)
        x = rng.standard_normal((3, d_in))
        y_paper = layer.forward(x)
        y_bits = layer.forward(x, bits=True)
        y_dense = x @ layer.dense().T
        scale = np.abs(y_dense).max()
        assert np.abs(y_paper - y_dense).max() <= 1e-9 * scale
        assert np.abs(y_bits - y_dense).max() <= 1e-9 * scale


def main() -> None:
    rng = np.random.default_rng(1234)
    tests = [test_bit_layout_known_words, test_padding_must_be_zero,
             lambda: test_round_trip(rng), lambda: test_forward_forms_agree(rng)]
    for t in tests:
        t()
    print(f"PASS {len(tests)} tests")


if __name__ == "__main__":
    main()
