// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Dequantization of one 32-value group of an embedding-shaped matrix row, for
// WTYPE 0 BF16, 1 Q8_0, 2 Q4_K, 3 Q6_K (lb_quant.hpp). Arithmetic order follows
// dequant_row in lb_quant.cpp, so values match the CPU backend exactly.
#ifndef WTYPE
#error WTYPE must be defined
#endif

#if WTYPE == 0
const uint ROW_BYTES_PER_32 = 64u;
#elif WTYPE == 1
const uint ROW_BYTES_PER_32 = 34u;
#elif WTYPE == 2
const uint ROW_BYTES_PER_32 = 18u;  // 144 bytes per 256 values
#else
const uint ROW_BYTES_PER_32 = 0u;  // 210 bytes per 256 values: not a whole number per 32; see row_bytes()
#endif

uint row_bytes(uint K) {
#if WTYPE == 3
    return (K / 256u) * 210u;
#else
    return (K / 32u) * ROW_BYTES_PER_32;
#endif
}

#if WTYPE == 2
void scale_min_k4(uint j, UBuf W, uint q, out uint d, out uint m) {
    if (j < 4u) {
        d = rd8(W, q + j) & 63u;
        m = rd8(W, q + j + 4u) & 63u;
    } else {
        d = (rd8(W, q + j + 4u) & 0xFu) | ((rd8(W, q + j - 4u) >> 6) << 4);
        m = (rd8(W, q + j + 4u) >> 4) | ((rd8(W, q + j) >> 6) << 4);
    }
}
#endif

// 32 bytes from an even byte offset, as 8 little-endian words (9 loads when not 4-aligned).
void bytes32(UBuf W, uint off, out uint w[8]) {
    const uint i = off >> 2;
    if ((off & 3u) == 0u) {
        for (uint j = 0u; j < 8u; j++) w[j] = W.v[i + j];
    } else {
        uint prev = W.v[i];
        for (uint j = 0u; j < 8u; j++) {
            const uint next = W.v[i + j + 1u];
            w[j]            = (prev >> 16) | (next << 16);
            prev            = next;
        }
    }
}
uint byte_of(uint w[8], uint l) { return (w[l >> 2] >> ((l & 3u) * 8u)) & 0xffu; }

// v[l] = W(row, 32 c + l) for l < 32; row starts at byte `base` (even).
void deq32(UBuf W, uint base, uint c, out float v[32]) {
#if WTYPE == 0
    const uint w0 = (base >> 2) + 16u * c;
    for (uint l = 0u; l < 16u; l++) {
        const uint u = W.v[w0 + l];
        v[2u * l]      = bf16_to_f32(u & 0xffffu);
        v[2u * l + 1u] = bf16_to_f32(u >> 16);
    }
#elif WTYPE == 1
    const uint  b = base + 34u * c;
    const float d = half_at(W, b);
    uint        q[8];
    bytes32(W, b + 2u, q);
    for (uint l = 0u; l < 32u; l++) v[l] = float(int(byte_of(q, l) << 24) >> 24) * d;
#elif WTYPE == 2
    const uint  b = base + 144u * (c >> 3), j = c & 7u;
    const float d = half_at(W, b), dmin = half_at(W, b + 2u);
    uint        s, m;
    scale_min_k4(j, W, b + 4u, s, m);
    const float d1 = d * float(s), m1 = dmin * float(m);
    uint        q[8];
    bytes32(W, b + 16u + 32u * (j >> 1), q);
    const uint sh = (j & 1u) * 4u;
    for (uint l = 0u; l < 32u; l++) v[l] = d1 * float((byte_of(q, l) >> sh) & 0xFu) - m1;
#else
    const uint  b = base + 210u * (c >> 3), h = (c >> 2) & 1u, qq = c & 3u;
    const float d  = half_at(W, b + 208u);
    const float d0 = d * float(rd8s(W, b + 192u + 8u * h + 2u * qq));       // l < 16
    const float d1 = d * float(rd8s(W, b + 192u + 8u * h + 2u * qq + 1u));  // l >= 16
    uint        ql[8], qh[8];
    bytes32(W, b + 64u * h + 32u * (qq & 1u), ql);
    bytes32(W, b + 128u + 32u * h, qh);
    const uint lsh = (qq >> 1) * 4u, hsh = 2u * qq;
    for (uint l = 0u; l < 32u; l++) {
        const int q = int(((byte_of(ql, l) >> lsh) & 0xFu) | (((byte_of(qh, l) >> hsh) & 3u) << 4)) - 32;
        v[l]        = (l < 16u ? d0 : d1) * float(q);
    }
#endif
}
