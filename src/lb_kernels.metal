// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Metal kernels for the LittleBit engine (LB-2). Compiled at load time from
// this source, which CMake embeds into the library (no loose .metal files).
//
// Sign matrices use the packed layout in docs/LITTLEBIT.md: row-major,
// `words` uint32 per row, column k = bit (k % 32) of word k / 32, LSB first,
// bit 1 = -1, bit 0 = +1. Activations are float32, row-major with a stride.
//
// The binary products never multiply by +-1: a sign bit is XORed into the
// activation's IEEE sign bit and the result summed (sign-masked accumulation).
// XNOR/popcount does not apply because LittleBit activations are real-valued.
//
// Decode of one token uses lookup-table kernels (below); small batches use
// sign-masked matrix-vector kernels, one simdgroup per few output rows.
// Prefill uses tiled kernels: 32 tokens x 64 rows per threadgroup, the +-1
// tile expanded into threadgroup memory (with the output scale folded in) and
// multiplied with simdgroup_matrix 8x8 float32 operations.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct BinArgs {
    uint M;           // output rows
    uint words;       // packed words per row (bf16: K / 32)
    uint K;           // valid input columns, <= 32 * words
    uint n;           // tokens
    uint x_stride;    // floats between token rows of the input
    uint y_stride;    // floats between token rows of the output
    uint accumulate;  // 1: add into the output
    uint pad;
};

struct NormArgs {
    uint  d;
    uint  x_stride;
    uint  y_stride;
    float eps;
};

struct RopeArgs {
    uint  n;
    uint  heads;
    uint  stride;  // floats between token rows
    uint  pos0;
    float eps;
    uint  norm;  // 1: per-head RMSNorm with Wt before RoPE (qwen3); 0: RoPE only
};

struct AttnArgs {
    uint  n;
    uint  pos0;
    uint  H;
    uint  Hk;
    uint  q_stride;
    uint  kv_dim;
    float scale;
};

// ------------------------------------------------------------------ helpers

inline float4 bf16x4(ushort4 u) { return as_type<float4>(uint4(u) << 16); }

// Flip the sign of each lane whose bit (from the low 4 bits of nib) is 1.
inline float4 flip4(float4 v, uint nib) {
    uint4 m = (uint4(nib, nib >> 1, nib >> 2, nib >> 3) & 1u) << 31;
    return as_type<float4>(as_type<uint4>(v) ^ m);
}

// Loads 32 activations (scaled by sc when SCALE), zero at or past `valid`.
// x and sc point at 32 floats, 16-byte aligned; SCALE is only used with valid >= 32.
template <bool SCALE>
inline void load32(thread float4 (&v)[8], device const float * x, device const float * sc, uint valid) {
    device const float4 * x4 = (device const float4 *) x;
    if (valid >= 32) {
        for (uint j = 0; j < 8; j++) {
            v[j] = x4[j];
            if (SCALE) v[j] *= ((device const float4 *) sc)[j];
        }
    } else {
        for (uint j = 0; j < 8; j++) {
            const uint4 idx = uint4(4 * j) + uint4(0, 1, 2, 3);
            v[j]            = select(float4(0), x4[j], idx < valid);  // padding columns may hold stale data
        }
    }
}

// sum_k v[k] * sign(bit k of `bits`).
inline float signed_sum(thread const float4 (&v)[8], uint bits) {
    float4 acc = 0;
    for (uint j = 0; j < 8; j++) acc += flip4(v[j], bits >> (4 * j));
    return acc.x + acc.y + acc.z + acc.w;
}

// ------------------------------------------------- matrix-vector (decode)
// Each simdgroup computes R consecutive output rows for NT tokens, so one load
// of 32 activations serves R packed words. Lanes stride over the row's words.

// Stage 1 of a factorized path, both paths at once (tg.z selects the path):
//   Y_p[t, m] = so_p[m] * sum_k X[t, k] * sc_p[k] * S_p(m, k)
template <uint NT, uint R>
inline void mv_stage1(device const uint * S0, device const uint * S1, device const float * X,
                      device const float * sc0, device const float * sc1, device const float * so0,
                      device const float * so1, device float * Y0, device float * Y1, constant BinArgs & a,
                      uint3 tg, ushort sg, ushort nsg, ushort lane) {
    const uint m0 = (tg.x * nsg + sg) * R;
    if (m0 >= a.M) return;
    const bool           p  = tg.z != 0;
    device const uint *  S  = p ? S1 : S0;
    device const float * sc = p ? sc1 : sc0;
    const uint           t0 = tg.y * NT;
    float                acc[NT][R];
    for (uint t = 0; t < NT; t++)
        for (uint r = 0; r < R; r++) acc[t][r] = 0;
    for (uint w = lane; w < a.words; w += 32) {
        uint bits[R];
        for (uint r = 0; r < R; r++) bits[r] = m0 + r < a.M ? S[(ulong) (m0 + r) * a.words + w] : 0;
        const uint valid = a.K - 32 * w;
        for (uint t = 0; t < NT; t++)
            if (t0 + t < a.n) {
                float4 v[8];
                load32<true>(v, X + (ulong) (t0 + t) * a.x_stride + 32 * w, sc + 32 * w, valid);
                for (uint r = 0; r < R; r++) acc[t][r] += signed_sum(v, bits[r]);
            }
    }
    device const float * so = p ? so1 : so0;
    device float *       Y  = p ? Y1 : Y0;
    for (uint t = 0; t < NT; t++)
        for (uint r = 0; r < R; r++) {
            const float s = simd_sum(acc[t][r]);
            if (lane == 0 && t0 + t < a.n && m0 + r < a.M) Y[(ulong) (t0 + t) * a.y_stride + m0 + r] = s * so[m0 + r];
        }
}

// Stage 2, both paths summed into one output:
//   Y[t, m] (+)= so0[m] * sum_k X0[t, k] S0(m, k) + so1[m] * sum_k X1[t, k] S1(m, k)
template <uint NT, uint R>
inline void mv_stage2(device const uint * S0, device const uint * S1, device const float * X0,
                      device const float * X1, device const float * so0, device const float * so1, device float * Y,
                      constant BinArgs & a, uint3 tg, ushort sg, ushort nsg, ushort lane) {
    const uint m0 = (tg.x * nsg + sg) * R;
    if (m0 >= a.M) return;
    const uint t0 = tg.y * NT;
    float      acc0[NT][R], acc1[NT][R];
    for (uint t = 0; t < NT; t++)
        for (uint r = 0; r < R; r++) acc0[t][r] = acc1[t][r] = 0;
    for (uint w = lane; w < a.words; w += 32) {
        uint b0[R], b1[R];
        for (uint r = 0; r < R; r++) {
            const bool  in = m0 + r < a.M;
            const ulong o  = (ulong) (m0 + r) * a.words + w;
            b0[r]          = in ? S0[o] : 0;
            b1[r]          = in ? S1[o] : 0;
        }
        const uint valid = a.K - 32 * w;
        for (uint t = 0; t < NT; t++)
            if (t0 + t < a.n) {
                const ulong off = (ulong) (t0 + t) * a.x_stride + 32 * w;
                float4      v[8];
                load32<false>(v, X0 + off, X0, valid);
                for (uint r = 0; r < R; r++) acc0[t][r] += signed_sum(v, b0[r]);
                load32<false>(v, X1 + off, X1, valid);
                for (uint r = 0; r < R; r++) acc1[t][r] += signed_sum(v, b1[r]);
            }
    }
    for (uint t = 0; t < NT; t++)
        for (uint r = 0; r < R; r++) {
            const uint  m = m0 + r;
            const float s = simd_sum(acc0[t][r]) * (m < a.M ? so0[m] : 0) + simd_sum(acc1[t][r]) * (m < a.M ? so1[m] : 0);
            if (lane == 0 && t0 + t < a.n && m < a.M) {
                device float * y = Y + (ulong) (t0 + t) * a.y_stride + m;
                *y               = a.accumulate ? *y + s : s;
            }
        }
}

// Y[t, m] = sum_k X[t, k] * W[m, k], W BF16 [M, K], K % 256 == 0.
template <uint NT>
inline void mv_bf16(device const ushort * W, device const float * X, device float * Y, constant BinArgs & a, uint3 tg,
                    ushort sg, ushort nsg, ushort lane) {
    const uint m = tg.x * nsg + sg;
    if (m >= a.M) return;
    device const ushort * row = W + (ulong) m * a.K;
    const uint            t0  = tg.y * NT;
    float                 acc[NT];
    for (uint t = 0; t < NT; t++) acc[t] = 0;
    for (uint k = lane * 8; k < a.K; k += 256) {
        const float4 w0 = bf16x4(*(device const ushort4 *) (row + k));
        const float4 w1 = bf16x4(*(device const ushort4 *) (row + k + 4));
        for (uint t = 0; t < NT; t++)
            if (t0 + t < a.n) {
                device const float4 * x = (device const float4 *) (X + (ulong) (t0 + t) * a.x_stride + k);
                acc[t] += dot(w0, x[0]) + dot(w1, x[1]);
            }
    }
    for (uint t = 0; t < NT; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0 && t0 + t < a.n) Y[(ulong) (t0 + t) * a.y_stride + m] = s;
    }
}

#define MV_ATTRS                                                                                           \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],               \
        ushort nsg [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]

#define MV_STAGE1_KERNEL(NT, R)                                                                            \
    kernel void lb_mv_stage1_##NT##_##R(                                                                         \
        device const uint * S0 [[buffer(0)]], device const uint * S1 [[buffer(1)]],                        \
        device const float * X [[buffer(2)]], device const float * sc0 [[buffer(3)]],                      \
        device const float * sc1 [[buffer(4)]], device const float * so0 [[buffer(5)]],                    \
        device const float * so1 [[buffer(6)]], device float * Y0 [[buffer(7)]],                           \
        device float * Y1 [[buffer(8)]], constant BinArgs & a [[buffer(9)]], MV_ATTRS) {                   \
        mv_stage1<NT, R>(S0, S1, X, sc0, sc1, so0, so1, Y0, Y1, a, tg, sg, nsg, lane);                        \
    }

#define MV_STAGE2_KERNEL(NT, R)                                                                            \
    kernel void lb_mv_stage2_##NT##_##R(                                                                         \
        device const uint * S0 [[buffer(0)]], device const uint * S1 [[buffer(1)]],                        \
        device const float * X0 [[buffer(2)]], device const float * X1 [[buffer(3)]],                      \
        device const float * so0 [[buffer(4)]], device const float * so1 [[buffer(5)]],                    \
        device float * Y [[buffer(6)]], constant BinArgs & a [[buffer(7)]], MV_ATTRS) {                    \
        mv_stage2<NT, R>(S0, S1, X0, X1, so0, so1, Y, a, tg, sg, nsg, lane);                                  \
    }

#define MV_BF16_KERNEL(NT)                                                                                 \
    kernel void lb_mv_bf16_##NT(device const ushort * W [[buffer(0)]], device const float * X [[buffer(1)]], \
                                device float * Y [[buffer(2)]], constant BinArgs & a [[buffer(3)]], MV_ATTRS) { \
        mv_bf16<NT>(W, X, Y, a, tg, sg, nsg, lane);                                                        \
    }

MV_STAGE1_KERNEL(1, 2)
MV_STAGE1_KERNEL(1, 4)
MV_STAGE1_KERNEL(1, 8)
MV_STAGE1_KERNEL(4, 4)
MV_STAGE2_KERNEL(1, 2)
MV_STAGE2_KERNEL(1, 4)
MV_STAGE2_KERNEL(1, 8)
MV_STAGE2_KERNEL(4, 4)
MV_BF16_KERNEL(1)
MV_BF16_KERNEL(4)

// ------------------------------------------- lookup-table decode (n = 1)
// For one token, a threadgroup first tabulates, for every group of 4
// activations, all 16 signed sums (+-x0 +-x1 +-x2 +-x3, bit 1 = minus). Each
// packed nibble then costs one threadgroup-memory lookup and one add, instead
// of masking every bit. One thread computes one output row.

#define LUT1_CHUNK 1024u  // activations per stage-1 threadgroup
#define LUT2_GROUPS 208u  // stage-2 table capacity: K <= 832

inline void tabulate16(threadgroup float * d, float4 x) {
    for (uint pat = 0; pat < 16; pat++)
        d[pat] = ((pat & 1) ? -x.x : x.x) + ((pat & 2) ? -x.y : x.y) + ((pat & 4) ? -x.z : x.z) +
                 ((pat & 8) ? -x.w : x.w);
}

// Partials P[(p * C + c) * M + m] = so_p[m] * sum over chunk c of X[k] sc_p[k] S_p(m, k).
// Grid: (ceil(M / threads), C = K / LUT1_CHUNK rounded up, 2 paths). K % 128 == 0.
kernel void lb_lut_stage1(device const uint * S0 [[buffer(0)]], device const uint * S1 [[buffer(1)]],
                          device const float * X [[buffer(2)]], device const float * sc0 [[buffer(3)]],
                          device const float * sc1 [[buffer(4)]], device const float * so0 [[buffer(5)]],
                          device const float * so1 [[buffer(6)]], device float * P [[buffer(7)]],
                          constant BinArgs & a [[buffer(9)]], uint3 tg [[threadgroup_position_in_grid]],
                          uint3 ngrid [[threadgroups_per_grid]], ushort tid [[thread_index_in_threadgroup]],
                          ushort3 ntg3 [[threads_per_threadgroup]]) {
    const ushort ntg = ntg3.x;
    threadgroup float    lut[LUT1_CHUNK / 4 * 16];
    const bool           p  = tg.z != 0;
    const uint           c  = tg.y, k0 = c * LUT1_CHUNK;
    device const float * sc = p ? sc1 : sc0;
    for (uint g = tid; g < LUT1_CHUNK / 4; g += ntg) {
        const uint k = k0 + 4 * g;
        tabulate16(lut + g * 16, k < a.K ? *(device const float4 *) (X + k) * *(device const float4 *) (sc + k) : 0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = tg.x * ntg + tid;
    if (m >= a.M) return;
    device const uint4 * row = (device const uint4 *) ((p ? S1 : S0) + (ulong) m * a.words + c * 32);
    const uint           nw4 = min(32u, a.words - c * 32) / 4;
    float                acc = 0;
    for (uint w4 = 0; w4 < nw4; w4++) {
        const uint4 b = row[w4];
        for (uint q = 0; q < 4; q++) {
            const uint                bits = b[q];
            threadgroup const float * t    = lut + (w4 * 4 + q) * 128;
            for (uint j = 0; j < 8; j++) acc += t[j * 16 + ((bits >> (4 * j)) & 15u)];
        }
    }
    P[((ulong) (p ? 1 : 0) * ngrid.y + c) * a.M + m] = acc * (p ? so1 : so0)[m];
}

// Y[m] (+)= so0[m] sum_k X0[k] S0(m, k) + so1[m] sum_k X1[k] S1(m, k), one token,
// where X_p[k] = sum over the C stage-1 chunks of P[(p * C + c) * K + k].
// a.x_stride carries C. K % 4 == 0 and K <= 4 * LUT2_GROUPS.
kernel void lb_lut_stage2(device const uint * S0 [[buffer(0)]], device const uint * S1 [[buffer(1)]],
                          device const float * P [[buffer(2)]], device const float * so0 [[buffer(4)]],
                          device const float * so1 [[buffer(5)]], device float * Y [[buffer(6)]],
                          constant BinArgs & a [[buffer(7)]], uint tgx [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float lut[2 * LUT2_GROUPS * 16];
    const uint        G = a.K / 4, C = a.x_stride;
    for (uint idx = tid; idx < 2 * G; idx += ntg) {
        const uint p = idx / G, g = idx % G;
        float4     x = 0;
        for (uint c = 0; c < C; c++) x += *(device const float4 *) (P + ((ulong) p * C + c) * a.K + 4 * g);
        tabulate16(lut + (p * LUT2_GROUPS + g) * 16, x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = tgx * ntg + tid;
    if (m >= a.M) return;
    device const uint *       r0 = S0 + (ulong) m * a.words;
    device const uint *       r1 = S1 + (ulong) m * a.words;
    threadgroup const float * l1 = lut + LUT2_GROUPS * 16;
    float                     acc0 = 0, acc1 = 0;
    const uint                full = a.K / 32;
    for (uint w = 0; w < full; w++) {
        const uint b0 = r0[w], b1 = r1[w];
        for (uint j = 0; j < 8; j++) {
            const uint e = (w * 8 + j) * 16;
            acc0 += lut[e + ((b0 >> (4 * j)) & 15u)];
            acc1 += l1[e + ((b1 >> (4 * j)) & 15u)];
        }
    }
    if (full < a.words) {  // partial last word: only the groups below K
        const uint b0 = r0[full], b1 = r1[full], ng = (a.K - 32 * full) / 4;
        for (uint j = 0; j < ng; j++) {
            const uint e = (full * 8 + j) * 16;
            acc0 += lut[e + ((b0 >> (4 * j)) & 15u)];
            acc1 += l1[e + ((b1 >> (4 * j)) & 15u)];
        }
    }
    const float    y  = acc0 * so0[m] + acc1 * so1[m];
    device float * yp = Y + m;
    *yp               = a.accumulate ? *yp + y : y;
}

// --------------------------------------------------- tiled GEMM (prefill)

#define TN 32u  // tokens per tile
#define TM 64u  // output rows per tile
#define XS 36u  // padded threadgroup strides (floats)
#define WS 36u
#define CS 68u

typedef simdgroup_float8x8 frag;

// X tile: TN tokens x 32 columns starting at column 32 * kb, optionally scaled, zero past K or n.
inline void load_x(threadgroup float * Xs, device const float * X, device const float * sc, bool scale, uint t0,
                   uint kb, constant BinArgs & a, uint tid) {
    const uint tok = tid / 4, kc = (tid % 4) * 8, k = 32 * kb + kc;
    float4     v0 = 0, v1 = 0;
    if (t0 + tok < a.n) {
        device const float4 * p = (device const float4 *) (X + (ulong) (t0 + tok) * a.x_stride + k);
        v0                      = p[0];
        v1                      = p[1];
        if (scale) {
            device const float4 * s = (device const float4 *) (sc + k);
            v0 *= s[0];
            v1 *= s[1];
        }
        const uint4 i0 = uint4(k) + uint4(0, 1, 2, 3);
        v0             = select(float4(0), v0, i0 < a.K);
        v1             = select(float4(0), v1, (i0 + 4) < a.K);
    }
    threadgroup float4 * d = (threadgroup float4 *) (Xs + tok * XS + kc);
    d[0]                   = v0;
    d[1]                   = v1;
}

// W tile from packed signs: TM rows x 32 columns, entry = +-so[m] (0 past M).
inline void load_w_bits(threadgroup float * Ws, device const uint * S, device const float * so, uint m0, uint kb,
                        constant BinArgs & a, uint tid) {
    const uint r = tid / 2, h = tid % 2, m = m0 + r;
    uint       bits = 0;
    float      s    = 0;
    if (m < a.M) {
        bits = S[(ulong) m * a.words + kb] >> (16 * h);
        s    = so[m];
    }
    threadgroup float * d = Ws + r * WS + 16 * h;
    for (uint j = 0; j < 16; j++) d[j] = ((bits >> j) & 1u) ? -s : s;
}

// W tile from BF16 rows: TM rows x 32 columns (0 past M).
inline void load_w_bf16(threadgroup float * Ws, device const ushort * W, uint m0, uint kb, constant BinArgs & a,
                        uint tid) {
    const uint           r = tid / 2, h = tid % 2, m = m0 + r;
    threadgroup float4 * d = (threadgroup float4 *) (Ws + r * WS + 16 * h);
    if (m < a.M) {
        device const ushort4 * p = (device const ushort4 *) (W + (ulong) m * a.K + 32 * kb + 16 * h);
        for (uint j = 0; j < 4; j++) d[j] = bf16x4(p[j]);
    } else {
        for (uint j = 0; j < 4; j++) d[j] = 0;
    }
}

// c[i][j] += X[16 sgt + 8 i .., 0..32] * W[32 sgm + 8 j .., 0..32]^T
inline void mma_tile(threadgroup const float * Xs, threadgroup const float * Ws, thread frag (&c)[2][4], uint sgt,
                     uint sgm) {
    for (uint kk = 0; kk < 32; kk += 8) {
        frag a0, a1, b;
        simdgroup_load(a0, Xs + (16 * sgt) * XS + kk, XS);
        simdgroup_load(a1, Xs + (16 * sgt + 8) * XS + kk, XS);
        for (uint j = 0; j < 4; j++) {
            simdgroup_load(b, Ws + (32 * sgm + 8 * j) * WS + kk, WS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c[0][j], a0, b, c[0][j]);
            simdgroup_multiply_accumulate(c[1][j], a1, b, c[1][j]);
        }
    }
}

inline void write_tile(threadgroup float * Cs, thread frag (&c)[2][4], device float * Y, uint t0, uint m0,
                       constant BinArgs & a, bool accumulate, uint sgt, uint sgm, uint tid) {
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 4; j++) simdgroup_store(c[i][j], Cs + (16 * sgt + 8 * i) * CS + 32 * sgm + 8 * j, CS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < TN * TM; e += 128) {
        const uint t = e / TM, m = e % TM;
        if (t0 + t < a.n && m0 + m < a.M) {
            device float * y = Y + (ulong) (t0 + t) * a.y_stride + m0 + m;
            const float    v = Cs[t * CS + m];
            *y               = accumulate ? *y + v : v;
        }
    }
}

#define MM_ATTRS                                                                                           \
    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],                 \
        ushort sg [[simdgroup_index_in_threadgroup]]

#define MM_SETUP                                                                                           \
    threadgroup float Xs[TN * XS];                                                                         \
    threadgroup float Ws[TM * WS];                                                                         \
    threadgroup float Cs[TN * CS];                                                                         \
    const uint        t0 = tg.y * TN, m0 = tg.x * TM, sgt = sg / 2, sgm = sg % 2;                         \
    frag              c[2][4];                                                                             \
    for (uint i = 0; i < 2; i++)                                                                           \
        for (uint j = 0; j < 4; j++) c[i][j] = frag(0);

kernel void lb_mm_stage1(device const uint * S0 [[buffer(0)]], device const uint * S1 [[buffer(1)]],
                         device const float * X [[buffer(2)]], device const float * sc0 [[buffer(3)]],
                         device const float * sc1 [[buffer(4)]], device const float * so0 [[buffer(5)]],
                         device const float * so1 [[buffer(6)]], device float * Y0 [[buffer(7)]],
                         device float * Y1 [[buffer(8)]], constant BinArgs & a [[buffer(9)]], MM_ATTRS) {
    MM_SETUP
    const bool p = tg.z != 0;
    for (uint kb = 0; kb < a.words; kb++) {
        load_x(Xs, X, p ? sc1 : sc0, true, t0, kb, a, tid);
        load_w_bits(Ws, p ? S1 : S0, p ? so1 : so0, m0, kb, a, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile(Xs, Ws, c, sgt, sgm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    write_tile(Cs, c, p ? Y1 : Y0, t0, m0, a, false, sgt, sgm, tid);
}

kernel void lb_mm_stage2(device const uint * S0 [[buffer(0)]], device const uint * S1 [[buffer(1)]],
                         device const float * X0 [[buffer(2)]], device const float * X1 [[buffer(3)]],
                         device const float * so0 [[buffer(4)]], device const float * so1 [[buffer(5)]],
                         device float * Y [[buffer(6)]], constant BinArgs & a [[buffer(7)]], MM_ATTRS) {
    MM_SETUP
    for (uint kb = 0; kb < a.words; kb++) {
        load_x(Xs, X0, X0, false, t0, kb, a, tid);
        load_w_bits(Ws, S0, so0, m0, kb, a, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile(Xs, Ws, c, sgt, sgm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_x(Xs, X1, X1, false, t0, kb, a, tid);
        load_w_bits(Ws, S1, so1, m0, kb, a, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile(Xs, Ws, c, sgt, sgm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    write_tile(Cs, c, Y, t0, m0, a, a.accumulate != 0, sgt, sgm, tid);
}

kernel void lb_mm_bf16(device const ushort * W [[buffer(0)]], device const float * X [[buffer(1)]],
                       device float * Y [[buffer(2)]], constant BinArgs & a [[buffer(3)]], MM_ATTRS) {
    MM_SETUP
    for (uint kb = 0; kb < a.words; kb++) {
        load_x(Xs, X, X, false, t0, kb, a, tid);
        load_w_bf16(Ws, W, m0, kb, a, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile(Xs, Ws, c, sgt, sgm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    write_tile(Cs, c, Y, t0, m0, a, false, sgt, sgm, tid);
}

// ----------------------------------- quantized embeddings and lm_head (LB-4)
// ggml block layouts (lb_quant.hpp). Type codes match rokaiko::lb::WType:
// 1 = Q8_0, 2 = Q4_K, 3 = Q6_K. Every kernel works in runs of 16 columns,
// which share one scale in all three types. Blocks are only 2-byte aligned
// (34 and 210 bytes), so everything is read bytewise or as ushort.

inline float half_at(device const uchar * p) { return float(as_type<half>(ushort(p[0] | (ushort(p[1]) << 8)))); }

template <uint T> inline uint qrow_bytes(uint K);
template <> inline uint qrow_bytes<1>(uint K) { return K / 32 * 34; }
template <> inline uint qrow_bytes<2>(uint K) { return K / 256 * 144; }
template <> inline uint qrow_bytes<3>(uint K) { return K / 256 * 210; }

// y[0..16) = columns [e, e + 16) of a row, e % 16 == 0. Same arithmetic as ggml's dequantize_row_*.
template <uint T> inline void dq16(device const uchar * row, uint e, thread float * y);

template <> inline void dq16<1>(device const uchar * row, uint e, thread float * y) {
    device const uchar * b = row + (e / 32) * 34;
    const float          d = half_at(b);
    device const char *  q = (device const char *) (b + 2 + e % 32);
    for (uint i = 0; i < 16; i++) y[i] = float(q[i]) * d;
}

template <> inline void dq16<2>(device const uchar * row, uint e, thread float * y) {
    device const uchar * b = row + (e / 256) * 144;
    const uint           w = e % 256, j = w / 32;
    device const uchar * sc = b + 4;
    uint                 s, m;
    if (j < 4) {
        s = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    const float          d1 = half_at(b) * float(s), m1 = half_at(b + 2) * float(m);
    device const uchar * q  = b + 16 + (j / 2) * 32 + w % 32;
    const uint           sh = (j & 1) * 4;
    for (uint i = 0; i < 16; i++) y[i] = d1 * float((q[i] >> sh) & 0xF) - m1;
}

template <> inline void dq16<3>(device const uchar * row, uint e, thread float * y) {
    device const uchar * b = row + (e / 256) * 210;
    const uint           w = e % 256, n = w / 128, s = (w % 128) / 32, l0 = w % 32;
    device const uchar * ql = b + n * 64 + (s & 1) * 32 + l0;
    device const uchar * qh = b + 128 + n * 32 + l0;
    const float          ds = half_at(b + 208) * float(((device const char *) b)[192 + n * 8 + l0 / 16 + 2 * s]);
    const uint           lsh = (s >> 1) * 4, hsh = 2 * s;
    for (uint i = 0; i < 16; i++) y[i] = ds * float(int(((ql[i] >> lsh) & 0xF) | (((qh[i] >> hsh) & 3) << 4)) - 32);
}

// Y[t, :] = dequantized row tok[t] of W. Grid: (E / 16, n).
template <uint T>
inline void embed_q(device const uchar * W, device const int * tok, device float * Y, uint E, uint2 gid) {
    if (gid.x * 16 >= E) return;
    float y[16];
    dq16<T>(W + (ulong) tok[gid.y] * qrow_bytes<T>(E), gid.x * 16, y);
    device float4 * o = (device float4 *) (Y + (ulong) gid.y * E + gid.x * 16);
    for (uint i = 0; i < 4; i++) o[i] = float4(y[4 * i], y[4 * i + 1], y[4 * i + 2], y[4 * i + 3]);
}

// Y[t, m] = sum_k X[t, k] * W[m, k], one simdgroup per row, K % 512 == 0.
template <uint T, uint NT>
inline void mv_q(device const uchar * W, device const float * X, device float * Y, constant BinArgs & a, uint3 tg,
                 ushort sg, ushort nsg, ushort lane) {
    const uint m = tg.x * nsg + sg;
    if (m >= a.M) return;
    device const uchar * row = W + (ulong) m * qrow_bytes<T>(a.K);
    const uint           t0  = tg.y * NT;
    float                acc[NT];
    for (uint t = 0; t < NT; t++) acc[t] = 0;
    for (uint k = lane * 16; k < a.K; k += 512) {
        float w[16];
        dq16<T>(row, k, w);
        for (uint t = 0; t < NT; t++)
            if (t0 + t < a.n) {
                device const float4 * x = (device const float4 *) (X + (ulong) (t0 + t) * a.x_stride + k);
                acc[t] += dot(float4(w[0], w[1], w[2], w[3]), x[0]) + dot(float4(w[4], w[5], w[6], w[7]), x[1]) +
                          dot(float4(w[8], w[9], w[10], w[11]), x[2]) + dot(float4(w[12], w[13], w[14], w[15]), x[3]);
            }
    }
    for (uint t = 0; t < NT; t++) {
        const float s = simd_sum(acc[t]);
        if (lane == 0 && t0 + t < a.n) Y[(ulong) (t0 + t) * a.y_stride + m] = s;
    }
}

// W tile from quantized rows: TM rows x 32 columns (0 past M).
template <uint T>
inline void load_w_q(threadgroup float * Ws, device const uchar * W, uint m0, uint kb, constant BinArgs & a, uint tid) {
    const uint          r = tid / 2, h = tid % 2, m = m0 + r;
    threadgroup float * d = Ws + r * WS + 16 * h;
    if (m < a.M) {
        float y[16];
        dq16<T>(W + (ulong) m * qrow_bytes<T>(a.K), 32 * kb + 16 * h, y);
        for (uint j = 0; j < 16; j++) d[j] = y[j];
    } else {
        for (uint j = 0; j < 16; j++) d[j] = 0;
    }
}

#define Q_KERNELS(T, NAME)                                                                                 \
    kernel void lb_embed_##NAME(device const uchar * W [[buffer(0)]], device const int * tok [[buffer(1)]], \
                                device float * Y [[buffer(2)]], constant uint & E [[buffer(3)]],           \
                                uint2 gid [[thread_position_in_grid]]) {                                   \
        embed_q<T>(W, tok, Y, E, gid);                                                                     \
    }                                                                                                      \
    kernel void lb_mv_##NAME##_1(device const uchar * W [[buffer(0)]], device const float * X [[buffer(1)]], \
                                 device float * Y [[buffer(2)]], constant BinArgs & a [[buffer(3)]], MV_ATTRS) { \
        mv_q<T, 1>(W, X, Y, a, tg, sg, nsg, lane);                                                         \
    }                                                                                                      \
    kernel void lb_mv_##NAME##_4(device const uchar * W [[buffer(0)]], device const float * X [[buffer(1)]], \
                                 device float * Y [[buffer(2)]], constant BinArgs & a [[buffer(3)]], MV_ATTRS) { \
        mv_q<T, 4>(W, X, Y, a, tg, sg, nsg, lane);                                                         \
    }                                                                                                      \
    kernel void lb_mm_##NAME(device const uchar * W [[buffer(0)]], device const float * X [[buffer(1)]],   \
                             device float * Y [[buffer(2)]], constant BinArgs & a [[buffer(3)]], MM_ATTRS) { \
        MM_SETUP                                                                                           \
        for (uint kb = 0; kb < a.words; kb++) {                                                            \
            load_x(Xs, X, X, false, t0, kb, a, tid);                                                       \
            load_w_q<T>(Ws, W, m0, kb, a, tid);                                                            \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
            mma_tile(Xs, Ws, c, sgt, sgm);                                                                 \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
        }                                                                                                  \
        write_tile(Cs, c, Y, t0, m0, a, false, sgt, sgm, tid);                                             \
    }

Q_KERNELS(1, q8_0)
Q_KERNELS(2, q4_k)
Q_KERNELS(3, q6_k)

// ------------------------------------------------------- everything else

// Y[t, :] = bf16 row tok[t] of W. Grid: (E / 4, n).
kernel void lb_embed(device const ushort * W [[buffer(0)]], device const int * tok [[buffer(1)]],
                     device float * Y [[buffer(2)]], constant uint & E [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x * 4 >= E) return;
    const ulong src                                               = (ulong) tok[gid.y] * E + gid.x * 4;
    ((device float4 *) (Y + (ulong) gid.y * E))[gid.x] = bf16x4(*(device const ushort4 *) (W + src));
}

// RMSNorm of one row per threadgroup: Y = X / sqrt(mean(X^2) + eps) * w. In place is allowed.
kernel void lb_rms(device const float * X [[buffer(0)]], device const float * Wt [[buffer(1)]],
                   device float * Y [[buffer(2)]], constant NormArgs & a [[buffer(3)]],
                   uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                   uint ntg [[threads_per_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort nsg [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float    part[32];
    device const float * x  = X + (ulong) row * a.x_stride;
    float                ss = 0;
    for (uint i = tid; i < a.d; i += ntg) ss += x[i] * x[i];
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = lane < nsg ? part[lane] : 0;
        v       = simd_sum(v);
        if (lane == 0) part[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float    inv = 1.0f / sqrt(part[0] / a.d + a.eps);
    device float * y   = Y + (ulong) row * a.y_stride;
    for (uint i = tid; i < a.d; i += ntg) y[i] = x[i] * inv * Wt[i];
}

// Per-head RMSNorm (when a.norm) then rotate-half RoPE, in place; one simdgroup per
// (token, head). HD is the head dimension (64 or 128): each lane holds HD/32 values,
// at lane + 32*j, and pairs value j with value j + HD/64 (offset HD/2).
template <uint HD>
inline void qk_norm_rope(device float * X, device const float * Wt, device const float * cs, device const float * sn,
                         constant RopeArgs & a, uint gid, ushort sg, ushort nsg, ushort lane) {
    constexpr uint NV = HD / 32, HALF = HD / 2;
    const uint     idx = gid * nsg + sg;
    if (idx >= a.n * a.heads) return;
    const uint     i = idx / a.heads, hh = idx % a.heads;
    device float * x = X + (ulong) i * a.stride + hh * HD;
    float          e[NV];
    for (uint j = 0; j < NV; j++) e[j] = x[lane + 32 * j];
    if (a.norm) {
        float ss = 0;
        for (uint j = 0; j < NV; j++) ss += e[j] * e[j];
        const float inv = 1.0f / sqrt(simd_sum(ss) / HD + a.eps);
        for (uint j = 0; j < NV; j++) e[j] = e[j] * inv * Wt[lane + 32 * j];
    }
    device const float * c = cs + (ulong) (a.pos0 + i) * HALF;
    device const float * s = sn + (ulong) (a.pos0 + i) * HALF;
    for (uint j = 0; j < NV / 2; j++) {
        const uint  f = lane + 32 * j;  // frequency index, < HALF
        const float x1 = e[j], x2 = e[j + NV / 2];
        x[f]        = x1 * c[f] - x2 * s[f];
        x[f + HALF] = x2 * c[f] + x1 * s[f];
    }
}

#define QK_ROPE_KERNEL(HD)                                                                                      \
    kernel void lb_qk_norm_rope_##HD(device float * X [[buffer(0)]], device const float * Wt [[buffer(1)]],     \
                                     device const float * cs [[buffer(2)]], device const float * sn [[buffer(3)]], \
                                     constant RopeArgs & a [[buffer(4)]], uint gid [[threadgroup_position_in_grid]], \
                                     ushort sg [[simdgroup_index_in_threadgroup]],                              \
                                     ushort nsg [[simdgroups_per_threadgroup]],                                 \
                                     ushort lane [[thread_index_in_simdgroup]]) {                               \
        qk_norm_rope<HD>(X, Wt, cs, sn, a, gid, sg, nsg, lane);                                                 \
    }
QK_ROPE_KERNEL(64)
QK_ROPE_KERNEL(128)

// Causal grouped-query attention for decode. One threadgroup of ATT_SG
// simdgroups per (token, head); each simdgroup takes every ATT_SG-th key with
// an online softmax, then the partial results are merged. Each lane holds
// HD/32 consecutive values of the head (a float2 or float4).
#define ATT_SG 8u

template <uint HD>
inline void attn(device const float * Q, device const float * Kc, device const float * Vc, device float * O,
                 constant AttnArgs & a, uint gid, ushort sg, ushort lane, threadgroup float * sm, threadgroup float * sl,
                 threadgroup vec<float, HD / 32> (*sacc)[32]) {
    typedef vec<float, HD / 32> V;
    const uint i = gid / a.H, hh = gid % a.H, kvh = hh / (a.H / a.Hk), len = a.pos0 + i + 1;
    const V    q = ((device const V *) (Q + (ulong) i * a.q_stride + hh * HD))[lane];
    float      m = -INFINITY, l = 0;
    V          acc = 0;
    for (uint j = sg; j < len; j += ATT_SG) {
        const ulong off = (ulong) j * a.kv_dim + kvh * HD;
        const V     k   = ((device const V *) (Kc + off))[lane];
        const float s   = simd_sum(dot(q, k)) * a.scale;
        const float mn  = max(m, s);
        const float cr  = exp(m - mn);
        const float p   = exp(s - mn);
        l               = l * cr + p;
        acc             = acc * cr + p * ((device const V *) (Vc + off))[lane];
        m               = mn;
    }
    if (lane == 0) {
        sm[sg] = m;
        sl[sg] = l;
    }
    sacc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = -INFINITY;
        for (uint g = 0; g < ATT_SG; g++) M = max(M, sm[g]);
        float L = 0;
        V     o = 0;
        for (uint g = 0; g < ATT_SG; g++) {
            const float f = sl[g] > 0 ? exp(sm[g] - M) : 0;
            L += sl[g] * f;
            o += sacc[g][lane] * f;
        }
        ((device V *) (O + (ulong) i * a.q_stride + hh * HD))[lane] = o / L;
    }
}

#define ATTN_KERNEL(HD)                                                                                         \
    kernel void lb_attn_##HD(device const float * Q [[buffer(0)]], device const float * Kc [[buffer(1)]],       \
                             device const float * Vc [[buffer(2)]], device float * O [[buffer(3)]],             \
                             constant AttnArgs & a [[buffer(4)]], uint gid [[threadgroup_position_in_grid]],    \
                             ushort sg [[simdgroup_index_in_threadgroup]],                                      \
                             ushort lane [[thread_index_in_simdgroup]]) {                                       \
        threadgroup float               sm[ATT_SG], sl[ATT_SG];                                                \
        threadgroup vec<float, HD / 32> sacc[ATT_SG][32];                                                      \
        attn<HD>(Q, Kc, Vc, O, a, gid, sg, lane, sm, sl, sacc);                                                 \
    }
ATTN_KERNEL(64)
ATTN_KERNEL(128)

// Prefill attention (n >= 16 tokens): flash-style with float32
// simdgroup_matrix. Each simdgroup owns 8 queries of one head and walks the
// keys in blocks of 8 up to the causal limit: S = Q K^T (HD/8 8x8 products over
// the head dimension), online softmax per query row, O = diag(corr) O + P V.
// Rows of Q past n are computed but not stored (Q and O buffers have 8 spare rows).
#define FA_SG 4u

template <uint HD>
inline void attn_prefill(device const float * Q, device const float * Kc, device const float * Vc, device float * O,
                         constant AttnArgs & a, uint2 tg, ushort sg, ushort lane, threadgroup float (*Ssh)[64],
                         threadgroup float (*Dsh)[64], threadgroup float (*Osh)[8 * HD]) {
    constexpr uint NB  = HD / 8;
    const uint     qb = tg.x * FA_SG + sg, hh = tg.y, kvh = hh / (a.H / a.Hk);
    if (qb * 8 >= a.n) return;
    const uint           q0 = qb * 8;
    threadgroup float *  S = Ssh[sg], *Dm = Dsh[sg], *Os = Osh[sg];
    device const float * Qp = Q + (ulong) q0 * a.q_stride + hh * HD;
    device const float * Kp = Kc + kvh * HD;
    device const float * Vp = Vc + kvh * HD;
    simdgroup_float8x8   qf[NB], of[NB], s, p, d, kf, vf;
    for (uint j = 0; j < NB; j++) {
        simdgroup_load(qf[j], Qp + 8 * j, a.q_stride);
        of[j] = simdgroup_float8x8(0);
    }
    for (uint i = lane; i < 64; i += 32) Dm[i] = 0;
    const uint r = lane / 4, c0 = (lane % 4) * 2;  // this lane's row and two columns of an 8x8 block
    float      m_r = -INFINITY, l_r = 0;
    const uint qpos_r = a.pos0 + q0 + r;                // absolute position of this lane's query row
    const uint last   = a.pos0 + min(q0 + 7, a.n - 1);  // last key any row of the block may see
    for (uint k0 = 0; k0 <= last; k0 += 8) {
        s = simdgroup_float8x8(0);
        for (uint j = 0; j < NB; j++) {
            simdgroup_load(kf, Kp + (ulong) k0 * a.kv_dim + 8 * j, a.kv_dim, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s, qf[j], kf, s);
        }
        simdgroup_store(s, S, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float s0 = S[r * 8 + c0] * a.scale, s1 = S[r * 8 + c0 + 1] * a.scale;
        if (k0 + c0 > qpos_r) s0 = -INFINITY;
        if (k0 + c0 + 1 > qpos_r) s1 = -INFINITY;
        float mx = max(s0, s1);
        mx       = max(mx, simd_shuffle_xor(mx, 1));
        mx       = max(mx, simd_shuffle_xor(mx, 2));
        const float m_new = max(m_r, mx);
        const float corr  = exp(m_r - m_new);
        const float p0 = exp(s0 - m_new), p1 = exp(s1 - m_new);
        float       ps = p0 + p1;
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 2);
        l_r               = l_r * corr + ps;
        m_r               = m_new;
        S[r * 8 + c0]     = p0;
        S[r * 8 + c0 + 1] = p1;
        if (c0 == 0) Dm[r * 8 + r] = corr;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(p, S, 8);
        simdgroup_load(d, Dm, 8);
        for (uint j = 0; j < NB; j++) {
            simdgroup_load(vf, Vp + (ulong) k0 * a.kv_dim + 8 * j, a.kv_dim);
            simdgroup_multiply(of[j], d, of[j]);
            simdgroup_multiply_accumulate(of[j], p, vf, of[j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (c0 == 0) Dm[r * 8 + r] = 1.0f / l_r;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(d, Dm, 8);
    for (uint j = 0; j < NB; j++) {
        simdgroup_multiply(of[j], d, of[j]);
        simdgroup_store(of[j], Os + 8 * j, HD);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 8 * (HD / 4); e += 32) {  // 8 rows x HD/4 float4
        const uint row = e / (HD / 4), c4 = e % (HD / 4);
        if (q0 + row < a.n)
            ((device float4 *) (O + (ulong) (q0 + row) * a.q_stride + hh * HD))[c4] =
                ((threadgroup float4 *) (Os + row * HD))[c4];
    }
}

#define ATTN_PREFILL_KERNEL(HD)                                                                                 \
    kernel void lb_attn_prefill_##HD(device const float * Q [[buffer(0)]], device const float * Kc [[buffer(1)]], \
                                     device const float * Vc [[buffer(2)]], device float * O [[buffer(3)]],     \
                                     constant AttnArgs & a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], \
                                     ushort sg [[simdgroup_index_in_threadgroup]],                              \
                                     ushort lane [[thread_index_in_simdgroup]]) {                               \
        threadgroup float Ssh[FA_SG][64], Dsh[FA_SG][64], Osh[FA_SG][8 * HD];                                  \
        attn_prefill<HD>(Q, Kc, Vc, O, a, tg, sg, lane, Ssh, Dsh, Osh);                                         \
    }
ATTN_PREFILL_KERNEL(64)
ATTN_PREFILL_KERNEL(128)

// X[t, j] += B[j] (the q, k and v biases of qwen2). a = (d, stride). Grid: n * d threads.
kernel void lb_bias(device float * X [[buffer(0)]], device const float * B [[buffer(1)]],
                    constant uint2 & a [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.x, j = gid % a.x;
    X[(ulong) t * a.y + j] += B[j];
}

// G = G * sigmoid(G) * U, elementwise.
kernel void lb_swiglu(device float * G [[buffer(0)]], device const float * U [[buffer(1)]],
                      constant uint & count [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    const float g = G[gid];
    G[gid]        = g / (1.0f + exp(-g)) * U[gid];
}
