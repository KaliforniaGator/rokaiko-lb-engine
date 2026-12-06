// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Tensor-unit prefill kernels for the LittleBit engine (LB-2b).
//
// Appended to lb_kernels.metal and compiled with Metal Shading Language 4.0,
// only on GPUs with neural accelerators in the GPU cores (Apple10 family, M5
// and later, macOS 26+). Everywhere else the float32 simdgroup_matrix kernels
// in lb_kernels.metal run instead.
//
// Each threadgroup (4 simdgroups) computes a tile of 64 tokens x 64 output
// rows with mpp::tensor_ops::matmul2d. Per 32-column step it stages:
//   A: activations, converted to half (scaled by the input scale in stage 1),
//   B: the +-1 tile expanded from the packed bits as int8 (exact),
// and accumulates in float32. Output scales are applied in float32 at store.
// Half activations are the price of the tensor units: on the M5, float32
// operands run at float32 ALU speed (3.7 TFLOPS), half x int8 at about 10.

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

#define XT_T 64u  // tokens per tile
#define XT_R 64u  // output rows per tile
#define XT_K 32u  // columns per step (one packed word)

typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>   xt_a_t;
typedef tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> xt_b_t;
typedef tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> xt_bf_t;

constexpr constant auto xt_desc =
    matmul2d_descriptor(XT_T, XT_R, XT_K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
typedef matmul2d<xt_desc, execution_simdgroups<4>> xt_op_t;

// A tile [token][k]: XT_T x XT_K halves from float X, scaled when `scale`, zero past n or K.
inline void xt_load_a(threadgroup half * As, device const float * X, device const float * sc, bool scale, uint t0,
                      uint kb, constant BinArgs & a, uint tid) {
    const uint             tok = tid / 2, kc = (tid % 2) * 16, k = 32 * kb + kc;
    threadgroup half4 *    d   = (threadgroup half4 *) (As + tok * XT_K + kc);
    if (t0 + tok < a.n) {
        device const float4 * p = (device const float4 *) (X + (ulong) (t0 + tok) * a.x_stride + k);
        for (uint j = 0; j < 4; j++) {
            float4 v = p[j];
            if (scale) v *= ((device const float4 *) (sc + k))[j];
            const uint4 idx = uint4(k + 4 * j) + uint4(0, 1, 2, 3);
            d[j]            = half4(select(float4(0), v, idx < a.K));
        }
    } else {
        for (uint j = 0; j < 4; j++) d[j] = half4(0);
    }
}

// B tile [row][k]: XT_R x XT_K signs (+1 / -1) as int8.
inline void xt_load_b(threadgroup int8_t * Bs, device const uint * S, uint m0, uint kb, constant BinArgs & a,
                      uint tid) {
    const uint           r = tid / 2, h = tid % 2, m = m0 + r;
    const uint           bits = m < a.M ? S[(ulong) m * a.words + kb] >> (16 * h) : 0;
    threadgroup char4 *  d    = (threadgroup char4 *) (Bs + r * XT_K + 16 * h);
    for (uint j = 0; j < 4; j++) {
        const uint nib = bits >> (4 * j);
        d[j]           = char4(1) - char4((uint4(nib, nib >> 1, nib >> 2, nib >> 3) & 1u) * 2);
    }
}

// B tile [row][k] from BF16 rows (lm_head), zero past M.
inline void xt_load_bf16(threadgroup bfloat * Bs, device const ushort * W, uint m0, uint kb, constant BinArgs & a,
                         uint tid) {
    const uint            r = tid / 2, h = tid % 2, m = m0 + r;
    threadgroup ushort4 * d = (threadgroup ushort4 *) (Bs + r * XT_K + 16 * h);
    if (m < a.M) {
        device const ushort4 * p = (device const ushort4 *) (W + (ulong) m * a.K + 32 * kb + 16 * h);
        for (uint j = 0; j < 4; j++) d[j] = p[j];
    } else {
        for (uint j = 0; j < 4; j++) d[j] = ushort4(0);
    }
}

#define XT_ATTRS                                                                                           \
    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]

kernel void lb_xt_stage1(device const uint * S0 [[buffer(0)]], device const uint * S1 [[buffer(1)]],
                         device const float * X [[buffer(2)]], device const float * sc0 [[buffer(3)]],
                         device const float * sc1 [[buffer(4)]], device const float * so0 [[buffer(5)]],
                         device const float * so1 [[buffer(6)]], device float * Y0 [[buffer(7)]],
                         device float * Y1 [[buffer(8)]], constant BinArgs & a [[buffer(9)]], XT_ATTRS) {
    threadgroup half   As[XT_T * XT_K];
    threadgroup int8_t Bs[XT_R * XT_K];
    const uint         t0 = tg.y * XT_T, m0 = tg.x * XT_R;
    const bool         p  = tg.z != 0;
    xt_op_t            op;
    xt_a_t             tA(As, dextents<int32_t, 2>(XT_K, XT_T));
    xt_b_t             tB(Bs, dextents<int32_t, 2>(XT_K, XT_R));
    auto               c = op.get_destination_cooperative_tensor<xt_a_t, xt_b_t, float>();
    for (uint16_t i = 0; i < c.get_capacity(); ++i)
        if (c.is_valid_element(i)) c[i] = 0;
    for (uint kb = 0; kb < a.words; kb++) {
        xt_load_a(As, X, p ? sc1 : sc0, true, t0, kb, a, tid);
        xt_load_b(Bs, p ? S1 : S0, m0, kb, a, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device const float * so = p ? so1 : so0;
    device float *       Y  = p ? Y1 : Y0;
    for (uint16_t i = 0; i < c.get_capacity(); ++i)
        if (c.is_valid_element(i)) {
            const auto idx = c.get_multidimensional_index(i);
            const uint t = t0 + idx[1], m = m0 + idx[0];
            if (t < a.n && m < a.M) Y[(ulong) t * a.y_stride + m] = c[i] * so[m];
        }
}

kernel void lb_xt_stage2(device const uint * S0 [[buffer(0)]], device const uint * S1 [[buffer(1)]],
                         device const float * X0 [[buffer(2)]], device const float * X1 [[buffer(3)]],
                         device const float * so0 [[buffer(4)]], device const float * so1 [[buffer(5)]],
                         device float * Y [[buffer(6)]], constant BinArgs & a [[buffer(7)]], XT_ATTRS) {
    threadgroup half   As0[XT_T * XT_K], As1[XT_T * XT_K];
    threadgroup int8_t Bs0[XT_R * XT_K], Bs1[XT_R * XT_K];
    const uint         t0 = tg.y * XT_T, m0 = tg.x * XT_R;
    xt_op_t            op;
    xt_a_t             tA0(As0, dextents<int32_t, 2>(XT_K, XT_T)), tA1(As1, dextents<int32_t, 2>(XT_K, XT_T));
    xt_b_t             tB0(Bs0, dextents<int32_t, 2>(XT_K, XT_R)), tB1(Bs1, dextents<int32_t, 2>(XT_K, XT_R));
    auto               c0 = op.get_destination_cooperative_tensor<xt_a_t, xt_b_t, float>();
    auto               c1 = op.get_destination_cooperative_tensor<xt_a_t, xt_b_t, float>();
    for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = c1[i] = 0;
    for (uint kb = 0; kb < a.words; kb++) {
        xt_load_a(As0, X0, X0, false, t0, kb, a, tid);
        xt_load_a(As1, X1, X1, false, t0, kb, a, tid);
        xt_load_b(Bs0, S0, m0, kb, a, tid);
        xt_load_b(Bs1, S1, m0, kb, a, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA0, tB0, c0);
        op.run(tA1, tB1, c1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) {
            const auto idx = c0.get_multidimensional_index(i);
            const uint t = t0 + idx[1], m = m0 + idx[0];
            if (t < a.n && m < a.M) {
                device float * y = Y + (ulong) t * a.y_stride + m;
                const float    v = c0[i] * so0[m] + c1[i] * so1[m];
                *y               = a.accumulate ? *y + v : v;
            }
        }
}

typedef matmul2d<xt_desc, execution_simdgroups<4>> xt_op_bf_t;

kernel void lb_xt_bf16(device const ushort * W [[buffer(0)]], device const float * X [[buffer(1)]],
                       device float * Y [[buffer(2)]], constant BinArgs & a [[buffer(3)]], XT_ATTRS) {
    threadgroup half   As[XT_T * XT_K];
    threadgroup bfloat Bs[XT_R * XT_K];
    const uint         t0 = tg.y * XT_T, m0 = tg.x * XT_R;
    xt_op_bf_t         op;
    xt_a_t             tA(As, dextents<int32_t, 2>(XT_K, XT_T));
    xt_bf_t            tB(Bs, dextents<int32_t, 2>(XT_K, XT_R));
    auto               c = op.get_destination_cooperative_tensor<xt_a_t, xt_bf_t, float>();
    for (uint16_t i = 0; i < c.get_capacity(); ++i)
        if (c.is_valid_element(i)) c[i] = 0;
    for (uint kb = 0; kb < a.words; kb++) {
        xt_load_a(As, X, X, false, t0, kb, a, tid);
        xt_load_bf16(Bs, W, m0, kb, a, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < c.get_capacity(); ++i)
        if (c.is_valid_element(i)) {
            const auto idx = c.get_multidimensional_index(i);
            const uint t = t0 + idx[1], m = m0 + idx[0];
            if (t < a.n && m < a.M) Y[(ulong) t * a.y_stride + m] = c[i];
        }
}

// Quantized lm_head (LB-4): the B tile is dequantized to half, not bfloat,
// for 11 mantissa bits. Only the all-logits path (perplexity) reaches this.
typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> xt_bh_t;

template <uint T>
inline void xt_load_q(threadgroup half * Bs, device const uchar * W, uint m0, uint kb, constant BinArgs & a, uint tid) {
    const uint         r = tid / 2, h = tid % 2, m = m0 + r;
    threadgroup half * d = Bs + r * XT_K + 16 * h;
    if (m < a.M) {
        float y[16];
        dq16<T>(W + (ulong) m * qrow_bytes<T>(a.K), 32 * kb + 16 * h, y);
        for (uint j = 0; j < 16; j++) d[j] = half(y[j]);
    } else {
        for (uint j = 0; j < 16; j++) d[j] = 0;
    }
}

template <uint T>
inline void xt_q(device const uchar * W, device const float * X, device float * Y, constant BinArgs & a, uint3 tg,
                 ushort tid, threadgroup half * As, threadgroup half * Bs) {
    const uint t0 = tg.y * XT_T, m0 = tg.x * XT_R;
    xt_op_t    op;
    xt_a_t     tA(As, dextents<int32_t, 2>(XT_K, XT_T));
    xt_bh_t    tB(Bs, dextents<int32_t, 2>(XT_K, XT_R));
    auto       c = op.get_destination_cooperative_tensor<xt_a_t, xt_bh_t, float>();
    for (uint16_t i = 0; i < c.get_capacity(); ++i)
        if (c.is_valid_element(i)) c[i] = 0;
    for (uint kb = 0; kb < a.words; kb++) {
        xt_load_a(As, X, X, false, t0, kb, a, tid);
        xt_load_q<T>(Bs, W, m0, kb, a, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < c.get_capacity(); ++i)
        if (c.is_valid_element(i)) {
            const auto idx = c.get_multidimensional_index(i);
            const uint t = t0 + idx[1], m = m0 + idx[0];
            if (t < a.n && m < a.M) Y[(ulong) t * a.y_stride + m] = c[i];
        }
}

#define XT_Q_KERNEL(T, NAME)                                                                               \
    kernel void lb_xt_##NAME(device const uchar * W [[buffer(0)]], device const float * X [[buffer(1)]],   \
                             device float * Y [[buffer(2)]], constant BinArgs & a [[buffer(3)]], XT_ATTRS) { \
        threadgroup half As[XT_T * XT_K];                                                                  \
        threadgroup half Bs[XT_R * XT_K];                                                                  \
        xt_q<T>(W, X, Y, a, tg, tid, As, Bs);                                                              \
    }

XT_Q_KERNEL(1, q8_0)
XT_Q_KERNEL(2, q4_k)
XT_Q_KERNEL(3, q6_k)
