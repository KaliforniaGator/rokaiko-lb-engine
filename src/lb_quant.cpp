// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
#include "lb_quant.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <vector>

namespace rokaiko::lb {

const char * wtype_name(WType t) {
    switch (t) {
        case WType::BF16: return "BF16";
        case WType::Q8_0: return "Q8_0";
        case WType::Q4_K: return "Q4_K";
        case WType::Q6_K: return "Q6_K";
    }
    return "?";
}

bool wtype_from_name(const std::string & s, WType & t) {
    std::string u = s;
    for (char & c : u) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    for (WType x : {WType::BF16, WType::Q8_0, WType::Q4_K, WType::Q6_K})
        if (u == wtype_name(x)) {
            t = x;
            return true;
        }
    return false;
}

int wtype_block(WType t) {
    switch (t) {
        case WType::BF16: return 1;
        case WType::Q8_0: return 32;
        case WType::Q4_K: case WType::Q6_K: return 256;
    }
    return 1;
}

int wtype_block_bytes(WType t) {
    switch (t) {
        case WType::BF16: return 2;
        case WType::Q8_0: return 34;
        case WType::Q4_K: return 144;
        case WType::Q6_K: return 210;
    }
    return 2;
}

size_t wtype_row_bytes(WType t, int64_t cols) {
    if (cols % wtype_block(t)) throw std::runtime_error(std::string(wtype_name(t)) + " rows need a multiple of " +
                                                        std::to_string(wtype_block(t)) + " columns");
    return static_cast<size_t>(cols / wtype_block(t)) * wtype_block_bytes(t);
}

namespace {

uint16_t rd16(const uint8_t * p) { return static_cast<uint16_t>(p[0] | p[1] << 8); }

void scale_min_k4(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

}  // namespace

// Arithmetic order follows ggml's dequantize_row_* so results are bit-identical.
void dequant_row(const QMat & W, int64_t r, float * y) {
    const uint8_t * p  = W.row(r);
    const int64_t   nb = W.cols / wtype_block(W.type);
    switch (W.type) {
        case WType::BF16:
            for (int64_t i = 0; i < W.cols; i++) y[i] = bf16_to_f32(rd16(p + 2 * i));
            return;
        case WType::Q8_0:
            for (int64_t b = 0; b < nb; b++, p += 34) {
                const float d = fp16_to_f32(rd16(p));
                for (int l = 0; l < 32; l++) *y++ = static_cast<int8_t>(p[2 + l]) * d;
            }
            return;
        case WType::Q4_K:
            for (int64_t b = 0; b < nb; b++, p += 144) {
                const float     d = fp16_to_f32(rd16(p)), dmin = fp16_to_f32(rd16(p + 2));
                const uint8_t * sc = p + 4, *q = p + 16;
                for (int j = 0; j < 8; j += 2, q += 32) {
                    int s, m;
                    scale_min_k4(j, sc, s, m);
                    const float d1 = d * s, m1 = dmin * m;
                    scale_min_k4(j + 1, sc, s, m);
                    const float d2 = d * s, m2 = dmin * m;
                    for (int l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; l++) *y++ = d2 * (q[l] >> 4) - m2;
                }
            }
            return;
        case WType::Q6_K:
            for (int64_t b = 0; b < nb; b++, p += 210) {
                const float     d  = fp16_to_f32(rd16(p + 208));
                const uint8_t * ql = p, *qh = p + 128;
                const int8_t *  sc = reinterpret_cast<const int8_t *>(p + 192);
                for (int n = 0; n < 256; n += 128, y += 128, ql += 64, qh += 32, sc += 8)
                    for (int l = 0; l < 32; l++) {
                        const int is = l / 16;
                        const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l]      = d * sc[is] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
            }
            return;
    }
}

void qmat_matmul(ThreadPool & pool, const float * A, int n, const QMat & W, float * out) {
    const int M = static_cast<int>(W.rows), K = static_cast<int>(W.cols);
    if (W.type == WType::BF16) {
        bf16_matmul(pool, A, n, reinterpret_cast<const uint16_t *>(W.data), M, K, out);
        return;
    }
    // Rows are dequantized in blocks of kBlk and multiplied with BLAS.
    constexpr int kBlk    = 64;
    const int     nblocks = (M + kBlk - 1) / kBlk;
    pool.parallel_for(nblocks, [&](int64_t b, int64_t e) {
        std::vector<float> blk(static_cast<size_t>(kBlk) * K);
        for (int64_t bi = b; bi < e; bi++) {
            const int m0 = static_cast<int>(bi) * kBlk, rows = std::min(kBlk, M - m0);
            for (int r = 0; r < rows; r++) dequant_row(W, m0 + r, blk.data() + static_cast<size_t>(r) * K);
            if (n == 1) cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, K, 1.f, blk.data(), K, A, 1, 0.f, out + m0, 1);
            else
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, rows, K, 1.f, A, K, blk.data(), K, 0.f,
                            out + m0, M);
        }
    });
}

}  // namespace rokaiko::lb
