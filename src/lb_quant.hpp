// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Weight matrices for token_embd and output (lm_head) in LittleBit GGUF
// format version 2 (LB-4): BF16 or one of three standard ggml block types.
//
// The block layouts are ggml's own (ggml-common.h in the pinned llama.cpp),
// so the files stay readable by ordinary GGUF tools. Dequantization here is
// Rokaiko's own code; lb_quant_test checks it against ggml's dequantizers.
//
//   Q8_0  32 values per 34-byte block:  fp16 d, int8 q[32];          x = d * q
//   Q4_K 256 values per 144-byte block: fp16 d, fp16 dmin, 12 bytes of 6-bit
//         scales and mins for 8 sub-blocks of 32, 4-bit q[256];       x = d*sc*q - dmin*m
//   Q6_K 256 values per 210-byte block: ql[128] low nibbles, qh[64] high 2 bits,
//         int8 scales[16] for 16 sub-blocks of 16, fp16 d;            x = d*sc*(q - 32)
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "lb_kernels.hpp"

namespace rokaiko::lb {

enum class WType : uint32_t { BF16 = 0, Q8_0 = 1, Q4_K = 2, Q6_K = 3 };

// ggml type ids, as stored in GGUF tensor infos.
constexpr uint32_t GGML_TYPE_Q8_0_ID = 8, GGML_TYPE_Q4_K_ID = 12, GGML_TYPE_Q6_K_ID = 14;

const char * wtype_name(WType t);                            // "BF16", "Q8_0", "Q4_K", "Q6_K"
bool         wtype_from_name(const std::string & s, WType & t);  // also accepts lower case
int          wtype_block(WType t);                           // values per block (1 for BF16)
int          wtype_block_bytes(WType t);                     // bytes per block
size_t       wtype_row_bytes(WType t, int64_t cols);         // cols must be a multiple of the block

inline float fp16_to_f32(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu;
    uint32_t       u;
    if (e == 0) {
        if (m == 0) u = s;
        else {  // subnormal: renormalize
            int      ex = -1;
            uint32_t mm = m;
            do { ex++; mm <<= 1; } while (!(mm & 0x400u));
            u = s | static_cast<uint32_t>(127 - 15 - ex) << 23 | (mm & 0x3ffu) << 13;
        }
    } else if (e == 31) u = s | 0x7f800000u | m << 13;
    else u = s | (e + 112) << 23 | m << 13;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// A [rows, cols] row-major weight matrix in the mapped file.
struct QMat {
    WType           type = WType::BF16;
    const uint8_t * data = nullptr;
    int64_t         rows = 0, cols = 0;

    size_t          row_bytes() const { return wtype_row_bytes(type, cols); }
    const uint8_t * row(int64_t r) const { return data + static_cast<size_t>(r) * row_bytes(); }
};

// out[0..cols) = row r, dequantized to float32.
void dequant_row(const QMat & W, int64_t r, float * out);

// out[i*M + m] = sum_k A[i*K + k] * W(m, k), M = W.rows, K = W.cols.
void qmat_matmul(ThreadPool & pool, const float * A, int n, const QMat & W, float * out);

}  // namespace rokaiko::lb
