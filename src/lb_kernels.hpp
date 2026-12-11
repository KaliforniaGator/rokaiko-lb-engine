// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// CPU kernels for the LittleBit reference engine (LB-1).
//
// Sign matrices are packed as in docs/LITTLEBIT.md: row-major, ceil(K/32)
// uint32 words per row, column k = bit (k % 32) of word k/32, LSB first,
// bit 1 = -1, bit 0 = +1, padding bits 0.
//
// Activation buffers given to the binary kernels have a row stride of
// kpad = 32 * words, with zeros in the padding columns.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace rokaiko::lb {

// Fixed pool; parallel_for splits [0, n) into contiguous ranges.
class ThreadPool {
  public:
    explicit ThreadPool(int threads);
    ~ThreadPool();
    int  size() const { return n_; }
    void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & fn);

  private:
    struct Impl;
    Impl * impl_;
    int    n_;
};

inline float bf16_to_f32(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    float    f;
    std::memcpy(&f, &u, 4);
    return f;
}

// C[i*ldc + r] = sum_k A[i*lda + k] * B[r*K + k] for i < n, r < rows (B row-major, rows x K).
// Accelerate on Apple, CBLAS with LB_BLAS_CBLAS (OpenBLAS), else a built-in kernel.
void gemm_nt(int n, int rows, int K, const float * A, int lda, const float * B, float * C, int ldc);

// What this build uses: "neon", "avx2" or "scalar"; "accelerate", "cblas" or "builtin".
const char * simd_name();
const char * gemm_name();

// out[i*M + m] = sum_k A[i*kpad + k] * S(m, k), for i < n, m < M.
// S is M rows of `words` packed words; kpad = 32 * words.
void binary_matmul(ThreadPool & pool, const float * A, int n, const uint32_t * S, int M, int words, float * out);

// Same contract, scalar and unoptimized: the test oracle for binary_matmul.
void binary_matmul_naive(const float * A, int n, const uint32_t * S, int M, int words, float * out);

// out[i*M + m] = sum_k A[i*K + k] * W(m, k) with W a BF16 [M, K] matrix.
void bf16_matmul(ThreadPool & pool, const float * A, int n, const uint16_t * W, int M, int K, float * out);

}  // namespace rokaiko::lb
