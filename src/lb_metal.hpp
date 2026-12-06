// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// LittleBit Qwen3 engine on Metal (LB-2).
//
// The GPU reads the checkpoint straight from the memory-mapped safetensors
// file (a no-copy shared buffer), so loading costs no copy of the 3 GB file.
// Only the scale and norm vectors (about 12 MB) are uploaded as float32.
// The CPU engine in lb_model.hpp stays the correctness oracle.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lb_model.hpp"

namespace rokaiko::lb {

class MetalModel : public Engine {
  public:
    static std::unique_ptr<MetalModel> load(const std::string & model_path, int max_ctx, std::string & err);
    ~MetalModel() override;

    const Config & config() const override;
    int            max_ctx() const override;
    const char *   name() const override { return "metal"; }
    void eval(const int32_t * tokens, int n, int pos, bool all_logits, std::vector<float> & logits) override;

    // Bytes the backend allocated on the device (KV cache and scratch), not counting the mapped file.
    size_t allocated_bytes() const;

    // Which kernels run tiled prefill: "tensor" (M5 tensor units, half
    // activations) or "simdgroup" (float32 simdgroup_matrix, every Apple GPU).
    const char * prefill_kernels() const;

    struct Impl;

  private:
    MetalModel() = default;
    std::unique_ptr<Impl> impl_;
};

// Single kernels on host arrays, for tests against the CPU kernels. Each call
// runs synchronously. The same dispatch code drives MetalModel, including the
// switch from matrix-vector kernels to tiled kernels at kTiledMinTokens.
class MetalKernels {
  public:
    static constexpr int kTiledMinTokens = 16;

    static std::unique_ptr<MetalKernels> create(std::string & err);
    ~MetalKernels();

    // Whether the tensor-unit prefill kernels are available on this GPU, and
    // which family the tiled paths use (the setter only enables them if available).
    bool tensor_available() const;
    void use_tensor(bool on);

    // out[i*M + m] = so[m] * sum_{k<K} A[i*x_stride + k] * sc[k] * S(m, k). K % 32 == 0.
    void stage1(const float * A, int n, int x_stride, const uint32_t * S, int M, int words, int K, const float * sc,
                const float * so, float * out);

    // out[i*M + m] (+)= so0[m] * sum_{k<K} A0[i, k] S0(m, k) + so1[m] * sum_{k<K} A1[i, k] S1(m, k).
    // A0 and A1 have row stride x_stride >= 32 * words; columns at or past K are ignored.
    void stage2(const float * A0, const float * A1, int n, int x_stride, const uint32_t * S0, const uint32_t * S1,
                int M, int words, int K, const float * so0, const float * so1, bool accumulate, float * out);

    // out[i*M + m] = sum_k A[i*K + k] * W(m, k), W BF16 [M, K], K % 256 == 0.
    void bf16_matmul(const float * A, int n, const uint16_t * W, int M, int K, float * out);

    // The same for any embedding-shaped matrix (lm_head, LB-4). Quantized types need K % 512 == 0.
    void qmat_matmul(const float * A, int n, const QMat & W, float * out);
    // out[i, :] = row tok[i] of W as float32 (token_embd).
    void embed(const QMat & W, const int32_t * tok, int n, float * out);

    // A whole factorized layer (both paths) on host arrays, through the same
    // dispatch as MetalModel. lut selects the lookup-table kernels for n == 1.
    struct Factorized {
        int              d_out = 0, d_in = 0, r = 0;
        const uint32_t * U[2]  = {};  // [d_out, ceil(r/32)]
        const uint32_t * V[2]  = {};  // [r, d_in/32]
        const float *    u1[2] = {}, *lat[2] = {}, *v2[2] = {};
    };
    void linear(const Factorized & L, const float * x, int n, float * y, bool lut);

    // GPU microseconds per dispatch, averaged over `reps` dispatches of one
    // kernel on random device data (kind: "stage1", "stage2", "bf16", "q8_0", "q4_k" or "q6_k").
    double time_kernel(const std::string & kind, int M, int K, int n, int reps);
    // GPU microseconds per whole factorized layer (both stages, both paths).
    double time_linear(int d_out, int d_in, int r, int n, bool lut, int reps);

    struct Impl;

  private:
    MetalKernels() = default;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rokaiko::lb
