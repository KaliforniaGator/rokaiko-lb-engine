// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// LittleBit engine on Vulkan (LB-9): the GPU backend for Windows and Linux, the
// counterpart of the Metal backend. It also runs on macOS through MoltenVK,
// which is how it is developed; Metal stays the macOS backend.
//
// The Vulkan loader is opened at run time (vulkan-1.dll, libvulkan.so.1,
// libvulkan.1.dylib), so a build with this backend still runs on machines
// without Vulkan; loading the model then fails with a clear message.
// Kernels are GLSL compute shaders (src/vk/*.comp) compiled to SPIR-V at build
// time and embedded in the library. Buffers are passed to them as device
// addresses in push constants (Vulkan 1.2 bufferDeviceAddress).
//
// The CPU engine in lb_model.hpp stays the correctness oracle.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lb_model.hpp"

namespace rokaiko::lb {

class VulkanModel : public Engine {
  public:
    static std::unique_ptr<VulkanModel> load(const std::string & model_path, int max_ctx, std::string & err);
    ~VulkanModel() override;

    const Config & config() const override;
    int            max_ctx() const override;
    const char *   name() const override { return "vulkan"; }
    void eval(const int32_t * tokens, int n, int pos, bool all_logits, std::vector<float> & logits) override;

    // The GPU in use and its driver, for example "Apple M5 (MoltenVK 1.4.2)".
    const std::string & device_name() const;
    // How prefill (16 or more tokens) multiplies the sign matrices: "float32 (...)" by
    // default; "cooperative-matrix f16" with ROKAIKO_LB_VULKAN_COOPMAT=1 on a device with
    // VK_KHR_cooperative_matrix (opt-in until checked on real GPUs).
    std::string prefill_path() const;
    // Bytes the backend allocated on the device: weights, KV cache and scratch.
    size_t allocated_bytes() const;

    struct Impl;

  private:
    VulkanModel() = default;
    std::unique_ptr<Impl> impl_;
};

// Single kernels on host arrays, for tests against the CPU kernels. Each call
// runs synchronously through the same dispatch code as VulkanModel.
class VulkanKernels {
  public:
    static std::unique_ptr<VulkanKernels> create(std::string & err);
    ~VulkanKernels();

    const std::string & device_name() const;
    std::string         prefill_path() const;
    // Prefill sign stages: 0 float32, 1 cooperative matrices (where supported),
    // 2 the cooperative-matrix kernel with its matrix operations emulated (where
    // float16 arithmetic is supported). Unsupported modes fall back to 0.
    bool coopmat_supported() const;
    bool coopmat_emulation_supported() const;
    void set_coopmat(int mode);

    // out[i*M + m] = so[m] * sum_{k<K} A[i*x_stride + k] * sc[k] * S(m, k). K % 32 == 0.
    // With norm_eps >= 0, A is RMS-normalized per row first (without a weight): A[i, k] / sqrt(mean_k A[i, k]^2 + eps).
    void stage1(const float * A, int n, int x_stride, const uint32_t * S, int M, int words, int K, const float * sc,
                const float * so, float * out, float norm_eps = -1.0f);

    // out[i*M + m] (+)= so0[m] * sum_{k<K} A0[i, k] S0(m, k) + so1[m] * sum_{k<K} A1[i, k] S1(m, k).
    // With bias, bias[m] is added too.
    void stage2(const float * A0, const float * A1, int n, int x_stride, const uint32_t * S0, const uint32_t * S1,
                int M, int words, int K, const float * so0, const float * so1, bool accumulate, float * out,
                const float * bias = nullptr);

    // Causal attention for n new tokens at positions pos0.. (q: [n][H*D]; kc, vc: [pos0 + n][Hk*D], already
    // holding the new tokens), as the model runs it: scaled by 1/sqrt(D), grouped-query heads. out: [n][H*D].
    void attention(const float * q, const float * kc, const float * vc, int n, int pos0, int H, int Hk, int D,
                   float * out);

    // out[i*M + m] = silu(gate) * up, each computed as stage2 without accumulate; n < 16. A, S and so are
    // ordered gate path 0, gate path 1, up path 0, up path 1.
    void glu(const float * const A[4], int n, int x_stride, const uint32_t * const S[4], int M, int words, int K,
             const float * const so[4], float * out);

    // out[i*M + m] = sum_k A[i*K + k] * W(m, k) for an embedding-shaped matrix of any WType.
    void qmat_matmul(const float * A, int n, const QMat & W, float * out);
    // out[i, :] = row tok[i] of W as float32.
    void embed(const QMat & W, const int32_t * tok, int n, float * out);

    struct Impl;

  private:
    VulkanKernels() = default;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rokaiko::lb
