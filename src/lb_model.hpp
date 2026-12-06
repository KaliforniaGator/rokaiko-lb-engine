// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// LittleBit Qwen3 model: shared weight loading and the CPU reference engine (LB-1).
//
// Everything outside the seven LittleBit projections per layer is plain
// Qwen3: RMSNorm, per-head q/k RMSNorm, NeoX-style RoPE, grouped-query
// causal attention, SwiGLU MLP, untied embeddings and lm_head (BF16, or
// Q8_0/Q4_K/Q6_K in format version 2, see lb_quant.hpp).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lb_kernels.hpp"
#include "lb_quant.hpp"
#include "lb_gguf.hpp"
#include "lb_safetensors.hpp"

namespace rokaiko::lb {

struct Config {
    int   n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_vocab = 0;
    float rope_theta = 0, rms_eps = 0;
};

// One factorized path: W = diag(u1) U diag(v1*u2) V diag(v2). Scales keep their stored signs.
struct LBPath {
    const uint32_t *   U = nullptr;  // [d_out, u_words]
    const uint32_t *   V = nullptr;  // [r, v_words]
    std::vector<float> u1, lat, v2;  // lat = v1 * u2
};

struct LBLinear {
    int    d_out = 0, d_in = 0, r = 0, u_words = 0, v_words = 0;
    LBPath main, res;
};

struct Layer {
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
    LBLinear           q, k, v, o, gate, up, down;
};

// RoPE cos/sin tables [pos][head_dim/2], computed in double (rotate-half convention).
void rope_tables(const Config & g, int max_ctx, std::vector<float> & cos_t, std::vector<float> & sin_t);

// The validated checkpoint, shared by the CPU and Metal backends. Large
// tensors point into the memory-mapped file; scale vectors are float copies.
struct Weights {
    Config             cfg;
    std::string        format;  // "gguf" (docs/LITTLEBIT-GGUF.md) or "safetensors" (HF checkpoint)
    Safetensors        st;      // open when format == "safetensors"
    Gguf               gg;      // open when format == "gguf"
    std::vector<Layer> layers;
    std::vector<float> out_norm;
    QMat               embed, lm_head;  // [n_vocab, n_embd]

    // The whole mapped file (page-aligned), for zero-copy GPU buffers.
    const void * map_base() const { return format == "gguf" ? gg.map_base() : st.map_base(); }
    size_t       map_size() const { return format == "gguf" ? gg.map_size() : st.map_size(); }

    // A LittleBit GGUF, or an HF LittleBit safetensors file with config.json next to it.
    // nullptr and err on any mismatch.
    static std::unique_ptr<Weights> load(const std::string & model_path, std::string & err);
};

// A backend that runs the model: Model (CPU reference) or MetalModel (lb_metal.hpp).
class Engine {
  public:
    virtual ~Engine() = default;
    virtual const Config & config() const = 0;
    virtual int            max_ctx() const = 0;
    virtual const char *   name() const = 0;

    // Runs n tokens at positions [pos, pos+n). Earlier positions must already
    // be in the KV cache. Writes n * n_vocab logits if all_logits, else only
    // the last token's n_vocab logits.
    virtual void eval(const int32_t * tokens, int n, int pos, bool all_logits, std::vector<float> & logits) = 0;
};

// CPU reference engine (LB-1), the correctness oracle for the Metal backend.
class Model : public Engine {
  public:
    static std::unique_ptr<Model> load(const std::string & model_path, int threads, int max_ctx, std::string & err);

    const Config & config() const override { return w_->cfg; }
    int            max_ctx() const override { return max_ctx_; }
    const char *   name() const override { return "cpu"; }
    void eval(const int32_t * tokens, int n, int pos, bool all_logits, std::vector<float> & logits) override;

  private:
    void linear(const LBLinear & L, const float * x, int n, float * y);

    std::unique_ptr<Weights>    w_;
    std::unique_ptr<ThreadPool> pool_;
    int                         max_ctx_ = 0;
    std::vector<float>          k_cache_, v_cache_;  // [layer][pos][head_kv][head_dim]
    std::vector<float>          rope_cos_, rope_sin_;  // [pos][head_dim/2]
};

}  // namespace rokaiko::lb
