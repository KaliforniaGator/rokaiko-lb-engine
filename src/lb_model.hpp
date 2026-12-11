// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// LittleBit models: shared weight loading and the CPU reference engine (LB-1, LB-7).
//
// Everything outside the seven LittleBit projections per layer is the base
// architecture (Config::arch):
//   qwen3  RMSNorm, per-head q/k RMSNorm, rotate-half RoPE, grouped-query causal
//          attention, SwiGLU MLP;
//   llama  the same without q/k norms, optionally with Llama 3 RoPE scaling
//          (Llama 3.x, SmolLM2, Mistral without sliding window);
//   qwen2  llama plus biases on q, k and v (Qwen2, Qwen2.5).
// Embeddings and lm_head are BF16, or Q8_0/Q4_K/Q6_K in format version 2+
// (see lb_quant.hpp); with tied embeddings lm_head is the embedding matrix.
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
    std::string arch = "qwen3";  // base architecture: qwen3, llama or qwen2
    int         n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_vocab = 0;
    float       rope_theta = 0, rms_eps = 0;
    bool        qk_norm  = true;   // per-head RMSNorm on q and k before RoPE (qwen3)
    bool        qkv_bias = false;  // biases on the q, k and v projections (qwen2)
    bool        tied     = false;  // lm_head is the embedding matrix
    // Llama 3 RoPE frequency scaling; rope_factor 0 means none.
    float       rope_factor = 0, rope_low_freq = 0, rope_high_freq = 0;
    int         rope_orig_ctx = 0;
};

// The base architectures this engine runs, and what each implies.
bool arch_supported(const std::string & arch);
void arch_defaults(Config & c);  // sets qk_norm and qkv_bias from c.arch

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
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;  // q_norm, k_norm empty unless cfg.qk_norm
    std::vector<float> q_bias, k_bias, v_bias;               // empty unless cfg.qkv_bias
    LBLinear           q, k, v, o, gate, up, down;
};

// RoPE inverse frequencies [head_dim/2] in double, with Llama 3 scaling applied when configured.
std::vector<double> rope_inv_freq(const Config & g);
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
    QMat               embed, lm_head;  // [n_vocab, n_embd]; the same matrix when cfg.tied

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
