// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
#include "lb_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace rokaiko::lb {

namespace {

// A vector tensor (scale, norm or bias) as float; BF16, F16 and F32 are accepted
// (LittleBit-2 exports may store FP16 scales).
std::vector<float> fvec(const Tensor & t) {
    std::vector<float> out(static_cast<size_t>(t.numel()));
    if (t.dtype == "F32") {
        std::memcpy(out.data(), t.data, out.size() * 4);
        return out;
    }
    const auto * p = reinterpret_cast<const uint16_t *>(t.data);
    if (t.dtype == "BF16")
        for (size_t i = 0; i < out.size(); i++) out[i] = bf16_to_f32(p[i]);
    else if (t.dtype == "F16")
        for (size_t i = 0; i < out.size(); i++) out[i] = fp16_to_f32(p[i]);
    else throw std::runtime_error("vector tensor has type " + t.dtype + " (BF16, F16 or F32 expected)");
    return out;
}

// Looks up a vector tensor of any float type and checks its shape.
template <class File>
std::vector<float> vec(const File & f, const std::string & name, std::vector<int64_t> shape) {
    const Tensor * t = f.find(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    return fvec(f.get(name, t->dtype, std::move(shape)));
}

int64_t i64_scalar(const Tensor & t) {
    int64_t v;
    std::memcpy(&v, t.data, 8);
    return v;
}

// Fills one factorized path from its tensors and checks the documented layout.
void fill_path(LBPath & P, const Tensor & U, const Tensor & V, std::vector<float> u1, const std::vector<float> & u2,
               const std::vector<float> & v1, std::vector<float> v2, const LBLinear & L, const std::string & name) {
    P.U  = reinterpret_cast<const uint32_t *>(U.data);
    P.V  = reinterpret_cast<const uint32_t *>(V.data);
    P.u1 = std::move(u1);
    P.v2 = std::move(v2);
    P.lat.resize(L.r);
    for (int i = 0; i < L.r; i++) P.lat[i] = v1[i] * u2[i];
    // Padding bits in U must be 0 (sign +1); the kernels rely on zero-padded activations instead,
    // but a non-zero padding bit means the file is not in the documented layout.
    if (L.r % 32)
        for (int m = 0; m < L.d_out; m++)
            if (P.U[static_cast<size_t>(m) * L.u_words + L.u_words - 1] >> (L.r % 32))
                throw std::runtime_error(name + ": non-zero padding bits in U");
}

void check_dims(const LBLinear & L, const std::string & p) {
    if (L.r <= 0 || L.d_in % 32 != 0) throw std::runtime_error(p + ": unsupported rank or input width");
}

void check_config(const Config & c) {
    if (c.n_layer <= 0 || c.n_embd <= 0 || c.n_ff <= 0 || c.n_vocab <= 0 || c.n_head <= 0 || c.n_head_kv <= 0 ||
        c.n_head % c.n_head_kv || c.head_dim <= 0 || c.head_dim % 2)
        throw std::runtime_error("unsupported head layout or hyperparameters");
    if (c.rope_factor != 0 && (c.rope_factor < 1 || c.rope_low_freq <= 0 || c.rope_high_freq <= c.rope_low_freq ||
                               c.rope_orig_ctx <= 0))
        throw std::runtime_error("invalid Llama 3 RoPE scaling parameters");
}

// HF LittleBit safetensors names (docs/LITTLEBIT.md).
LBLinear load_linear(const Safetensors & st, const std::string & p, int d_out, int d_in) {
    LBLinear L;
    L.d_out   = d_out;
    L.d_in    = d_in;
    L.r       = static_cast<int>(i64_scalar(st.get(p + "._split_dim_final", "I64", {})));
    L.u_words = (L.r + 31) / 32;
    L.v_words = (d_in + 31) / 32;
    check_dims(L, p);
    for (const char * s : {"", "_R"}) {
        const std::string sfx = s;
        const Tensor &    us  = st.get(p + ".U" + sfx + "_shape", "I64", {2});
        const Tensor &    vs  = st.get(p + ".V" + sfx + "_shape", "I64", {2});
        int64_t           u[2], v[2];
        std::memcpy(u, us.data, 16);
        std::memcpy(v, vs.data, 16);
        if (u[0] != d_out || u[1] != L.r || v[0] != L.r || v[1] != d_in)
            throw std::runtime_error(p + sfx + ": stored U/V shapes do not match the layer");
        fill_path(sfx.empty() ? L.main : L.res, st.get(p + ".U" + sfx + "_packed", "I32", {d_out, L.u_words}),
                  st.get(p + ".V" + sfx + "_packed", "I32", {L.r, L.v_words}), vec(st, p + ".u1" + sfx, {1, d_out}),
                  vec(st, p + ".u2" + sfx, {1, L.r}), vec(st, p + ".v1" + sfx, {1, L.r}),
                  vec(st, p + ".v2" + sfx, {1, d_in}), L, p + sfx);
    }
    return L;
}

// LittleBit GGUF names (docs/LITTLEBIT-GGUF.md); the rank is the length of lb_u2.
LBLinear load_linear(const Gguf & g, const std::string & p, int d_out, int d_in) {
    LBLinear       L;
    const Tensor * u2 = g.find(p + ".lb_u2");
    if (!u2 || u2->shape.size() != 1) throw std::runtime_error("missing or malformed tensor " + p + ".lb_u2");
    L.d_out   = d_out;
    L.d_in    = d_in;
    L.r       = static_cast<int>(u2->shape[0]);
    L.u_words = (L.r + 31) / 32;
    L.v_words = (d_in + 31) / 32;
    check_dims(L, p);
    for (const char * s : {"", "_r"}) {
        const std::string sfx = s;
        fill_path(sfx.empty() ? L.main : L.res, g.get(p + ".lb_u" + sfx, "I32", {d_out, L.u_words}),
                  g.get(p + ".lb_v" + sfx, "I32", {L.r, L.v_words}), vec(g, p + ".lb_u1" + sfx, {d_out}),
                  vec(g, p + ".lb_u2" + sfx, {L.r}), vec(g, p + ".lb_v1" + sfx, {L.r}),
                  vec(g, p + ".lb_v2" + sfx, {d_in}), L, p + sfx);
    }
    return L;
}

bool has_gguf_magic(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    char          m[4] = {};
    return f.read(m, 4) && std::memcmp(m, "GGUF", 4) == 0;
}

std::unique_ptr<Weights> load_gguf(const std::string & path, std::string & err) {
    auto w = std::make_unique<Weights>();
    try {
        if (!w->gg.open(path, err)) return nullptr;
        const Gguf & g = w->gg;
        if (g.str("general.architecture") != "littlebit")
            throw std::runtime_error("not a LittleBit model (general.architecture is " + g.str("general.architecture") + ")");
        const uint32_t version = g.u32("littlebit.format_version");
        if (version < 1 || version > 3)
            throw std::runtime_error("unsupported LittleBit format version " + std::to_string(version));
        Config & c = w->cfg;
        c.arch     = g.str("littlebit.base_architecture");
        if (!arch_supported(c.arch)) throw std::runtime_error("unsupported base architecture " + c.arch);
        if (version < 3 && c.arch != "qwen3")
            throw std::runtime_error("base architecture " + c.arch + " needs format version 3");
        arch_defaults(c);
        if (!g.boolean("littlebit.residual")) throw std::runtime_error("only residual LittleBit models are supported");
        c.n_layer    = static_cast<int>(g.u32("littlebit.block_count"));
        c.n_embd     = static_cast<int>(g.u32("littlebit.embedding_length"));
        c.n_ff       = static_cast<int>(g.u32("littlebit.feed_forward_length"));
        c.n_head     = static_cast<int>(g.u32("littlebit.attention.head_count"));
        c.n_head_kv  = static_cast<int>(g.u32("littlebit.attention.head_count_kv"));
        c.head_dim   = static_cast<int>(g.u32("littlebit.attention.key_length"));
        c.n_vocab    = static_cast<int>(g.u32("littlebit.vocab_size"));
        c.rope_theta = g.f32("littlebit.rope.freq_base");
        c.rms_eps    = g.f32("littlebit.attention.layer_norm_rms_epsilon");
        if (version >= 3) {
            c.tied = g.kv("littlebit.tied_embeddings") && g.boolean("littlebit.tied_embeddings");
            if (g.kv("littlebit.rope.scaling.type")) {
                if (g.str("littlebit.rope.scaling.type") != "llama3")
                    throw std::runtime_error("unsupported RoPE scaling " + g.str("littlebit.rope.scaling.type"));
                c.rope_factor    = g.f32("littlebit.rope.scaling.factor");
                c.rope_low_freq  = g.f32("littlebit.rope.scaling.low_freq_factor");
                c.rope_high_freq = g.f32("littlebit.rope.scaling.high_freq_factor");
                c.rope_orig_ctx  = static_cast<int>(g.u32("littlebit.rope.scaling.original_context_length"));
            }
        }
        if (g.u32("littlebit.attention.value_length") != static_cast<uint32_t>(c.head_dim))
            throw std::runtime_error("unsupported head layout");
        check_config(c);
        // Version 1 stores both as BF16; version 2 and later also allow Q8_0, Q4_K and Q6_K.
        auto qmat = [&](const std::string & name) {
            const Tensor * t = g.find(name);
            if (!t) throw std::runtime_error("missing tensor " + name);
            QMat m;
            if (!wtype_from_name(t->dtype, m.type) || (version == 1 && m.type != WType::BF16))
                throw std::runtime_error("tensor " + name + " has type " + t->dtype + ", not allowed in format version " +
                                         std::to_string(version));
            g.get(name, t->dtype, {c.n_vocab, c.n_embd});  // shape check
            m.data = t->data, m.rows = c.n_vocab, m.cols = c.n_embd;
            return m;
        };
        w->embed = qmat("token_embd.weight");
        if (c.tied) {
            if (g.find("output.weight")) throw std::runtime_error("tied model must not have an output.weight tensor");
            w->lm_head = w->embed;
        } else w->lm_head = qmat("output.weight");
        w->out_norm = vec(g, "output_norm.weight", {c.n_embd});
        const int q_dim = c.n_head * c.head_dim, kv_dim = c.n_head_kv * c.head_dim;
        for (int i = 0; i < c.n_layer; i++) {
            const std::string p = "blk." + std::to_string(i) + ".";
            Layer             L;
            L.attn_norm = vec(g, p + "attn_norm.weight", {c.n_embd});
            L.ffn_norm  = vec(g, p + "ffn_norm.weight", {c.n_embd});
            if (c.qk_norm) {
                L.q_norm = vec(g, p + "attn_q_norm.weight", {c.head_dim});
                L.k_norm = vec(g, p + "attn_k_norm.weight", {c.head_dim});
            } else if (g.find(p + "attn_q_norm.weight") || g.find(p + "attn_k_norm.weight"))
                throw std::runtime_error(p + ": q/k norm tensors in a " + c.arch + " model");
            if (c.qkv_bias) {
                L.q_bias = vec(g, p + "attn_q.bias", {q_dim});
                L.k_bias = vec(g, p + "attn_k.bias", {kv_dim});
                L.v_bias = vec(g, p + "attn_v.bias", {kv_dim});
            } else if (g.find(p + "attn_q.bias") || g.find(p + "attn_k.bias") || g.find(p + "attn_v.bias"))
                throw std::runtime_error(p + ": attention bias tensors in a " + c.arch + " model");
            L.q    = load_linear(g, p + "attn_q", q_dim, c.n_embd);
            L.k    = load_linear(g, p + "attn_k", kv_dim, c.n_embd);
            L.v    = load_linear(g, p + "attn_v", kv_dim, c.n_embd);
            L.o    = load_linear(g, p + "attn_output", c.n_embd, q_dim);
            L.gate = load_linear(g, p + "ffn_gate", c.n_ff, c.n_embd);
            L.up   = load_linear(g, p + "ffn_up", c.n_ff, c.n_embd);
            L.down = load_linear(g, p + "ffn_down", c.n_embd, c.n_ff);
            w->layers.push_back(std::move(L));
        }
        w->format = "gguf";
    } catch (const std::exception & e) {
        err = e.what();
        return nullptr;
    }
    return w;
}

void rms_norm(const float * x, const float * w, int d, float eps, float * out) {
    double ss = 0;
    for (int i = 0; i < d; i++) ss += static_cast<double>(x[i]) * x[i];
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / d + eps));
    for (int i = 0; i < d; i++) out[i] = x[i] * inv * w[i];
}

}  // namespace

bool arch_supported(const std::string & a) { return a == "qwen3" || a == "llama" || a == "qwen2"; }

void arch_defaults(Config & c) {
    c.qk_norm  = c.arch == "qwen3";
    c.qkv_bias = c.arch == "qwen2";
}

std::vector<double> rope_inv_freq(const Config & g) {
    const int           half = g.head_dim / 2;
    std::vector<double> f(half);
    for (int i = 0; i < half; i++) f[i] = 1.0 / std::pow(static_cast<double>(g.rope_theta), 2.0 * i / g.head_dim);
    if (g.rope_factor != 0) {  // Llama 3: long wavelengths scaled down, short kept, smooth in between
        const double pi = 3.14159265358979323846, orig = g.rope_orig_ctx;
        const double lo_wl = orig / g.rope_low_freq, hi_wl = orig / g.rope_high_freq;
        for (double & x : f) {
            const double wl = 2 * pi / x;
            if (wl < hi_wl) continue;
            if (wl > lo_wl) x /= g.rope_factor;
            else {
                const double s = (orig / wl - g.rope_low_freq) / (g.rope_high_freq - g.rope_low_freq);
                x              = (1 - s) * x / g.rope_factor + s * x;
            }
        }
    }
    return f;
}

void rope_tables(const Config & g, int max_ctx, std::vector<float> & cos_t, std::vector<float> & sin_t) {
    const int  half = g.head_dim / 2;
    const auto inv  = rope_inv_freq(g);
    cos_t.resize(static_cast<size_t>(max_ctx) * half);
    sin_t.resize(cos_t.size());
    for (int pos = 0; pos < max_ctx; pos++)
        for (int i = 0; i < half; i++) {
            const double a = pos * inv[i];
            cos_t[static_cast<size_t>(pos) * half + i] = static_cast<float>(std::cos(a));
            sin_t[static_cast<size_t>(pos) * half + i] = static_cast<float>(std::sin(a));
        }
}

std::unique_ptr<Weights> Weights::load(const std::string & model_path, std::string & err) {
    if (has_gguf_magic(model_path)) return load_gguf(model_path, err);
    auto w = std::make_unique<Weights>();
    w->format = "safetensors";
    try {
        const std::string dir = model_path.substr(0, model_path.find_last_of('/') + 1);
        std::ifstream     f(dir + "config.json");
        if (!f) throw std::runtime_error("config.json not found next to " + model_path);
        const auto c = nlohmann::json::parse(f);
        Config &   g = w->cfg;
        g.arch       = c.value("model_type", "");
        if (!arch_supported(g.arch)) throw std::runtime_error("unsupported model_type " + g.arch);
        arch_defaults(g);
        if (!c.value("residual", false)) throw std::runtime_error("only residual LittleBit checkpoints are supported");
        if (c.value("attention_bias", false) && g.arch == "llama")
            throw std::runtime_error("llama models with attention biases are not supported");
        g.tied       = c.value("tie_word_embeddings", false);
        g.n_layer    = c.at("num_hidden_layers");
        g.n_embd     = c.at("hidden_size");
        g.n_ff       = c.at("intermediate_size");
        g.n_head     = c.at("num_attention_heads");
        g.n_head_kv  = c.value("num_key_value_heads", g.n_head);
        g.head_dim   = c.contains("head_dim") && !c["head_dim"].is_null() ? c["head_dim"].get<int>() : g.n_embd / g.n_head;
        g.n_vocab    = c.at("vocab_size");
        g.rope_theta = c.value("rope_theta", 10000.0f);
        g.rms_eps    = c.at("rms_norm_eps").get<float>();
        if (c.contains("rope_scaling") && !c["rope_scaling"].is_null()) {
            const auto & r    = c["rope_scaling"];
            const auto   type = r.value("rope_type", r.value("type", std::string()));
            if (type != "llama3") throw std::runtime_error("unsupported rope_scaling " + type);
            g.rope_factor    = r.at("factor").get<float>();
            g.rope_low_freq  = r.at("low_freq_factor").get<float>();
            g.rope_high_freq = r.at("high_freq_factor").get<float>();
            g.rope_orig_ctx  = r.at("original_max_position_embeddings").get<int>();
        }
        if (c.contains("sliding_window") && !c["sliding_window"].is_null() && c.value("use_sliding_window", false))
            throw std::runtime_error("sliding-window attention is not supported");
        check_config(g);

        if (!w->st.open(model_path, err)) return nullptr;
        const auto & st = w->st;
        auto bf = [&](const char * name) {
            QMat m;
            m.data = st.get(name, "BF16", {g.n_vocab, g.n_embd}).data, m.rows = g.n_vocab, m.cols = g.n_embd;
            return m;
        };
        w->embed = bf("model.embed_tokens.weight");
        if (g.tied) w->lm_head = w->embed;
        else w->lm_head = bf("lm_head.weight");
        w->out_norm = vec(st, "model.norm.weight", {g.n_embd});

        const int q_dim = g.n_head * g.head_dim, kv_dim = g.n_head_kv * g.head_dim;
        for (int i = 0; i < g.n_layer; i++) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            Layer             L;
            L.attn_norm = vec(st, p + "input_layernorm.weight", {g.n_embd});
            L.ffn_norm  = vec(st, p + "post_attention_layernorm.weight", {g.n_embd});
            if (g.qk_norm) {
                L.q_norm = vec(st, p + "self_attn.q_norm.weight", {g.head_dim});
                L.k_norm = vec(st, p + "self_attn.k_norm.weight", {g.head_dim});
            }
            if (g.qkv_bias) {
                L.q_bias = vec(st, p + "self_attn.q_proj.bias", {q_dim});
                L.k_bias = vec(st, p + "self_attn.k_proj.bias", {kv_dim});
                L.v_bias = vec(st, p + "self_attn.v_proj.bias", {kv_dim});
            }
            L.q    = load_linear(st, p + "self_attn.q_proj", q_dim, g.n_embd);
            L.k    = load_linear(st, p + "self_attn.k_proj", kv_dim, g.n_embd);
            L.v    = load_linear(st, p + "self_attn.v_proj", kv_dim, g.n_embd);
            L.o    = load_linear(st, p + "self_attn.o_proj", g.n_embd, q_dim);
            L.gate = load_linear(st, p + "mlp.gate_proj", g.n_ff, g.n_embd);
            L.up   = load_linear(st, p + "mlp.up_proj", g.n_ff, g.n_embd);
            L.down = load_linear(st, p + "mlp.down_proj", g.n_embd, g.n_ff);
            w->layers.push_back(std::move(L));
        }
    } catch (const std::exception & e) {
        err = e.what();
        return nullptr;
    }
    return w;
}

std::unique_ptr<Model> Model::load(const std::string & model_path, int threads, int max_ctx, std::string & err) {
    auto m = std::unique_ptr<Model>(new Model());
    m->w_  = Weights::load(model_path, err);
    if (!m->w_) return nullptr;
    const Config & g      = m->w_->cfg;
    const int      kv_dim = g.n_head_kv * g.head_dim;
    m->max_ctx_           = max_ctx;
    m->k_cache_.assign(static_cast<size_t>(g.n_layer) * max_ctx * kv_dim, 0.f);
    m->v_cache_.assign(m->k_cache_.size(), 0.f);
    rope_tables(g, max_ctx, m->rope_cos_, m->rope_sin_);
    m->pool_ = std::make_unique<ThreadPool>(threads);
    return m;
}

void Model::linear(const LBLinear & L, const float * x, int n, float * y) {
    const int          vpad = 32 * L.v_words, upad = 32 * L.u_words;
    std::vector<float> a(static_cast<size_t>(n) * vpad), t(static_cast<size_t>(n) * L.r);
    std::vector<float> tp(static_cast<size_t>(n) * upad, 0.f), yp(static_cast<size_t>(n) * L.d_out);
    std::fill(y, y + static_cast<size_t>(n) * L.d_out, 0.f);
    for (const LBPath * P : {&L.main, &L.res}) {
        for (int i = 0; i < n; i++)
            for (int k = 0; k < L.d_in; k++)
                a[static_cast<size_t>(i) * vpad + k] = x[static_cast<size_t>(i) * L.d_in + k] * P->v2[k];
        binary_matmul(*pool_, a.data(), n, P->V, L.r, L.v_words, t.data());
        for (int i = 0; i < n; i++)
            for (int k = 0; k < L.r; k++)
                tp[static_cast<size_t>(i) * upad + k] = t[static_cast<size_t>(i) * L.r + k] * P->lat[k];
        binary_matmul(*pool_, tp.data(), n, P->U, L.d_out, L.u_words, yp.data());
        for (int i = 0; i < n; i++)
            for (int m = 0; m < L.d_out; m++)
                y[static_cast<size_t>(i) * L.d_out + m] += yp[static_cast<size_t>(i) * L.d_out + m] * P->u1[m];
    }
}

void Model::eval(const int32_t * tokens, int n, int pos, bool all_logits, std::vector<float> & logits) {
    const Config & g = w_->cfg;
    if (n <= 0 || pos < 0 || pos + n > max_ctx_) throw std::runtime_error("eval: context exhausted");
    const int E = g.n_embd, D = g.head_dim, H = g.n_head, Hk = g.n_head_kv, half = D / 2;
    const int q_dim = H * D, kv_dim = Hk * D, group = H / Hk;
    const size_t N = static_cast<size_t>(n);

    std::vector<float> h(N * E), xn(N * E), q(N * q_dim), k(N * kv_dim), v(N * kv_dim), att(N * q_dim),
        tmp(N * E), g1(N * g.n_ff), u1(N * g.n_ff);

    for (int i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= g.n_vocab) throw std::runtime_error("eval: token id out of range");
        dequant_row(w_->embed, tokens[i], &h[static_cast<size_t>(i) * E]);
    }

    auto rope = [&](float * x, int p) {
        const float * c = rope_cos_.data() + static_cast<size_t>(p) * half;
        const float * s = rope_sin_.data() + static_cast<size_t>(p) * half;
        for (int i = 0; i < half; i++) {
            const float x1 = x[i], x2 = x[i + half];
            x[i]        = x1 * c[i] - x2 * s[i];
            x[i + half] = x2 * c[i] + x1 * s[i];
        }
    };

    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    for (int l = 0; l < g.n_layer; l++) {
        const Layer & L  = w_->layers[l];
        float *       kc = k_cache_.data() + static_cast<size_t>(l) * max_ctx_ * kv_dim;
        float *       vc = v_cache_.data() + static_cast<size_t>(l) * max_ctx_ * kv_dim;

        for (int i = 0; i < n; i++) rms_norm(&h[i * E], L.attn_norm.data(), E, g.rms_eps, &xn[i * E]);
        linear(L.q, xn.data(), n, q.data());
        linear(L.k, xn.data(), n, k.data());
        linear(L.v, xn.data(), n, v.data());
        if (g.qkv_bias)
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < q_dim; j++) q[static_cast<size_t>(i) * q_dim + j] += L.q_bias[j];
                for (int j = 0; j < kv_dim; j++) {
                    k[static_cast<size_t>(i) * kv_dim + j] += L.k_bias[j];
                    v[static_cast<size_t>(i) * kv_dim + j] += L.v_bias[j];
                }
            }
        for (int i = 0; i < n; i++) {
            for (int hh = 0; hh < H; hh++) {
                float * x = &q[static_cast<size_t>(i) * q_dim + hh * D];
                if (g.qk_norm) rms_norm(x, L.q_norm.data(), D, g.rms_eps, x);
                rope(x, pos + i);
            }
            for (int hh = 0; hh < Hk; hh++) {
                float * x = &k[static_cast<size_t>(i) * kv_dim + hh * D];
                if (g.qk_norm) rms_norm(x, L.k_norm.data(), D, g.rms_eps, x);
                rope(x, pos + i);
            }
            std::memcpy(kc + static_cast<size_t>(pos + i) * kv_dim, &k[static_cast<size_t>(i) * kv_dim],
                        kv_dim * sizeof(float));
            std::memcpy(vc + static_cast<size_t>(pos + i) * kv_dim, &v[static_cast<size_t>(i) * kv_dim],
                        kv_dim * sizeof(float));
        }
        pool_->parallel_for(static_cast<int64_t>(n) * H, [&](int64_t b, int64_t e) {
            std::vector<float> sc(static_cast<size_t>(pos + n));
            for (int64_t idx = b; idx < e; idx++) {
                const int     i = static_cast<int>(idx / H), hh = static_cast<int>(idx % H), kvh = hh / group;
                const int     len = pos + i + 1;
                const float * qv  = &q[static_cast<size_t>(i) * q_dim + hh * D];
                float         mx  = -INFINITY;
                for (int j = 0; j < len; j++) {
                    const float * kv = kc + static_cast<size_t>(j) * kv_dim + kvh * D;
                    float         d  = 0;
                    for (int t = 0; t < D; t++) d += qv[t] * kv[t];
                    sc[j] = d * scale;
                    mx    = std::max(mx, sc[j]);
                }
                double sum = 0;
                for (int j = 0; j < len; j++) sum += (sc[j] = std::exp(sc[j] - mx));
                float * out = &att[static_cast<size_t>(i) * q_dim + hh * D];
                std::fill(out, out + D, 0.f);
                for (int j = 0; j < len; j++) {
                    const float   p  = static_cast<float>(sc[j] / sum);
                    const float * vv = vc + static_cast<size_t>(j) * kv_dim + kvh * D;
                    for (int t = 0; t < D; t++) out[t] += p * vv[t];
                }
            }
        });
        linear(L.o, att.data(), n, tmp.data());
        for (size_t j = 0; j < N * E; j++) h[j] += tmp[j];

        for (int i = 0; i < n; i++) rms_norm(&h[i * E], L.ffn_norm.data(), E, g.rms_eps, &xn[i * E]);
        linear(L.gate, xn.data(), n, g1.data());
        linear(L.up, xn.data(), n, u1.data());
        for (size_t j = 0; j < N * g.n_ff; j++) g1[j] = g1[j] / (1.f + std::exp(-g1[j])) * u1[j];
        linear(L.down, g1.data(), n, tmp.data());
        for (size_t j = 0; j < N * E; j++) h[j] += tmp[j];
    }

    const int first = all_logits ? 0 : n - 1, rows = n - first;
    for (int i = first; i < n; i++) rms_norm(&h[i * E], w_->out_norm.data(), E, g.rms_eps, &xn[(i - first) * E]);
    logits.resize(static_cast<size_t>(rows) * g.n_vocab);
    qmat_matmul(*pool_, xn.data(), rows, w_->lm_head, logits.data());
}

}  // namespace rokaiko::lb
