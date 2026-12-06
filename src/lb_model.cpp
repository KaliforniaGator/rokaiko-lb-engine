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

std::vector<float> bf16_vec(const Tensor & t) {
    std::vector<float> out(static_cast<size_t>(t.numel()));
    const auto *       p = reinterpret_cast<const uint16_t *>(t.data);
    for (size_t i = 0; i < out.size(); i++) out[i] = bf16_to_f32(p[i]);
    return out;
}

int64_t i64_scalar(const Tensor & t) {
    int64_t v;
    std::memcpy(&v, t.data, 8);
    return v;
}

// Fills one factorized path from its tensors and checks the documented layout.
void fill_path(LBPath & P, const Tensor & U, const Tensor & V, const Tensor & u1, const Tensor & u2,
               const Tensor & v1, const Tensor & v2, const LBLinear & L, const std::string & name) {
    P.U           = reinterpret_cast<const uint32_t *>(U.data);
    P.V           = reinterpret_cast<const uint32_t *>(V.data);
    P.u1          = bf16_vec(u1);
    const auto ux = bf16_vec(u2);
    const auto vx = bf16_vec(v1);
    P.v2          = bf16_vec(v2);
    P.lat.resize(L.r);
    for (int i = 0; i < L.r; i++) P.lat[i] = vx[i] * ux[i];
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
                  st.get(p + ".V" + sfx + "_packed", "I32", {L.r, L.v_words}),
                  st.get(p + ".u1" + sfx, "BF16", {1, d_out}), st.get(p + ".u2" + sfx, "BF16", {1, L.r}),
                  st.get(p + ".v1" + sfx, "BF16", {1, L.r}), st.get(p + ".v2" + sfx, "BF16", {1, d_in}), L,
                  p + sfx);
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
                  g.get(p + ".lb_v" + sfx, "I32", {L.r, L.v_words}), g.get(p + ".lb_u1" + sfx, "BF16", {d_out}),
                  g.get(p + ".lb_u2" + sfx, "BF16", {L.r}), g.get(p + ".lb_v1" + sfx, "BF16", {L.r}),
                  g.get(p + ".lb_v2" + sfx, "BF16", {d_in}), L, p + sfx);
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
        if (version != 1 && version != 2)
            throw std::runtime_error("unsupported LittleBit format version " + std::to_string(version));
        if (g.str("littlebit.base_architecture") != "qwen3")
            throw std::runtime_error("unsupported base architecture " + g.str("littlebit.base_architecture"));
        if (!g.boolean("littlebit.residual")) throw std::runtime_error("only residual LittleBit models are supported");
        Config & c   = w->cfg;
        c.n_layer    = static_cast<int>(g.u32("littlebit.block_count"));
        c.n_embd     = static_cast<int>(g.u32("littlebit.embedding_length"));
        c.n_ff       = static_cast<int>(g.u32("littlebit.feed_forward_length"));
        c.n_head     = static_cast<int>(g.u32("littlebit.attention.head_count"));
        c.n_head_kv  = static_cast<int>(g.u32("littlebit.attention.head_count_kv"));
        c.head_dim   = static_cast<int>(g.u32("littlebit.attention.key_length"));
        c.n_vocab    = static_cast<int>(g.u32("littlebit.vocab_size"));
        c.rope_theta = g.f32("littlebit.rope.freq_base");
        c.rms_eps    = g.f32("littlebit.attention.layer_norm_rms_epsilon");
        if (g.u32("littlebit.attention.value_length") != static_cast<uint32_t>(c.head_dim) || c.n_head_kv <= 0 ||
            c.n_head % c.n_head_kv || c.head_dim % 2)
            throw std::runtime_error("unsupported head layout");
        // Version 1 stores both as BF16; version 2 also allows Q8_0, Q4_K and Q6_K.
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
        w->embed    = qmat("token_embd.weight");
        w->lm_head  = qmat("output.weight");
        w->out_norm = bf16_vec(g.get("output_norm.weight", "BF16", {c.n_embd}));
        const int q_dim = c.n_head * c.head_dim, kv_dim = c.n_head_kv * c.head_dim;
        for (int i = 0; i < c.n_layer; i++) {
            const std::string p = "blk." + std::to_string(i) + ".";
            Layer             L;
            L.attn_norm = bf16_vec(g.get(p + "attn_norm.weight", "BF16", {c.n_embd}));
            L.ffn_norm  = bf16_vec(g.get(p + "ffn_norm.weight", "BF16", {c.n_embd}));
            L.q_norm    = bf16_vec(g.get(p + "attn_q_norm.weight", "BF16", {c.head_dim}));
            L.k_norm    = bf16_vec(g.get(p + "attn_k_norm.weight", "BF16", {c.head_dim}));
            L.q         = load_linear(g, p + "attn_q", q_dim, c.n_embd);
            L.k         = load_linear(g, p + "attn_k", kv_dim, c.n_embd);
            L.v         = load_linear(g, p + "attn_v", kv_dim, c.n_embd);
            L.o         = load_linear(g, p + "attn_output", c.n_embd, q_dim);
            L.gate      = load_linear(g, p + "ffn_gate", c.n_ff, c.n_embd);
            L.up        = load_linear(g, p + "ffn_up", c.n_ff, c.n_embd);
            L.down      = load_linear(g, p + "ffn_down", c.n_embd, c.n_ff);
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

void rope_tables(const Config & g, int max_ctx, std::vector<float> & cos_t, std::vector<float> & sin_t) {
    const int half = g.head_dim / 2;
    cos_t.resize(static_cast<size_t>(max_ctx) * half);
    sin_t.resize(cos_t.size());
    for (int pos = 0; pos < max_ctx; pos++)
        for (int i = 0; i < half; i++) {
            const double inv_freq = 1.0 / std::pow(static_cast<double>(g.rope_theta), 2.0 * i / g.head_dim);
            const double a        = pos * inv_freq;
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
        if (c.value("model_type", "") != "qwen3") throw std::runtime_error("model_type is not qwen3");
        if (c.value("tie_word_embeddings", true)) throw std::runtime_error("tied embeddings are not supported");
        if (!c.value("residual", false)) throw std::runtime_error("only residual LittleBit checkpoints are supported");
        Config & g   = w->cfg;
        g.n_layer    = c.at("num_hidden_layers");
        g.n_embd     = c.at("hidden_size");
        g.n_ff       = c.at("intermediate_size");
        g.n_head     = c.at("num_attention_heads");
        g.n_head_kv  = c.at("num_key_value_heads");
        g.head_dim   = c.at("head_dim");
        g.n_vocab    = c.at("vocab_size");
        g.rope_theta = c.at("rope_theta").get<float>();
        g.rms_eps    = c.at("rms_norm_eps").get<float>();
        if (g.n_head % g.n_head_kv || g.head_dim % 2) throw std::runtime_error("unsupported head layout");

        if (!w->st.open(model_path, err)) return nullptr;
        const auto & st = w->st;
        auto bf = [&](const char * name) {
            QMat m;
            m.data = st.get(name, "BF16", {g.n_vocab, g.n_embd}).data, m.rows = g.n_vocab, m.cols = g.n_embd;
            return m;
        };
        w->embed    = bf("model.embed_tokens.weight");
        w->lm_head  = bf("lm_head.weight");
        w->out_norm = bf16_vec(st.get("model.norm.weight", "BF16", {g.n_embd}));

        const int q_dim = g.n_head * g.head_dim, kv_dim = g.n_head_kv * g.head_dim;
        for (int i = 0; i < g.n_layer; i++) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            Layer             L;
            L.attn_norm = bf16_vec(st.get(p + "input_layernorm.weight", "BF16", {g.n_embd}));
            L.ffn_norm  = bf16_vec(st.get(p + "post_attention_layernorm.weight", "BF16", {g.n_embd}));
            L.q_norm    = bf16_vec(st.get(p + "self_attn.q_norm.weight", "BF16", {g.head_dim}));
            L.k_norm    = bf16_vec(st.get(p + "self_attn.k_norm.weight", "BF16", {g.head_dim}));
            L.q         = load_linear(st, p + "self_attn.q_proj", q_dim, g.n_embd);
            L.k         = load_linear(st, p + "self_attn.k_proj", kv_dim, g.n_embd);
            L.v         = load_linear(st, p + "self_attn.v_proj", kv_dim, g.n_embd);
            L.o         = load_linear(st, p + "self_attn.o_proj", g.n_embd, q_dim);
            L.gate      = load_linear(st, p + "mlp.gate_proj", g.n_ff, g.n_embd);
            L.up        = load_linear(st, p + "mlp.up_proj", g.n_ff, g.n_embd);
            L.down      = load_linear(st, p + "mlp.down_proj", g.n_embd, g.n_ff);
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
        for (int i = 0; i < n; i++) {
            for (int hh = 0; hh < H; hh++) {
                float * x = &q[static_cast<size_t>(i) * q_dim + hh * D];
                rms_norm(x, L.q_norm.data(), D, g.rms_eps, x);
                rope(x, pos + i);
            }
            for (int hh = 0; hh < Hk; hh++) {
                float * x = &k[static_cast<size_t>(i) * kv_dim + hh * D];
                rms_norm(x, L.k_norm.data(), D, g.rms_eps, x);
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
