// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// rokaiko-lb-convert: LittleBit Hugging Face checkpoint -> Rokaiko LittleBit GGUF (LB-3).
//
//   rokaiko-lb-convert <hf_model_dir> <out.gguf> [--name NAME] [--license L] [--source-url URL] [--no-verify]
//                      [--embd-type T] [--output-type T] [--no-tokenizer]
//
// --no-tokenizer writes a model without tokenizer keys, for synthetic parity
// test models (scripts/littlebit/make_synthetic.py) that have none.
// --embd-type and --output-type (bf16, q8_0, q6_k, q4_k) quantize token_embd
// and output (lm_head) with ggml's own quantizers, no importance matrix (LB-4).
// The defaults are q4_k and q6_k, the recommended package (see the
// quantized embeddings section of docs/LITTLEBIT.md); pass bf16 for both to keep the checkpoint's tensors unchanged (format
// version 1). Any quantized tensor makes the file format version 2.
// Verification then checks that ggml's dequantizer and Rokaiko's agree
// bit for bit on every row, and reports the quantization error.
//
// <hf_model_dir> holds model.safetensors, config.json, tokenizer.json and
// tokenizer_config.json. The checkpoint goes through the engine's own
// validation first. The tensors are copied byte for byte under the names in
// docs/LITTLEBIT-GGUF.md, together with the tokenizer and chat template.
// Afterwards the output is reopened and every tensor is compared with the
// source (skip with --no-verify).
//
// Token typing follows llama.cpp's GPT-2 BPE conversion rules, ported from
// scripts/make_vocab_gguf.py:
//   - special added tokens, and tokens that look like <|...|>, are CONTROL;
//   - other added tokens are USER_DEFINED;
//   - ids past the tokenizer, up to vocab_size, are UNUSED [PADn].

#include <algorithm>
#include <chrono>
#include <cmath>
#include <atomic>
#include <functional>
#include <thread>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "lb_gguf.hpp"
#include "lb_model.hpp"
#include "lb_quant.hpp"
#include "ggml.h"

// The release version, set by CMake.
#if !defined(LB_VERSION)
#define LB_VERSION "dev"
#endif

using namespace rokaiko::lb;
using json = nlohmann::json;

namespace {

constexpr int32_t TOK_NORMAL = 1, TOK_CONTROL = 3, TOK_USER_DEFINED = 4, TOK_UNUSED = 5;

json read_json(const std::string & path) {
    std::ifstream f(u8path(path));
    if (!f) throw std::runtime_error("cannot read " + path);
    return json::parse(f);
}

bool looks_special(const std::string & t) {
    return (t.size() >= 4 && t.rfind("<|", 0) == 0 && t.compare(t.size() - 2, 2, "|>") == 0) || t == "<pad>" ||
           t == "<mask>";
}

// Every Split regex and whether a Digits(individual) step is in the HF pre-tokenizer.
void collect_pre(const json & p, std::vector<std::string> & regexes, bool & digits) {
    if (p.is_null()) return;
    const std::string type = p.value("type", "");
    if (type == "Sequence")
        for (const auto & q : p.at("pretokenizers")) collect_pre(q, regexes, digits);
    else if (type == "Split" && p.contains("pattern") && p["pattern"].contains("Regex"))
        regexes.push_back(p["pattern"]["Regex"].get<std::string>());
    else if (type == "Digits" && p.value("individual_digits", false)) digits = true;
}

// llama.cpp's pre-tokenizer name for this tokenizer.json, from its regexes. Only the
// families the engine runs are recognized; anything else is refused, never guessed.
std::string detect_pre(const json & tok) {
    std::vector<std::string> rx;
    bool                     digits = false;
    collect_pre(tok.value("pre_tokenizer", json()), rx, digits);
    auto has = [&](const char * needle) {
        for (const auto & r : rx)
            if (r.find(needle) != std::string::npos) return true;
        return false;
    };
    const bool letters = has(R"([^\r\n\p{L}\p{N}]?\p{L}+)");
    if (letters && has(R"(\p{N}{1,3})")) return "llama-bpe";  // Llama 3
    if (letters && has(R"(\p{N}|)")) return "qwen2";          // Qwen2, Qwen2.5, Qwen3
    if (rx.empty() && digits) return "smollm";                                        // SmolLM/SmolLM2: digits + GPT-2 byte level
    throw std::runtime_error("unrecognized pre-tokenizer in tokenizer.json; add its llama.cpp name to detect_pre");
}

// Adds the tokenizer.* keys from an HF BPE tokenizer.
void add_tokenizer(GgufWriter & w, const std::string & dir, const json & cfg) {
    const json tok  = read_json(dir + "/tokenizer.json");
    const json tcfg = read_json(dir + "/tokenizer_config.json");
    if (tok.at("model").at("type") != "BPE") throw std::runtime_error("expected a BPE tokenizer");
    std::map<std::string, int64_t> vocab;
    for (auto it = tok["model"]["vocab"].begin(); it != tok["model"]["vocab"].end(); ++it)
        vocab[it.key()] = it.value().get<int64_t>();
    std::map<int64_t, json> added;
    for (const auto & a : tok.at("added_tokens")) {
        added[a.at("id").get<int64_t>()] = a;
        vocab[a.at("content").get<std::string>()] = a.at("id").get<int64_t>();
    }
    const int64_t                  n = cfg.at("vocab_size").get<int64_t>();
    std::map<int64_t, std::string> rev;
    for (const auto & [t, i] : vocab) {
        if (i < 0 || i >= n) throw std::runtime_error("token id " + std::to_string(i) + " exceeds vocab_size");
        if (!rev.emplace(i, t).second) throw std::runtime_error("token ids are not unique");
    }
    std::vector<std::string> tokens;
    std::vector<int32_t>     types;
    int                      n_control = 0, n_user = 0, n_unused = 0;
    for (int64_t i = 0; i < n; i++) {
        auto r = rev.find(i);
        if (r == rev.end()) {
            tokens.push_back("[PAD" + std::to_string(i) + "]");
            types.push_back(TOK_UNUSED);
            n_unused++;
        } else if (added.count(i)) {
            tokens.push_back(r->second);
            const bool control = added[i].value("special", false) || looks_special(r->second);
            types.push_back(control ? TOK_CONTROL : TOK_USER_DEFINED);
            (control ? n_control : n_user)++;
        } else {
            tokens.push_back(r->second);
            types.push_back(TOK_NORMAL);
        }
    }
    std::vector<std::string> merges;
    for (const auto & m : tok["model"]["merges"])
        merges.push_back(m.is_string() ? m.get<std::string>()
                                       : m.at(0).get<std::string>() + " " + m.at(1).get<std::string>());
    auto id_of = [&](const std::string & key) -> uint32_t {
        const json & v = tcfg.at(key);
        const std::string s = v.is_string() ? v.get<std::string>() : v.at("content").get<std::string>();
        auto it = vocab.find(s);
        if (it == vocab.end()) throw std::runtime_error(key + " is not in the vocabulary");
        return static_cast<uint32_t>(it->second);
    };
    const std::string pre = detect_pre(tok);
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", pre);
    w.arr_str("tokenizer.ggml.tokens", tokens);
    w.arr_i32("tokenizer.ggml.token_type", types);
    w.arr_str("tokenizer.ggml.merges", merges);
    auto present = [&](const char * key) { return tcfg.contains(key) && !tcfg[key].is_null(); };
    w.u32("tokenizer.ggml.eos_token_id", id_of("eos_token"));
    if (present("pad_token")) w.u32("tokenizer.ggml.padding_token_id", id_of("pad_token"));
    if (cfg.contains("bos_token_id") && !cfg["bos_token_id"].is_null())
        w.u32("tokenizer.ggml.bos_token_id", cfg["bos_token_id"].get<uint32_t>());
    else if (present("bos_token")) w.u32("tokenizer.ggml.bos_token_id", id_of("bos_token"));
    w.boolean("tokenizer.ggml.add_bos_token", tcfg.value("add_bos_token", false));
    w.str("tokenizer.chat_template", tcfg.at("chat_template").get<std::string>());
    std::fprintf(stderr, "tokenizer: %lld tokens (%d control, %d user-defined, %d unused), %zu merges, pre %s\n",
                 static_cast<long long>(n), n_control, n_user, n_unused, merges.size(), pre.c_str());
}

struct Copy {
    std::string src, dst;
    WType       quant = WType::BF16;  // BF16: copied byte for byte
};

ggml_type ggml_of(WType t) {
    switch (t) {
        case WType::Q8_0: return GGML_TYPE_Q8_0;
        case WType::Q4_K: return GGML_TYPE_Q4_K;
        case WType::Q6_K: return GGML_TYPE_Q6_K;
        default: return GGML_TYPE_BF16;
    }
}

uint32_t ggml_id(WType t) {
    switch (t) {
        case WType::Q8_0: return GGML_TYPE_Q8_0_ID;
        case WType::Q4_K: return GGML_TYPE_Q4_K_ID;
        case WType::Q6_K: return GGML_TYPE_Q6_K_ID;
        default: return GGML_TYPE_BF16_ID;
    }
}

// Runs fn(r0, r1) over row ranges on all cores.
void parallel_rows(int64_t rows, const std::function<void(int64_t, int64_t)> & fn) {
    const int64_t            step = 1024;
    std::atomic<int64_t>     next{0};
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency()); i++)
        pool.emplace_back([&] {
            for (int64_t r0; (r0 = next.fetch_add(step)) < rows;) fn(r0, std::min(rows, r0 + step));
        });
    for (auto & t : pool) t.join();
}

// A BF16 [rows, cols] tensor quantized to `t` with ggml_quantize_chunk.
std::vector<uint8_t> quantize(const Tensor & src, WType t) {
    const int64_t rows = src.shape[0], cols = src.shape[1];
    const size_t  rb   = wtype_row_bytes(t, cols);
    if (ggml_row_size(ggml_of(t), cols) != rb) throw std::runtime_error("block size mismatch with ggml");
    std::vector<uint8_t> out(rb * rows);
    const uint16_t *     in = reinterpret_cast<const uint16_t *>(src.data);
    parallel_rows(rows, [&](int64_t r0, int64_t r1) {
        std::vector<float> f(static_cast<size_t>(r1 - r0) * cols);
        for (size_t i = 0; i < f.size(); i++) f[i] = bf16_to_f32(in[static_cast<size_t>(r0) * cols + i]);
        ggml_quantize_chunk(ggml_of(t), f.data(), out.data() + rb * r0, 0, r1 - r0, cols, nullptr);
    });
    return out;
}

// Checks Rokaiko's dequantizer against ggml's on every row and returns the
// relative RMS error of the quantized tensor against the BF16 source.
double check_quant(const Tensor & src, const QMat & q) {
    const auto * tr = ggml_get_type_traits(ggml_of(q.type));
    const int64_t cols = q.cols;
    std::atomic<bool> mismatch{false};
    std::vector<double> err2(static_cast<size_t>((q.rows + 1023) / 1024)), ref2(err2.size());
    const uint16_t *    in = reinterpret_cast<const uint16_t *>(src.data);
    parallel_rows(q.rows, [&](int64_t r0, int64_t r1) {
        std::vector<float> a(cols), b(cols);
        double             e = 0, s = 0;
        for (int64_t r = r0; r < r1; r++) {
            dequant_row(q, r, a.data());
            tr->to_float(q.row(r), b.data(), cols);
            if (std::memcmp(a.data(), b.data(), cols * 4) != 0) mismatch = true;
            for (int64_t k = 0; k < cols; k++) {
                const double x = bf16_to_f32(in[r * cols + k]);
                e += (a[k] - x) * (a[k] - x);
                s += x * x;
            }
        }
        err2[r0 / 1024] = e, ref2[r0 / 1024] = s;
    });
    if (mismatch) throw std::runtime_error(std::string(wtype_name(q.type)) + ": Rokaiko and ggml dequantize differently");
    double e = 0, s = 0;
    for (size_t i = 0; i < err2.size(); i++) e += err2[i], s += ref2[i];
    return std::sqrt(e / s);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string dir, out, name, license, source_url;
    bool        verify = true, tokenizer = true;
    WType       embd_type = WType::Q4_K, output_type = WType::Q6_K;  // the recommended package (docs/LITTLEBIT.md)
    for (int i = 1; i < argc; i++) {
        std::string a    = argv[i];
        auto        next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--version") {
            std::printf("rokaiko-lb-convert %s\n", LB_VERSION);
            return 0;
        }
        if (a == "--name") name = next();
        else if (a == "--license") license = next();
        else if (a == "--source-url") source_url = next();
        else if (a == "--no-verify") verify = false;
        else if (a == "--no-tokenizer") tokenizer = false;  // synthetic test models only: the app cannot chat with it
        else if (a == "--embd-type" || a == "--output-type") {
            const std::string v = next();
            if (!wtype_from_name(v, a == "--embd-type" ? embd_type : output_type)) {
                std::fprintf(stderr, "unknown type %s (bf16, q8_0, q6_k, q4_k)\n", v.c_str());
                return 2;
            }
        }
        else if (dir.empty()) dir = a;
        else if (out.empty()) out = a;
        else {
            std::fprintf(stderr, "unexpected argument %s\n", a.c_str());
            return 2;
        }
    }
    if (dir.empty() || out.empty()) {
        std::fprintf(stderr,
                     "usage: rokaiko-lb-convert <hf_model_dir> <out.gguf> [--name NAME] [--license L] "
                     "[--source-url URL] [--no-verify] [--embd-type T] [--output-type T] [--version]\n");
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    try {
        std::string err;
        auto        w = Weights::load(dir + "/model.safetensors", err);
        if (!w) throw std::runtime_error("checkpoint rejected: " + err);
        const Config & c   = w->cfg;
        const json     cfg = read_json(dir + "/config.json");
        if (name.empty()) {
            name = dir.substr(dir.find_last_of('/') + 1);
            if (name.empty()) name = "littlebit";
        }

        GgufWriter g(32);
        g.str("general.architecture", "littlebit");
        g.str("general.type", "model");
        g.str("general.name", name);
        g.u32("general.alignment", 32);
        if (!license.empty()) g.str("general.license", license);
        if (!source_url.empty()) g.str("general.source.url", source_url);
        // K-quants need rows that are whole 256-value blocks; other hidden sizes (896, 960) fall back to Q8_0.
        for (WType * t : {&embd_type, &output_type})
            if (c.n_embd % wtype_block(*t)) {
                std::fprintf(stderr, "hidden size %d is not a multiple of %d: using Q8_0 instead of %s\n", c.n_embd,
                             wtype_block(*t), wtype_name(*t));
                *t = WType::Q8_0;
            }
        // A tied model has one matrix for both roles; it takes the output type, the more precise one.
        if (c.tied) embd_type = output_type;
        bool f16_vectors = false;
        for (const auto & [tn, t] : w->st.tensors()) f16_vectors = f16_vectors || t.dtype == "F16" || t.dtype == "F32";
        const bool quantized = embd_type != WType::BF16 || (!c.tied && output_type != WType::BF16);
        const bool v3        = c.arch != "qwen3" || c.tied || c.rope_factor != 0 || f16_vectors;
        g.u32("littlebit.format_version", v3 ? 3 : quantized ? 2 : 1);
        g.str("littlebit.base_architecture", c.arch);
        if (c.tied) g.boolean("littlebit.tied_embeddings", true);
        if (c.rope_factor != 0) {
            g.str("littlebit.rope.scaling.type", "llama3");
            g.f32("littlebit.rope.scaling.factor", c.rope_factor);
            g.f32("littlebit.rope.scaling.low_freq_factor", c.rope_low_freq);
            g.f32("littlebit.rope.scaling.high_freq_factor", c.rope_high_freq);
            g.u32("littlebit.rope.scaling.original_context_length", static_cast<uint32_t>(c.rope_orig_ctx));
        }
        g.boolean("littlebit.residual", true);
        if (cfg.contains("eff_bit")) g.f32("littlebit.eff_bits", cfg["eff_bit"].get<float>());
        g.u32("littlebit.vocab_size", c.n_vocab);
        g.u32("littlebit.block_count", c.n_layer);
        g.u32("littlebit.context_length", cfg.at("max_position_embeddings").get<uint32_t>());
        g.u32("littlebit.embedding_length", c.n_embd);
        g.u32("littlebit.feed_forward_length", c.n_ff);
        g.u32("littlebit.attention.head_count", c.n_head);
        g.u32("littlebit.attention.head_count_kv", c.n_head_kv);
        g.u32("littlebit.attention.key_length", c.head_dim);
        g.u32("littlebit.attention.value_length", c.head_dim);
        g.f32("littlebit.rope.freq_base", c.rope_theta);
        g.f32("littlebit.attention.layer_norm_rms_epsilon", c.rms_eps);
        if (tokenizer) add_tokenizer(g, dir, cfg);

        // Tensor copies: source name -> GGUF name. Shapes come from the source;
        // [1, n] scale vectors become [n].
        std::vector<Copy> copies = {{"model.embed_tokens.weight", "token_embd.weight", embd_type},
                                    {"model.norm.weight", "output_norm.weight"}};
        if (!c.tied) copies.push_back({"lm_head.weight", "output.weight", output_type});
        const std::pair<const char *, const char *> projs[] = {
            {"self_attn.q_proj", "attn_q"},   {"self_attn.k_proj", "attn_k"}, {"self_attn.v_proj", "attn_v"},
            {"self_attn.o_proj", "attn_output"}, {"mlp.gate_proj", "ffn_gate"}, {"mlp.up_proj", "ffn_up"},
            {"mlp.down_proj", "ffn_down"}};
        const std::pair<const char *, const char *> parts[] = {{"U", "lb_u"}, {"V", "lb_v"}, {"u1", "lb_u1"},
                                                                {"u2", "lb_u2"}, {"v1", "lb_v1"}, {"v2", "lb_v2"}};
        for (int l = 0; l < c.n_layer; l++) {
            const std::string s = "model.layers." + std::to_string(l) + ".", d = "blk." + std::to_string(l) + ".";
            copies.push_back({s + "input_layernorm.weight", d + "attn_norm.weight"});
            copies.push_back({s + "post_attention_layernorm.weight", d + "ffn_norm.weight"});
            if (c.qk_norm) {
                copies.push_back({s + "self_attn.q_norm.weight", d + "attn_q_norm.weight"});
                copies.push_back({s + "self_attn.k_norm.weight", d + "attn_k_norm.weight"});
            }
            if (c.qkv_bias)
                for (const char * x : {"q", "k", "v"})
                    copies.push_back({s + "self_attn." + x + "_proj.bias", d + "attn_" + x + ".bias"});
            for (const auto & [hp, gp] : projs)
                for (const char * res : {"", "_R"})
                    for (const auto & [hs, gs] : parts) {
                        const bool        packed = hs[0] == 'U' || hs[0] == 'V';
                        const std::string src = s + hp + "." + hs + res + (packed ? "_packed" : "");
                        copies.push_back({src, d + gp + "." + gs + (res[0] ? "_r" : "")});
                    }
        }
        size_t                            total = 0;
        std::map<std::string, std::vector<uint8_t>> qdata;  // quantized tensors, alive until write
        for (const Copy & cp : copies) {
            const Tensor * t = w->st.find(cp.src);
            if (!t) throw std::runtime_error("missing tensor " + cp.src);
            std::vector<int64_t> shape = t->shape;
            if (shape.size() == 2 && shape[0] == 1) shape.erase(shape.begin());  // [1, n] -> [n]
            const uint32_t type = t->dtype == "I32"    ? GGML_TYPE_I32_ID
                                  : t->dtype == "BF16" ? GGML_TYPE_BF16_ID
                                  : t->dtype == "F16"  ? GGML_TYPE_F16_ID
                                  : t->dtype == "F32"  ? GGML_TYPE_F32_ID
                                                       : 0xffffffffu;
            if (type == 0xffffffffu) throw std::runtime_error(cp.src + ": unexpected dtype " + t->dtype);
            if (cp.quant != WType::BF16) {
                const auto tq = std::chrono::steady_clock::now();
                auto &     q  = qdata[cp.dst] = quantize(*t, cp.quant);
                std::fprintf(stderr, "quantized %s to %s: %.3f GB in %.1f s\n", cp.dst.c_str(), wtype_name(cp.quant),
                             q.size() / 1e9,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - tq).count());
                g.tensor(cp.dst, ggml_id(cp.quant), std::vector<int64_t>(shape.rbegin(), shape.rend()), q.data(), q.size());
                total += q.size();
                continue;
            }
            g.tensor(cp.dst, type, std::vector<int64_t>(shape.rbegin(), shape.rend()), t->data, t->nbytes);
            total += t->nbytes;
        }
        std::fprintf(stderr, "writing %s: %zu tensors, %.3f GB of tensor data\n", out.c_str(), copies.size(),
                     total / 1e9);
        if (!g.write(out, err)) throw std::runtime_error(err);

        if (verify) {
            auto v = Weights::load(out, err);
            if (!v) throw std::runtime_error("written file does not load: " + err);
            for (const Copy & cp : copies) {
                const Tensor * a = w->st.find(cp.src);
                const Tensor * b = v->gg.find(cp.dst);
                if (cp.quant != WType::BF16) {
                    const auto & q = qdata[cp.dst];
                    if (!b || b->nbytes != q.size() || std::memcmp(q.data(), b->data, q.size()) != 0)
                        throw std::runtime_error("verification failed for " + cp.dst);
                    const QMat & m = cp.dst == "output.weight" ? v->lm_head : v->embed;
                    std::fprintf(stderr, "%s %s: relative RMS error %.5f against BF16, dequantizers agree\n",
                                 cp.dst.c_str(), wtype_name(cp.quant), check_quant(*a, m));
                    continue;
                }
                if (!b || a->nbytes != b->nbytes || std::memcmp(a->data, b->data, a->nbytes) != 0)
                    throw std::runtime_error("verification failed for " + cp.dst);
            }
            if (tokenizer && vocab_gguf_bytes(v->gg).empty()) throw std::runtime_error("tokenizer export failed");
            std::fprintf(stderr, "verified: all %zu tensors match the source, model and tokenizer load\n",
                         copies.size());
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "done in %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
