// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// GGUF reader/writer tests for the LittleBit engine (LB-3). No model needed.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "lb_gguf.hpp"
#include "lb_sha256.hpp"

using namespace rokaiko::lb;

namespace {
int failures = 0;

void check(bool ok, const std::string & what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) failures++;
}

std::string tmpdir() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path d = fs::temp_directory_path() / ("lb-gguf-test-" + std::to_string(stamp));
    fs::create_directories(d);
    return d.u8string();
}

std::vector<char> slurp(const std::string & p) {
    std::ifstream f(u8path(p), std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void spit(const std::string & p, const std::vector<char> & b, size_t n) {
    std::ofstream(u8path(p), std::ios::binary).write(b.data(), static_cast<std::streamsize>(n));
}

// A tiny LittleBit-shaped header: hyperparameters and a tokenizer, no tensors needed for the vocab test.
void littlebit_keys(GgufWriter & w) {
    w.str("general.architecture", "littlebit");
    w.str("general.name", "tiny");
    w.u32("general.alignment", 32);
    w.u32("littlebit.format_version", 1);
    w.str("littlebit.base_architecture", "qwen3");
    w.boolean("littlebit.residual", true);
    for (const char * k : {"block_count", "context_length", "embedding_length", "feed_forward_length",
                           "attention.head_count", "attention.head_count_kv", "attention.key_length",
                           "attention.value_length", "vocab_size"})
        w.u32(std::string("littlebit.") + k, 8);
    w.f32("littlebit.rope.freq_base", 1e6f);
    w.f32("littlebit.attention.layer_norm_rms_epsilon", 1e-6f);
    w.str("tokenizer.ggml.model", "gpt2");
    w.arr_str("tokenizer.ggml.tokens", {"a", "b", "<|end|>"});
    w.arr_i32("tokenizer.ggml.token_type", {1, 1, 3});
    w.str("tokenizer.chat_template", "{{ messages }}");
}
}  // namespace

int main() {
    {  // SHA-256 test vectors (FIPS 180-4 examples and NIST CAVP)
        check(rokaiko::lb::sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
        check(rokaiko::lb::sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
        const char * two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        check(rokaiko::lb::sha256_hex(two, std::strlen(two)) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "sha256 two blocks");
        const std::string mil(1000000, 'a');
        check(rokaiko::lb::sha256_hex(mil.data(), mil.size()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "sha256 million a");
    }
    const std::string dir = tmpdir(), path = dir + "/t.gguf";
    std::string       err;

    // Round trip: keys of every kind, I32 / BF16 / F32 tensors with odd sizes.
    std::vector<int32_t>  packed(3 * 5);
    std::vector<uint16_t> scales(7);
    std::vector<float>    vec(3);
    for (size_t i = 0; i < packed.size(); i++) packed[i] = static_cast<int32_t>(0x9e3779b9u * (i + 1));
    for (size_t i = 0; i < scales.size(); i++) scales[i] = static_cast<uint16_t>(0x3f80 + i);
    vec = {1.5f, -2.f, 3.25f};
    {
        GgufWriter w;
        littlebit_keys(w);
        w.tensor("blk.0.attn_q.lb_u", GGML_TYPE_I32_ID, {3, 5}, packed.data(), packed.size() * 4);
        w.tensor("blk.0.attn_q.lb_u1", GGML_TYPE_BF16_ID, {7}, scales.data(), scales.size() * 2);
        w.tensor("v", GGML_TYPE_F32_ID, {3}, vec.data(), vec.size() * 4);
        check(w.write(path, err), "write " + err);
    }
    {
        Gguf g;
        check(g.open(path, err), "open " + err);
        check(g.str("general.architecture") == "littlebit" && g.u32("littlebit.block_count") == 8 &&
                  g.f32("littlebit.rope.freq_base") == 1e6f && g.boolean("littlebit.residual"),
              "scalar keys round-trip");
        const GgufKV * toks = g.kv("tokenizer.ggml.tokens");
        check(toks && toks->type == GGUF_ARR && toks->arr_type == GGUF_STR && toks->arr_n == 3, "string array key");
        const Tensor & u = g.get("blk.0.attn_q.lb_u", "I32", {5, 3});  // row-major: ne reversed
        check(std::memcmp(u.data, packed.data(), packed.size() * 4) == 0, "I32 tensor data and reversed shape");
        const Tensor & s = g.get("blk.0.attn_q.lb_u1", "BF16", {7});
        check(std::memcmp(s.data, scales.data(), scales.size() * 2) == 0, "BF16 tensor data");
        check(std::memcmp(g.get("v", "F32", {3}).data, vec.data(), 12) == 0, "F32 tensor data");
        const auto * base = static_cast<const uint8_t *>(g.map_base());
        bool         aligned = true;
        for (const auto & [n, t] : g.tensors()) aligned = aligned && (t.data - base) % 32 == 0;
        check(aligned, "tensor data 32-byte aligned in the file");
        bool threw = false;
        try {
            g.get("v", "BF16", {3});
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "dtype mismatch is rejected");
        threw = false;
        try {
            g.u32("general.name");
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "key type mismatch is rejected");
    }

    // Corrupt files are rejected with an error, never read past the end.
    const auto bytes = slurp(path);
    for (size_t cut : {size_t(3), size_t(30), bytes.size() / 2, bytes.size() - 32}) {  // the last cut reaches into tensor data, past the trailing padding
        spit(dir + "/cut.gguf", bytes, cut);
        Gguf g;
        check(!g.open(dir + "/cut.gguf", err), "truncated at " + std::to_string(cut) + " bytes rejected");
    }
    {
        auto b = bytes;
        b[0]   = 'X';
        spit(dir + "/magic.gguf", b, b.size());
        Gguf g;
        check(!g.open(dir + "/magic.gguf", err), "bad magic rejected");
    }
    {
        GgufWriter w;
        w.str("general.architecture", "littlebit");
        w.tensor("q4", 2 /* Q4_0 */, {32}, packed.data(), 18);
        w.write(dir + "/q4.gguf", err);
        Gguf g;
        check(!g.open(dir + "/q4.gguf", err) && err.find("not allowed") != std::string::npos,
              "a ggml type outside the format (Q4_0) is rejected");
    }
    {  // LB-4 block types: dtype name and byte size from the block layout
        std::vector<uint8_t> blocks(2 * 34 * 2 + 2 * 210, 0);
        GgufWriter           w;
        w.str("general.architecture", "littlebit");
        w.tensor("q8", 8 /* Q8_0 */, {64, 2}, blocks.data(), 2 * 34 * 2);
        w.tensor("q6", 14 /* Q6_K */, {256, 2}, blocks.data(), 2 * 210);
        w.tensor("bad", 12 /* Q4_K */, {128, 1}, blocks.data(), 72);
        w.write(dir + "/qk.gguf", err);
        Gguf g;
        check(!g.open(dir + "/qk.gguf", err) && err.find("multiple of the block") != std::string::npos,
              "a Q4_K row shorter than its 256-value block is rejected");
        GgufWriter w2;
        w2.str("general.architecture", "littlebit");
        w2.tensor("q8", 8, {64, 2}, blocks.data(), 2 * 34 * 2);
        w2.tensor("q6", 14, {256, 2}, blocks.data(), 2 * 210);
        w2.write(dir + "/qk2.gguf", err);
        Gguf g2;
        err.clear();
        const bool ok = g2.open(dir + "/qk2.gguf", err);
        check(ok && g2.find("q8")->dtype == "Q8_0" && g2.find("q8")->nbytes == 136 && g2.find("q6")->dtype == "Q6_K" &&
                  g2.find("q6")->nbytes == 420 && g2.find("q6")->shape == std::vector<int64_t>({2, 256}),
              "Q8_0 and Q6_K tensors read with their block sizes" + (err.empty() ? std::string() : ": " + err));
    }

    // Vocab-only export for llama.cpp: tagged qwen3, tokenizer keys copied verbatim, cached by content.
    {
        Gguf g;
        g.open(path, err);
        const auto vb = vocab_gguf_bytes(g);
        spit(dir + "/vocab.gguf", std::vector<char>(vb.begin(), vb.end()), vb.size());
        Gguf v;
        err.clear();
        check(v.open(dir + "/vocab.gguf", err), "vocab export parses" + (err.empty() ? std::string() : ": " + err));
        check(v.str("general.architecture") == "qwen3" && v.u32("qwen3.block_count") == 8 && v.tensors().empty(),
              "vocab export is a tensor-less qwen3 file");
        const GgufKV *a = g.kv("tokenizer.ggml.tokens"), *b = v.kv("tokenizer.ggml.tokens");
        check(b && a->raw_size == b->raw_size && std::memcmp(a->raw, b->raw, a->raw_size) == 0,
              "tokenizer keys copied byte for byte");
        const std::string p1 = ensure_vocab_cache(g, dir + "/cache/x", err);
        const std::string p2 = ensure_vocab_cache(g, dir + "/cache/x", err);
        check(!p1.empty() && p1 == p2 && u8path(p1).filename().u8string().rfind("vocab-", 0) == 0, "vocab cache path is stable");
    }

    std::printf(failures ? "FAILED %d\n" : "PASS\n", failures);
    return failures ? 1 : 0;
}
