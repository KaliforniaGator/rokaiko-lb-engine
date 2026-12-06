// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Tests for lb_quant (LB-4): Rokaiko's dequantizers against ggml's own for
// Q8_0, Q4_K and Q6_K (bit for bit), fp16 conversion over all 65,536 values,
// and the CPU matmul against a double-precision oracle. Only this test and
// the converter link ggml; the engine library does not.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "lb_quant.hpp"
#include "ggml.h"

using namespace rokaiko::lb;

namespace {
int failures = 0;

void check(bool ok, const std::string & what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) failures++;
}

ggml_type ggml_of(WType t) {
    return t == WType::Q8_0 ? GGML_TYPE_Q8_0 : t == WType::Q4_K ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
}
}  // namespace

int main() {
    int fp16_bad = 0;
    for (uint32_t h = 0; h < 65536; h++) {
        const float a = fp16_to_f32(static_cast<uint16_t>(h)), b = ggml_fp16_to_fp32(static_cast<ggml_fp16_t>(h));
        if (std::memcmp(&a, &b, 4) != 0 && !(std::isnan(a) && std::isnan(b))) fp16_bad++;
    }
    check(fp16_bad == 0, "fp16_to_f32 equals ggml for all 65,536 values");

    std::mt19937                    rng(11);
    std::normal_distribution<float> nd;
    const int                       M = 64, K = 4096;
    std::vector<float>              src(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < src.size(); i++) src[i] = nd(rng) * 0.03f * (1 + (i / K) % 4) + (i % 97 == 0 ? 0.4f : 0.f);

    for (WType t : {WType::Q8_0, WType::Q4_K, WType::Q6_K}) {
        const std::string name = wtype_name(t);
        check(wtype_row_bytes(t, K) == ggml_row_size(ggml_of(t), K), name + " row size equals ggml's");
        std::vector<uint8_t> q(wtype_row_bytes(t, K) * M);
        ggml_quantize_chunk(ggml_of(t), src.data(), q.data(), 0, M, K, nullptr);
        QMat W;
        W.type = t, W.data = q.data(), W.rows = M, W.cols = K;
        std::vector<float> a(K), b(K);
        bool               same = true;
        double             e = 0, s = 0;
        for (int r = 0; r < M; r++) {
            dequant_row(W, r, a.data());
            ggml_get_type_traits(ggml_of(t))->to_float(W.row(r), b.data(), K);
            same = same && std::memcmp(a.data(), b.data(), K * 4) == 0;
            for (int k = 0; k < K; k++) {
                const double x = src[static_cast<size_t>(r) * K + k];
                e += (a[k] - x) * (a[k] - x), s += x * x;
            }
        }
        char w[96];
        std::snprintf(w, sizeof w, "%s dequantizes bit for bit like ggml (relative RMS error %.4f)", name.c_str(),
                      std::sqrt(e / s));
        check(same, w);

        ThreadPool pool(4);
        for (int n : {1, 3}) {
            std::vector<float> A(static_cast<size_t>(n) * K), got(static_cast<size_t>(n) * M);
            for (auto & x : A) x = nd(rng);
            qmat_matmul(pool, A.data(), n, W, got.data());
            double mx = 0, scale = 0;
            for (int i = 0; i < n; i++)
                for (int m = 0; m < M; m++) {
                    dequant_row(W, m, a.data());
                    double want = 0;
                    for (int k = 0; k < K; k++) want += static_cast<double>(A[static_cast<size_t>(i) * K + k]) * a[k];
                    mx    = std::max(mx, std::fabs(got[static_cast<size_t>(i) * M + m] - want));
                    scale = std::max(scale, std::fabs(want));
                }
            std::snprintf(w, sizeof w, "%s qmat_matmul n=%d (rel %.1e)", name.c_str(), n, mx / scale);
            check(mx / scale < 1e-5, w);
        }
    }

    WType t;
    check(wtype_from_name("q4_k", t) && t == WType::Q4_K && !wtype_from_name("q5_k", t), "type names parse");
    bool threw = false;
    try {
        wtype_row_bytes(WType::Q4_K, 4000);
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw, "a row length that is not a multiple of the block is rejected");

    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
