// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Kernel tests for the LittleBit CPU engine: optimized paths against scalar oracles.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "lb_kernels.hpp"

using namespace rokaiko::lb;

namespace {
int failures = 0;

void check(bool ok, const char * what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) failures++;
}

double max_rel(const std::vector<float> & a, const std::vector<float> & b) {
    double mx = 0, scale = 0;
    for (size_t i = 0; i < a.size(); i++) {
        mx    = std::max(mx, static_cast<double>(std::fabs(a[i] - b[i])));
        scale = std::max(scale, static_cast<double>(std::fabs(b[i])));
    }
    return mx / scale;
}
}  // namespace

int main() {
    // CI sets LB_EXPECT_SIMD, so a build that silently fell back to the scalar kernels fails.
    std::printf("kernels: simd %s, gemm %s\n", simd_name(), gemm_name());
    if (const char * want = std::getenv("LB_EXPECT_SIMD"); want != nullptr && std::strcmp(want, simd_name()) != 0) {
        std::printf("FAIL expected simd %s\n", want);
        return 1;
    }
    std::mt19937                          rng(42);
    std::normal_distribution<float>       nd;
    std::uniform_int_distribution<uint32_t> ud;
    ThreadPool                            pool(4);

    // Ranks from the real checkpoint (208, 544, 824 -> padded) plus a 4096-wide input.
    for (int K : {208, 544, 824, 4096}) {
        const int words = (K + 31) / 32, kpad = 32 * words, M = 97;
        std::vector<uint32_t> S(static_cast<size_t>(M) * words);
        for (auto & w : S) w = ud(rng);
        if (K % 32)  // documented layout: padding bits are 0
            for (int m = 0; m < M; m++) S[static_cast<size_t>(m) * words + words - 1] &= (1u << (K % 32)) - 1;
        for (int n : {1, 3, 4, 5, 17}) {
            std::vector<float> A(static_cast<size_t>(n) * kpad, 0.f);
            for (int i = 0; i < n; i++)
                for (int k = 0; k < K; k++) A[static_cast<size_t>(i) * kpad + k] = nd(rng);
            std::vector<float> got(static_cast<size_t>(n) * M), want(got.size());
            binary_matmul(pool, A.data(), n, S.data(), M, words, got.data());
            binary_matmul_naive(A.data(), n, S.data(), M, words, want.data());
            char what[96];
            std::snprintf(what, sizeof what, "binary_matmul K=%d n=%d (rel %.1e)", K, n, max_rel(got, want));
            check(max_rel(got, want) < 1e-5, what);
        }
    }

    // BF16 matmul: decode path (n=1) and SGEMM path (n=6).
    {
        const int             M = 300, K = 4096;
        std::vector<uint16_t> W(static_cast<size_t>(M) * K);
        for (auto & w : W) {
            float    f = nd(rng) * 0.05f;
            uint32_t u;
            std::memcpy(&u, &f, 4);
            w = static_cast<uint16_t>(u >> 16);
        }
        for (int n : {1, 6}) {
            std::vector<float> A(static_cast<size_t>(n) * K);
            for (auto & a : A) a = nd(rng);
            std::vector<float> got(static_cast<size_t>(n) * M), want(got.size());
            bf16_matmul(pool, A.data(), n, W.data(), M, K, got.data());
            for (int i = 0; i < n; i++)
                for (int m = 0; m < M; m++) {
                    double s = 0;
                    for (int k = 0; k < K; k++) s += A[static_cast<size_t>(i) * K + k] * bf16_to_f32(W[static_cast<size_t>(m) * K + k]);
                    want[static_cast<size_t>(i) * M + m] = static_cast<float>(s);
                }
            char what[64];
            std::snprintf(what, sizeof what, "bf16_matmul n=%d (rel %.1e)", n, max_rel(got, want));
            check(max_rel(got, want) < 1e-5, what);
        }
    }

    // parallel_for covers every index exactly once, including n < threads.
    for (int n : {1, 3, 4, 1000}) {
        std::vector<int> hits(n, 0);
        pool.parallel_for(n, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; i++) hits[i]++;
        });
        bool ok = true;
        for (int h : hits) ok = ok && h == 1;
        char what[48];
        std::snprintf(what, sizeof what, "parallel_for n=%d", n);
        check(ok, what);
    }

    std::printf(failures ? "FAILED %d\n" : "PASS\n", failures);
    return failures ? 1 : 0;
}
