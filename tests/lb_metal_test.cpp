// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Metal kernel tests for the LittleBit engine (LB-2): every GPU kernel path
// (matrix-vector for n < 16, tiled for n >= 16) against double-precision
// scalar oracles built on the same packed layout as the CPU kernels.
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "lb_kernels.hpp"
#include "lb_metal.hpp"

using namespace rokaiko::lb;

namespace {
int failures = 0;

void check(bool ok, const std::string & what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) failures++;
}

double max_rel(const std::vector<float> & got, const std::vector<double> & want) {
    double mx = 0, scale = 0;
    for (size_t i = 0; i < got.size(); i++) {
        if (!std::isfinite(got[i])) return INFINITY;
        mx    = std::max(mx, std::fabs(got[i] - want[i]));
        scale = std::max(scale, std::fabs(want[i]));
    }
    return mx / scale;
}

inline double sign_at(const uint32_t * row, int k) { return ((row[k / 32] >> (k % 32)) & 1u) ? -1.0 : 1.0; }

std::mt19937                            rng(7);
std::normal_distribution<float>         nd;
std::uniform_int_distribution<uint32_t> ud;

std::vector<uint32_t> random_signs(int M, int words, int K) {
    std::vector<uint32_t> S(static_cast<size_t>(M) * words);
    for (auto & w : S) w = ud(rng);
    if (K % 32)  // documented layout: padding bits are 0
        for (int m = 0; m < M; m++) S[static_cast<size_t>(m) * words + words - 1] &= (1u << (K % 32)) - 1;
    return S;
}

std::vector<float> randn(size_t n, float scale = 1.f) {
    std::vector<float> v(n);
    for (auto & x : v) x = nd(rng) * scale;
    return v;
}
}  // namespace

// --bench: GPU time per dispatch at the real checkpoint's layer shapes, with
// the effective bandwidth over the packed weights (both paths).
int bench(MetalKernels & mk, int n) {
    struct Shape {
        const char * name;
        const char * kind;
        int          M, K;
    } shapes[] = {
        {"q   stage1", "stage1", 544, 4096},   {"q/o stage2", "stage2", 4096, 544},
        {"k/v stage1", "stage1", 208, 4096},   {"k/v stage2", "stage2", 1024, 208},
        {"o   stage1", "stage1", 544, 4096},   {"g/u stage1", "stage1", 824, 4096},
        {"g/u stage2", "stage2", 12288, 824},  {"dn  stage1", "stage1", 824, 12288},
        {"dn  stage2", "stage2", 4096, 824},   {"lm_head", "bf16", 151936, 4096},
        {"lm_head", "q8_0", 151936, 4096},     {"lm_head", "q6_k", 151936, 4096},
        {"lm_head", "q4_k", 151936, 4096},
    };
    struct LinShape {
        const char * name;
        int          d_out, d_in, r, count;  // count: occurrences per layer
    } lins[] = {{"q_proj", 4096, 4096, 544, 1}, {"k/v_proj", 1024, 4096, 208, 2}, {"o_proj", 4096, 4096, 544, 1},
                {"gate/up", 12288, 4096, 824, 2}, {"down_proj", 4096, 12288, 824, 1}};
    std::printf("whole layers, n=%d: sign-masked vs lookup table (GPU us per layer)\n", n);
    double tot_sm = 0, tot_lut = 0;
    for (const LinShape & l : lins) {
        const double sm  = mk.time_linear(l.d_out, l.d_in, l.r, n, false, 200);
        const double lut = mk.time_linear(l.d_out, l.d_in, l.r, n, true, 200);
        tot_sm += sm * l.count;
        tot_lut += lut * l.count;
        std::printf("  %-10s %6d x %-6d r=%-4d  sign-masked %7.1f   lut %7.1f\n", l.name, l.d_out, l.d_in, l.r, sm, lut);
    }
    std::printf("  per transformer layer: sign-masked %.1f us, lut %.1f us (x36: %.2f ms vs %.2f ms)\n", tot_sm,
                tot_lut, tot_sm * 36 / 1e3, tot_lut * 36 / 1e3);
    std::printf("single kernels, n=%d tokens\n", n);
    for (const Shape & s : shapes) {
        const std::string kind = s.kind;
        WType             qt   = WType::BF16;
        const bool        quant = kind != "bf16" && wtype_from_name(kind, qt);
        const double      us    = mk.time_kernel(kind, s.M, s.K, n, kind == "bf16" || quant ? 5 : 200);
        const double      bytes = kind == "bf16" ? 2.0 * s.M * s.K
                                  : quant         ? static_cast<double>(wtype_row_bytes(qt, s.K)) * s.M
                                                  : 2.0 * s.M * ((s.K + 31) / 32) * 4;
        std::printf("  %-11s %-6s M=%-6d K=%-5d %9.1f us  %6.1f GB/s\n", s.name, s.kind, s.M, s.K, us, bytes / us / 1e3);
    }
    return 0;
}

// One pass over every kernel path. With tensor = true the tiled paths
// (n >= 16) run on the tensor units with half activations, so they get a
// half-precision tolerance; everything else stays float32 and keeps 1e-5.
void suite(MetalKernels * mk, bool tensor) {
    mk->use_tensor(tensor);
    const char * tag = tensor ? "[tensor] " : "";
    auto         tol = [&](int n) { return tensor && n >= MetalKernels::kTiledMinTokens ? 2e-3 : 1e-5; };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // Token counts cover the 1-token and 4-token matrix-vector kernels and the
    // tiled kernel with partial token tiles; M = 97 and 200 leave partial row tiles.
    const int ns[] = {1, 3, 5, 16, 17, 40, 100};

    // Stage 1: input width is a multiple of 32 (hidden or intermediate size).
    for (int K : {4096, 12288}) {
        const int words = K / 32, M = 97;
        auto      S  = random_signs(M, words, K);
        auto      sc = randn(K, 0.1f), so = randn(M, 0.1f);
        for (int n : ns) {
            if (K == 12288 && n > 17) continue;  // keep the test fast
            auto                A = randn(static_cast<size_t>(n) * K);
            std::vector<float>  got(static_cast<size_t>(n) * M);
            std::vector<double> want(got.size());
            mk->stage1(A.data(), n, K, S.data(), M, words, K, sc.data(), so.data(), got.data());
            for (int i = 0; i < n; i++)
                for (int m = 0; m < M; m++) {
                    double s = 0;
                    for (int k = 0; k < K; k++)
                        s += A[static_cast<size_t>(i) * K + k] * static_cast<double>(sc[k]) *
                             sign_at(&S[static_cast<size_t>(m) * words], k);
                    want[static_cast<size_t>(i) * M + m] = s * so[m];
                }
            char w[96];
            std::snprintf(w, sizeof w, "%sstage1 K=%d n=%d (rel %.1e)", tag, K, n, max_rel(got, want));
            check(max_rel(got, want) < tol(n), w);
        }
    }

    // Stage 2: ranks from the real checkpoint, padding columns filled with NaN
    // (stale scratch must be ignored), both paths summed, with and without accumulate.
    for (int K : {208, 544, 824}) {
        const int words = (K + 31) / 32, kpad = 32 * words, M = 200;
        auto      S0 = random_signs(M, words, K), S1 = random_signs(M, words, K);
        auto      so0 = randn(M, 0.1f), so1 = randn(M, 0.1f);
        for (int n : ns)
            for (bool acc : {false, true}) {
                std::vector<float> A0(static_cast<size_t>(n) * kpad, nan), A1(A0.size(), nan);
                for (int i = 0; i < n; i++)
                    for (int k = 0; k < K; k++) {
                        A0[static_cast<size_t>(i) * kpad + k] = nd(rng);
                        A1[static_cast<size_t>(i) * kpad + k] = nd(rng);
                    }
                auto                got = randn(static_cast<size_t>(n) * M);
                std::vector<double> want(got.size());
                for (int i = 0; i < n; i++)
                    for (int m = 0; m < M; m++) {
                        double s0 = 0, s1 = 0;
                        for (int k = 0; k < K; k++) {
                            s0 += A0[static_cast<size_t>(i) * kpad + k] * sign_at(&S0[static_cast<size_t>(m) * words], k);
                            s1 += A1[static_cast<size_t>(i) * kpad + k] * sign_at(&S1[static_cast<size_t>(m) * words], k);
                        }
                        const size_t o = static_cast<size_t>(i) * M + m;
                        want[o]        = (acc ? got[o] : 0.0) + s0 * so0[m] + s1 * so1[m];
                    }
                mk->stage2(A0.data(), A1.data(), n, kpad, S0.data(), S1.data(), M, words, K, so0.data(), so1.data(),
                           acc, got.data());
                char w[96];
                std::snprintf(w, sizeof w, "%sstage2 K=%d n=%d acc=%d (rel %.1e)", tag, K, n, acc, max_rel(got, want));
                check(max_rel(got, want) < tol(n), w);
            }
    }

    // Whole factorized layers at the checkpoint's shapes, through the model's
    // dispatch: lookup-table decode (n = 1) and sign-masked paths, against a
    // double-precision oracle of y = sum_p u1 * (U (lat * (V (v2 * x)))).
    {
        struct Shape {
            int d_out, d_in, r;
        } shapes[] = {{1024, 4096, 208}, {4096, 4096, 544}, {12288, 4096, 824}, {4096, 12288, 824}};
        for (const Shape & sh : shapes) {
            const int uw = (sh.r + 31) / 32, vw = sh.d_in / 32;
            std::vector<uint32_t> U[2], V[2];
            std::vector<float>    u1[2], lat[2], v2[2];
            MetalKernels::Factorized F;
            F.d_out = sh.d_out;
            F.d_in  = sh.d_in;
            F.r     = sh.r;
            for (int p = 0; p < 2; p++) {
                U[p]   = random_signs(sh.d_out, uw, sh.r);
                V[p]   = random_signs(sh.r, vw, sh.d_in);
                u1[p]  = randn(sh.d_out, 0.05f);
                lat[p] = randn(sh.r, 0.05f);
                v2[p]  = randn(sh.d_in, 0.05f);
                F.U[p] = U[p].data(), F.V[p] = V[p].data(), F.u1[p] = u1[p].data(), F.lat[p] = lat[p].data(),
                F.v2[p] = v2[p].data();
            }
            for (int n : {1, 3, 17})
                for (bool lut : {true, false}) {
                    if (lut && n != 1) continue;
                    auto                x = randn(static_cast<size_t>(n) * sh.d_in);
                    std::vector<float>  got(static_cast<size_t>(n) * sh.d_out);
                    std::vector<double> want(got.size(), 0.0), t(sh.r);
                    mk->linear(F, x.data(), n, got.data(), lut);
                    for (int i = 0; i < n; i++)
                        for (int p = 0; p < 2; p++) {
                            for (int k = 0; k < sh.r; k++) {
                                double s = 0;
                                for (int j = 0; j < sh.d_in; j++)
                                    s += x[static_cast<size_t>(i) * sh.d_in + j] * static_cast<double>(v2[p][j]) *
                                         sign_at(&V[p][static_cast<size_t>(k) * vw], j);
                                t[k] = s * lat[p][k];
                            }
                            for (int m = 0; m < sh.d_out; m++) {
                                double s = 0;
                                for (int k = 0; k < sh.r; k++) s += t[k] * sign_at(&U[p][static_cast<size_t>(m) * uw], k);
                                want[static_cast<size_t>(i) * sh.d_out + m] += s * u1[p][m];
                            }
                        }
                    char w[112];
                    std::snprintf(w, sizeof w, "%slinear %dx%d r=%d n=%d %s (rel %.1e)", tag, sh.d_out, sh.d_in, sh.r, n,
                                  lut ? "lut" : "sign-masked", max_rel(got, want));
                    check(max_rel(got, want) < tol(n), w);
                }
        }
    }

    // BF16 matmul (lm_head): decode, small batch and tiled paths.
    {
        const int             M = 300, K = 4096;
        std::vector<uint16_t> W(static_cast<size_t>(M) * K);
        for (auto & w : W) {
            float    f = nd(rng) * 0.05f;
            uint32_t u;
            __builtin_memcpy(&u, &f, 4);
            w = static_cast<uint16_t>(u >> 16);
        }
        for (int n : {1, 6, 33}) {
            auto                A = randn(static_cast<size_t>(n) * K);
            std::vector<float>  got(static_cast<size_t>(n) * M);
            std::vector<double> want(got.size());
            mk->bf16_matmul(A.data(), n, W.data(), M, K, got.data());
            for (int i = 0; i < n; i++)
                for (int m = 0; m < M; m++) {
                    double s = 0;
                    for (int k = 0; k < K; k++)
                        s += A[static_cast<size_t>(i) * K + k] * static_cast<double>(bf16_to_f32(W[static_cast<size_t>(m) * K + k]));
                    want[static_cast<size_t>(i) * M + m] = s;
                }
            char w[96];
            std::snprintf(w, sizeof w, "%sbf16_matmul n=%d (rel %.1e)", tag, n, max_rel(got, want));
            check(max_rel(got, want) < tol(n), w);
        }
    }

    // Quantized lm_head and token_embd (LB-4): random blocks with small finite
    // scales; the oracle is the CPU dequantizer (checked against ggml's in
    // lb_quant_test) and a double-precision dot product.
    for (WType t : {WType::Q8_0, WType::Q4_K, WType::Q6_K}) {
        const int            M = 300, K = 4096;
        const size_t         rb = wtype_row_bytes(t, K);
        std::vector<uint8_t> W(rb * M);
        for (auto & b : W) b = static_cast<uint8_t>(ud(rng));
        auto put_half = [&](uint8_t * p, float f) {
            const _Float16 h = static_cast<_Float16>(f);
            __builtin_memcpy(p, &h, 2);
        };
        const int bb = wtype_block_bytes(t);
        for (size_t b = 0; b < W.size() / bb; b++) {
            uint8_t * blk = &W[b * bb];
            if (t == WType::Q8_0) put_half(blk, 0.002f * (1 + b % 7));
            if (t == WType::Q4_K) put_half(blk, 0.0005f * (1 + b % 5)), put_half(blk + 2, 0.0003f * (1 + b % 3));
            if (t == WType::Q6_K) put_half(blk + 208, 0.00005f * (1 + b % 5));
        }
        QMat Q;
        Q.type = t, Q.data = W.data(), Q.rows = M, Q.cols = K;
        std::vector<float> rows(static_cast<size_t>(M) * K);
        for (int m = 0; m < M; m++) dequant_row(Q, m, &rows[static_cast<size_t>(m) * K]);
        for (int n : {1, 6, 33}) {
            auto                A = randn(static_cast<size_t>(n) * K);
            std::vector<float>  got(static_cast<size_t>(n) * M);
            std::vector<double> want(got.size());
            mk->qmat_matmul(A.data(), n, Q, got.data());
            for (int i = 0; i < n; i++)
                for (int m = 0; m < M; m++) {
                    double s = 0;
                    for (int k = 0; k < K; k++)
                        s += A[static_cast<size_t>(i) * K + k] * static_cast<double>(rows[static_cast<size_t>(m) * K + k]);
                    want[static_cast<size_t>(i) * M + m] = s;
                }
            char w[96];
            std::snprintf(w, sizeof w, "%s%s matmul n=%d (rel %.1e)", tag, wtype_name(t), n, max_rel(got, want));
            check(max_rel(got, want) < tol(n), w);
        }
        if (!tensor) {  // the embedding gather has one kernel per type
            const std::vector<int32_t> tok = {0, 299, 17, 17, 150};
            std::vector<float>         got(tok.size() * K);
            mk->embed(Q, tok.data(), static_cast<int>(tok.size()), got.data());
            bool same = true;
            for (size_t i = 0; i < tok.size(); i++)
                same = same && std::memcmp(&got[i * K], &rows[static_cast<size_t>(tok[i]) * K], K * 4) == 0;
            check(same, std::string(wtype_name(t)) + " embedding rows equal the CPU dequantizer bit for bit");
        }
    }

}

int main(int argc, char ** argv) {
    std::string err;
    auto        mk = MetalKernels::create(err);
    if (!mk) {
        std::printf("FAIL Metal unavailable: %s\n", err.c_str());
        return 1;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") return bench(*mk, argc > 2 ? std::atoi(argv[2]) : 1);
    suite(mk.get(), false);
    if (mk->tensor_available()) suite(mk.get(), true);
    else std::printf("tensor-unit prefill not available on this GPU: tiled paths tested with simdgroup kernels only\n");
    std::printf(failures ? "FAILED %d\n" : "PASS\n", failures);
    return failures ? 1 : 0;
}
