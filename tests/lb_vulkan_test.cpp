// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Vulkan kernels against the CPU kernels (LB-9). No model needed. Without a
// Vulkan device the test is skipped (exit 0) unless LB_REQUIRE_VULKAN is set.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "lb_kernels.hpp"
#include "lb_quant.hpp"
#include "lb_vulkan.hpp"

using namespace rokaiko::lb;

namespace {
int failures = 0;

// Max |a - b| relative to max |b|.
double rel_err(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); i++) {
        num = std::max(num, std::fabs(static_cast<double>(a[i]) - b[i]));
        den = std::max(den, std::fabs(static_cast<double>(b[i])));
    }
    return den > 0 ? num / den : 1.0;  // an all-zero reference means the test itself is broken
}

void check(bool ok, const std::string & what, double err) {
    std::printf("%s %s (rel %.1e)\n", ok ? "ok  " : "FAIL", what.c_str(), err);
    if (!ok) failures++;
}

uint16_t f32_to_fp16(float f) {  // small normal values only
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int      e = static_cast<int>((u >> 23) & 0xff) - 127 + 15;
    return static_cast<uint16_t>(s | static_cast<uint32_t>(e) << 10 | ((u >> 13) & 0x3ffu));
}

// Random blocks with finite scales: every byte random, then each block's fp16 scale fields set.
std::vector<uint8_t> random_matrix(WType t, int rows, int cols, std::mt19937 & rng) {
    std::vector<uint8_t>                 b(static_cast<size_t>(rows) * wtype_row_bytes(t, cols));
    std::uniform_int_distribution<int>   byte(0, 255);
    std::uniform_real_distribution<float> sc(0.002f, 0.05f);
    for (auto & x : b) x = static_cast<uint8_t>(byte(rng));
    const int bb = wtype_block_bytes(t);
    auto      put = [&](size_t off, float v) {
        const uint16_t h = f32_to_fp16(v);
        b[off]           = static_cast<uint8_t>(h & 0xff);
        b[off + 1]       = static_cast<uint8_t>(h >> 8);
    };
    if (t == WType::BF16) {  // random bf16 values with a bounded exponent
        for (size_t i = 0; i < b.size(); i += 2) b[i + 1] = static_cast<uint8_t>((b[i + 1] & 0x80) | 0x3c | (b[i + 1] & 1));
        return b;
    }
    for (size_t off = 0; off < b.size(); off += bb) {
        if (t == WType::Q8_0) put(off, sc(rng));
        if (t == WType::Q4_K) {
            put(off, sc(rng));
            put(off + 2, sc(rng));
        }
        if (t == WType::Q6_K) put(off + 208, sc(rng));
    }
    return b;
}

std::vector<float> randv(size_t n, std::mt19937 & rng) {
    std::normal_distribution<float> nd;
    std::vector<float>              v(n);
    for (auto & x : v) x = nd(rng);
    return v;
}
}  // namespace

int main() {
    std::string err;
    auto        vk = VulkanKernels::create(err);
    if (!vk) {
        std::printf("no Vulkan device: %s\n", err.c_str());
        const char * req = std::getenv("LB_REQUIRE_VULKAN");
        return req && req[0] ? 1 : 0;
    }
    std::printf("device: %s\nprefill: %s\n", vk->device_name().c_str(), vk->prefill_path().c_str());
    // The float32 kernels at the strict tolerance; where the device has them, the
    // cooperative-matrix (float16 input) kernels too, at the tolerance of half precision.
    // The emulated variant checks everything in that kernel but the driver's matrix operations.
    std::vector<int> cm_modes = {0};
    if (vk->coopmat_supported()) cm_modes.push_back(1);
    if (vk->coopmat_emulation_supported()) cm_modes.push_back(2);
    std::mt19937 rng(7);
    ThreadPool   pool(4);

    // Stage 1 and stage 2 against binary_matmul_naive, at decode and prefill batch sizes.
    // With norm, stage 1 also applies RMSNorm (no weight) to each input row.
    for (int cm : cm_modes) {
    vk->set_coopmat(cm);
    const double tol = cm ? 2e-3 : 1e-5;
    const std::string tag = cm == 1 ? " coopmat" : cm == 2 ? " coopmat-emulated" : "";
    for (int n : cm ? std::vector<int>{16, 21, 70} : std::vector<int>{1, 3, 8, 15, 16, 21, 70})  // 16 and up: tiled
        for (int K : {64, 1024})
            for (int M : {48, 200})
                for (bool norm : {false, true}) {
                    const int             words = K / 32;
                    const float           eps   = 1e-6f;
                    std::vector<uint32_t> S(static_cast<size_t>(M) * words);
                    for (auto & w : S) w = rng();
                    auto A = randv(static_cast<size_t>(n) * K, rng);
                    for (auto & v : A) v *= 3.0f;  // rows far from unit RMS, so a missing norm shows
                    const auto sc = randv(K, rng), so = randv(M, rng);
                    std::vector<float> got(static_cast<size_t>(n) * M), a(A.size()), want(got.size());
                    vk->stage1(A.data(), n, K, S.data(), M, words, K, sc.data(), so.data(), got.data(), norm ? eps : -1.0f);
                    for (int i = 0; i < n; i++) {
                        double ss = 0;
                        for (int k = 0; k < K; k++) ss += static_cast<double>(A[static_cast<size_t>(i) * K + k]) * A[static_cast<size_t>(i) * K + k];
                        const double inv = norm ? 1.0 / std::sqrt(ss / K + eps) : 1.0;
                        for (int k = 0; k < K; k++)
                            a[static_cast<size_t>(i) * K + k] = static_cast<float>(A[static_cast<size_t>(i) * K + k] * inv) * sc[k];
                    }
                    binary_matmul_naive(a.data(), n, S.data(), M, words, want.data());
                    for (int i = 0; i < n; i++)
                        for (int m = 0; m < M; m++) want[static_cast<size_t>(i) * M + m] *= so[m];
                    const double e = rel_err(got, want);
                    check(e < tol, "stage1 n=" + std::to_string(n) + " K=" + std::to_string(K) + " M=" + std::to_string(M) +
                                       (norm ? " norm" : "") + tag,
                          e);
                }
    for (int n : cm ? std::vector<int>{16, 33} : std::vector<int>{1, 5, 16, 33})
        for (int K : {37, 96, 300})  // K need not be a multiple of 32 in stage 2
            for (int mode : {0, 1, 2}) {  // plain, accumulate, bias
                const bool acc = mode == 1;
                const int M = 72, words = (K + 31) / 32, stride = 32 * words;
                std::vector<uint32_t> S0(static_cast<size_t>(M) * words), S1(S0.size());
                for (auto & w : S0) w = rng();
                for (auto & w : S1) w = rng();
                const auto A0 = randv(static_cast<size_t>(n) * stride, rng), A1 = randv(A0.size(), rng);
                const auto so0 = randv(M, rng), so1 = randv(M, rng), init = randv(static_cast<size_t>(n) * M, rng),
                           bias = randv(M, rng);
                std::vector<float> got = init, want(init.size()), p0(init.size()), p1(init.size());
                vk->stage2(A0.data(), A1.data(), n, stride, S0.data(), S1.data(), M, words, K, so0.data(), so1.data(), acc,
                           got.data(), mode == 2 ? bias.data() : nullptr);
                // Columns at or past K are ignored: zero them for the oracle.
                auto z0 = A0, z1 = A1;
                for (int i = 0; i < n; i++)
                    for (int k = K; k < stride; k++) z0[static_cast<size_t>(i) * stride + k] = z1[static_cast<size_t>(i) * stride + k] = 0;
                binary_matmul_naive(z0.data(), n, S0.data(), M, words, p0.data());
                binary_matmul_naive(z1.data(), n, S1.data(), M, words, p1.data());
                for (int i = 0; i < n; i++)
                    for (int m = 0; m < M; m++) {
                        const size_t o = static_cast<size_t>(i) * M + m;
                        want[o] = so0[m] * p0[o] + so1[m] * p1[o] + (acc ? init[o] : 0.f) + (mode == 2 ? bias[m] : 0.f);
                    }
                const double e = rel_err(got, want);
                check(e < tol,
                      "stage2 n=" + std::to_string(n) + " K=" + std::to_string(K) + (acc ? " acc" : mode == 2 ? " bias" : "") + tag,
                      e);
            }
    }
    vk->set_coopmat(0);

    // Attention against a float64 reference: split-key decode (one chunk and several), the
    // prefill kernel (16+ tokens) and the fallback (more than 8 query heads per KV head).
    struct AttnShape { int H, Hk, D; };
    for (AttnShape sh : {AttnShape{32, 8, 128}, AttnShape{14, 2, 64}, AttnShape{16, 8, 96}, AttnShape{12, 1, 128}})
        for (int n : {1, 3, 15, 16, 40})
            for (int pos0 : {0, 7, 700, 3000}) {
                const int  q_dim = sh.H * sh.D, kv_dim = sh.Hk * sh.D, len = pos0 + n;
                const auto Q = randv(static_cast<size_t>(n) * q_dim, rng), Kc = randv(static_cast<size_t>(len) * kv_dim, rng),
                           Vc = randv(Kc.size(), rng);
                std::vector<float> got(Q.size()), want(Q.size());
                vk->attention(Q.data(), Kc.data(), Vc.data(), n, pos0, sh.H, sh.Hk, sh.D, got.data());
                const double scale = 1.0 / std::sqrt(static_cast<double>(sh.D));
                std::vector<double> s(len);
                for (int i = 0; i < n; i++)
                    for (int h = 0; h < sh.H; h++) {
                        const int    kh = h / (sh.H / sh.Hk), L = pos0 + i + 1;
                        const float *q  = &Q[static_cast<size_t>(i) * q_dim + h * sh.D];
                        double       mx = -1e300, sum = 0;
                        for (int j = 0; j < L; j++) {
                            double d = 0;
                            for (int e = 0; e < sh.D; e++) d += static_cast<double>(q[e]) * Kc[static_cast<size_t>(j) * kv_dim + kh * sh.D + e];
                            s[j] = d * scale;
                            mx   = std::max(mx, s[j]);
                        }
                        for (int j = 0; j < L; j++) sum += s[j] = std::exp(s[j] - mx);
                        for (int e = 0; e < sh.D; e++) {
                            double o = 0;
                            for (int j = 0; j < L; j++) o += s[j] * Vc[static_cast<size_t>(j) * kv_dim + kh * sh.D + e];
                            want[static_cast<size_t>(i) * q_dim + h * sh.D + e] = static_cast<float>(o / sum);
                        }
                    }
                const double e = rel_err(got, want);
                check(e < 2e-5, "attention H=" + std::to_string(sh.H) + "/" + std::to_string(sh.Hk) + " D=" + std::to_string(sh.D) +
                                    " n=" + std::to_string(n) + " pos0=" + std::to_string(pos0),
                      e);
            }

    // Gate and up stage 2 with SwiGLU fused, against two stage-2 oracles.
    for (int n : {1, 4, 9, 15})
        for (int K : {64, 300}) {
            const int             M = 136, words = (K + 31) / 32, stride = 32 * words;
            std::vector<uint32_t> S[4];
            std::vector<float>    A[4], so[4], z[4], p[4];
            for (int j = 0; j < 4; j++) {
                S[j].resize(static_cast<size_t>(M) * words);
                for (auto & w : S[j]) w = rng();
                A[j]  = randv(static_cast<size_t>(n) * stride, rng);
                so[j] = randv(M, rng);
                for (auto & v : so[j]) v *= 0.05f;  // keep gate values in silu's interesting range
                z[j] = A[j];
                for (int i = 0; i < n; i++)
                    for (int k = K; k < stride; k++) z[j][static_cast<size_t>(i) * stride + k] = 0;
                p[j].resize(static_cast<size_t>(n) * M);
                binary_matmul_naive(z[j].data(), n, S[j].data(), M, words, p[j].data());
            }
            const float *    Ap[4] = {A[0].data(), A[1].data(), A[2].data(), A[3].data()};
            const uint32_t * Sp[4] = {S[0].data(), S[1].data(), S[2].data(), S[3].data()};
            const float *    op[4] = {so[0].data(), so[1].data(), so[2].data(), so[3].data()};
            std::vector<float> got(static_cast<size_t>(n) * M), want(got.size());
            vk->glu(Ap, n, stride, Sp, M, words, K, op, got.data());
            for (int i = 0; i < n; i++)
                for (int m = 0; m < M; m++) {
                    const size_t o = static_cast<size_t>(i) * M + m;
                    const double g = so[0][m] * p[0][o] + so[1][m] * p[1][o], u = so[2][m] * p[2][o] + so[3][m] * p[3][o];
                    want[o]        = static_cast<float>(g / (1.0 + std::exp(-g)) * u);
                }
            const double e = rel_err(got, want);
            check(e < 1e-5, "glu n=" + std::to_string(n) + " K=" + std::to_string(K), e);
        }

    // Embedding-shaped matrices of every type: lookup is exact, matmul matches qmat_matmul.
    for (WType t : {WType::BF16, WType::Q8_0, WType::Q4_K, WType::Q6_K}) {
        const int  M = 300, K = 512;
        const auto bytes = random_matrix(t, M, K, rng);
        QMat       W;
        W.type = t;
        W.data = bytes.data();
        W.rows = M;
        W.cols = K;
        const std::vector<int32_t> tok = {0, 299, 17, 17, 150};
        std::vector<float>         got(tok.size() * K), want(got.size());
        vk->embed(W, tok.data(), static_cast<int>(tok.size()), got.data());
        for (size_t i = 0; i < tok.size(); i++) dequant_row(W, tok[i], want.data() + i * K);
        check(got == want, std::string("embed ") + wtype_name(t) + " exact", rel_err(got, want));
        for (int n : {1, 9, 16, 37}) {
            const auto         A = randv(static_cast<size_t>(n) * K, rng);
            std::vector<float> g(static_cast<size_t>(n) * M), w(g.size());
            vk->qmat_matmul(A.data(), n, W, g.data());
            qmat_matmul(pool, A.data(), n, W, w.data());
            const double e = rel_err(g, w);
            check(e < 1e-5, std::string("matmul ") + wtype_name(t) + " n=" + std::to_string(n), e);
        }
    }

    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
