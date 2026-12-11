// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
#include "lb_kernels.hpp"

// SIMD: NEON on arm64, AVX2+FMA on x86-64 when compiled with them, else scalar.
// MSVC defines _M_ARM64 rather than __ARM_NEON, and __AVX2__ without __FMA__
// (its /arch:AVX2 includes FMA).
#if (defined(__ARM_NEON) || defined(_M_ARM64)) && !defined(LB_SIMD_SCALAR)
#include <arm_neon.h>
#define LB_SIMD_NEON 1
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER)) && !defined(LB_SIMD_SCALAR)
#include <immintrin.h>
#define LB_SIMD_AVX2 1
#endif

// Dense float GEMM: Accelerate on Apple, CBLAS (OpenBLAS) with LB_BLAS_CBLAS, else built in.
#if defined(__APPLE__) && !defined(LB_BLAS_BUILTIN)
#include <Accelerate/Accelerate.h>
#define LB_HAVE_CBLAS 1
#elif defined(LB_BLAS_CBLAS)
#include <cblas.h>
#define LB_HAVE_CBLAS 1
#endif

#include <algorithm>
#include <condition_variable>
#include <mutex>

namespace rokaiko::lb {

// ------------------------------------------------------------- thread pool

struct ThreadPool::Impl {
    std::vector<std::thread>                    workers;
    std::mutex                                  mu;
    std::condition_variable                     cv_start, cv_done;
    const std::function<void(int64_t, int64_t)> * fn = nullptr;
    int64_t                                     n = 0;
    uint64_t                                    generation = 0;
    int                                         pending = 0;
    bool                                        stop = false;
};

ThreadPool::ThreadPool(int threads) : impl_(new Impl), n_(std::max(1, threads)) {
    for (int t = 1; t < n_; t++) {
        impl_->workers.emplace_back([this, t] {
            uint64_t seen = 0;
            for (;;) {
                const std::function<void(int64_t, int64_t)> * fn;
                int64_t                                       n;
                {
                    std::unique_lock<std::mutex> lk(impl_->mu);
                    impl_->cv_start.wait(lk, [&] { return impl_->stop || impl_->generation != seen; });
                    if (impl_->stop) return;
                    seen = impl_->generation;
                    fn   = impl_->fn;
                    n    = impl_->n;
                }
                const int64_t b = n * t / n_, e = n * (t + 1) / n_;
                if (b < e) (*fn)(b, e);
                std::lock_guard<std::mutex> lk(impl_->mu);
                if (--impl_->pending == 0) impl_->cv_done.notify_one();
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop = true;
    }
    impl_->cv_start.notify_all();
    for (auto & w : impl_->workers) w.join();
    delete impl_;
}

void ThreadPool::parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & fn) {
    if (n <= 0) return;
    if (n_ == 1 || n == 1) {
        fn(0, n);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->fn      = &fn;
        impl_->n       = n;
        impl_->pending = n_ - 1;
        impl_->generation++;
    }
    impl_->cv_start.notify_all();
    const int64_t e = n / n_;
    if (e > 0) fn(0, e);
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv_done.wait(lk, [&] { return impl_->pending == 0; });
}

// ------------------------------------------------------------- portable helpers

const char * simd_name() {
#if defined(LB_SIMD_NEON)
    return "neon";
#elif defined(LB_SIMD_AVX2)
    return "avx2";
#else
    return "scalar";
#endif
}

const char * gemm_name() {
#if defined(LB_HAVE_CBLAS) && defined(__APPLE__) && !defined(LB_BLAS_CBLAS)
    return "accelerate";
#elif defined(LB_HAVE_CBLAS)
    return "cblas";
#else
    return "builtin";
#endif
}

namespace {

#if defined(LB_SIMD_AVX2)
inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s        = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s        = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
#endif

// Sum of a[0..n), n % 8 == 0.
inline float vsum(const float * a, int n) {
#if defined(LB_SIMD_NEON)
    float32x4_t s = vdupq_n_f32(0.f);
    for (int k = 0; k < n; k += 4) s = vaddq_f32(s, vld1q_f32(a + k));
    return vaddvq_f32(s);
#elif defined(LB_SIMD_AVX2)
    __m256 s = _mm256_setzero_ps();
    for (int k = 0; k < n; k += 8) s = _mm256_add_ps(s, _mm256_loadu_ps(a + k));
    return hsum256(s);
#else
    float s[8] = {};
    for (int k = 0; k < n; k += 8)
        for (int j = 0; j < 8; j++) s[j] += a[k + j];
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
#endif
}

// Dot product of float a[0..n) with float b, n % 8 == 0 (built-in GEMM).
inline float vdot(const float * a, const float * b, int n) {
#if defined(LB_SIMD_NEON)
    float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
    for (int k = 0; k < n; k += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k), vld1q_f32(b + k));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
#elif defined(LB_SIMD_AVX2)
    __m256 s = _mm256_setzero_ps();
    for (int k = 0; k < n; k += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s);
    return hsum256(s);
#else
    float s[8] = {};
    for (int k = 0; k < n; k += 8)
        for (int j = 0; j < 8; j++) s[j] += a[k + j] * b[k + j];
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
#endif
}

// Dot product of float a[0..n) with BF16 w, n % 8 == 0.
inline float vdot_bf16(const float * a, const uint16_t * w, int n) {
#if defined(LB_SIMD_NEON)
    float32x4_t acc = vdupq_n_f32(0.f);
    for (int k = 0; k < n; k += 4) {
        const uint32x4_t u = vshll_n_u16(vld1_u16(w + k), 16);
        acc                = vfmaq_f32(acc, vld1q_f32(a + k), vreinterpretq_f32_u32(u));
    }
    return vaddvq_f32(acc);
#elif defined(LB_SIMD_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (int k = 0; k < n; k += 8) {
        const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + k))), 16);
        acc             = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_castsi256_ps(u), acc);
    }
    return hsum256(acc);
#else
    float s[8] = {};
    for (int k = 0; k < n; k += 8)
        for (int j = 0; j < 8; j++) s[j] += a[k + j] * bf16_to_f32(w[k + j]);
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
#endif
}

}  // namespace

void gemm_nt(int n, int rows, int K, const float * A, int lda, const float * B, float * C, int ldc) {
#if defined(LB_HAVE_CBLAS)
    if (n == 1) cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, K, 1.f, B, K, A, 1, 0.f, C, 1);
    else cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, rows, K, 1.f, A, lda, B, K, 0.f, C, ldc);
#else
    // Built in: rows of B stay in cache while every token's row of A passes over them.
    const int K8 = K & ~7;
    for (int r = 0; r < rows; r++) {
        const float * b = B + static_cast<size_t>(r) * K;
        for (int i = 0; i < n; i++) {
            const float * a = A + static_cast<size_t>(i) * lda;
            float         s = vdot(a, b, K8);
            for (int k = K8; k < K; k++) s += a[k] * b[k];
            C[static_cast<size_t>(i) * ldc + r] = s;
        }
    }
#endif
}

// ------------------------------------------------------------- binary matmul

namespace {

// Sum of a[k] over the columns whose sign bit is 1 (sign -1).
inline float masked_sum(const float * a, const uint32_t * w, int words) {
#if defined(LB_SIMD_AVX2)
    const __m256i sel = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    __m256        acc = _mm256_setzero_ps();
    for (int wi = 0; wi < words; wi++) {
        const uint32_t bits = w[wi];
        const float *  p    = a + 32 * wi;
        for (int q = 0; q < 4; q++) {
            const __m256i m = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>(bits >> (8 * q))), sel), sel);
            acc             = _mm256_add_ps(acc, _mm256_and_ps(_mm256_castsi256_ps(m), _mm256_loadu_ps(p + 8 * q)));
        }
    }
    return hsum256(acc);
#elif !defined(LB_SIMD_NEON)
    float s[8] = {};
    for (int wi = 0; wi < words; wi++) {
        const uint32_t bits = w[wi];
        const float *  p    = a + 32 * wi;
        for (int k = 0; k < 32; k++)
            if ((bits >> k) & 1u) s[k & 7] += p[k];
    }
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
#else
    const uint32x4_t sel = {1u, 2u, 4u, 8u};
    float32x4_t      acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
    for (int wi = 0; wi < words; wi++) {
        const uint32_t bits = w[wi];
        const float *  p    = a + 32 * wi;
        for (int q = 0; q < 8; q += 2) {
            const uint32x4_t m0 = vtstq_u32(vdupq_n_u32(bits >> (4 * q)), sel);
            const uint32x4_t m1 = vtstq_u32(vdupq_n_u32(bits >> (4 * q + 4)), sel);
            acc0 = vaddq_f32(acc0, vreinterpretq_f32_u32(vandq_u32(m0, vreinterpretq_u32_f32(vld1q_f32(p + 4 * q)))));
            acc1 = vaddq_f32(acc1,
                             vreinterpretq_f32_u32(vandq_u32(m1, vreinterpretq_u32_f32(vld1q_f32(p + 4 * q + 4)))));
        }
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
}

constexpr int kSmallBatch = 4;
constexpr int kRowBlock   = 64;

}  // namespace

void binary_matmul_naive(const float * A, int n, const uint32_t * S, int M, int words, float * out) {
    const int kpad = 32 * words;
    for (int i = 0; i < n; i++)
        for (int m = 0; m < M; m++) {
            double acc = 0;
            for (int k = 0; k < kpad; k++) {
                const bool neg = (S[static_cast<size_t>(m) * words + k / 32] >> (k % 32)) & 1u;
                acc += neg ? -A[static_cast<size_t>(i) * kpad + k] : A[static_cast<size_t>(i) * kpad + k];
            }
            out[static_cast<size_t>(i) * M + m] = static_cast<float>(acc);
        }
}

void binary_matmul(ThreadPool & pool, const float * A, int n, const uint32_t * S, int M, int words, float * out) {
    const int kpad = 32 * words;
    if (n <= kSmallBatch) {
        float total[kSmallBatch];
        for (int i = 0; i < n; i++) total[i] = vsum(A + static_cast<size_t>(i) * kpad, kpad);
        pool.parallel_for(M, [&](int64_t b, int64_t e) {
            for (int64_t m = b; m < e; m++) {
                const uint32_t * row = S + m * words;
                for (int i = 0; i < n; i++)
                    out[static_cast<size_t>(i) * M + m] =
                        total[i] - 2.f * masked_sum(A + static_cast<size_t>(i) * kpad, row, words);
            }
        });
        return;
    }
    // Larger batches: expand a block of rows to +-1 floats and use SGEMM.
    const int nblocks = (M + kRowBlock - 1) / kRowBlock;
    pool.parallel_for(nblocks, [&](int64_t b, int64_t e) {
        std::vector<float> blk(static_cast<size_t>(kRowBlock) * kpad);
        for (int64_t bi = b; bi < e; bi++) {
            const int m0 = static_cast<int>(bi) * kRowBlock, rows = std::min(kRowBlock, M - m0);
            for (int r = 0; r < rows; r++) {
                const uint32_t * row = S + static_cast<size_t>(m0 + r) * words;
                float *          dst = blk.data() + static_cast<size_t>(r) * kpad;
                for (int wi = 0; wi < words; wi++)
                    for (int bit = 0; bit < 32; bit++) dst[32 * wi + bit] = ((row[wi] >> bit) & 1u) ? -1.f : 1.f;
            }
            gemm_nt(n, rows, kpad, A, kpad, blk.data(), out + m0, M);
        }
    });
}

// ------------------------------------------------------------- BF16 matmul

void bf16_matmul(ThreadPool & pool, const float * A, int n, const uint16_t * W, int M, int K, float * out) {
    if (n == 1) {
        pool.parallel_for(M, [&](int64_t b, int64_t e) {
            const int K8 = K & ~7;
            for (int64_t m = b; m < e; m++) {
                const uint16_t * w = W + m * K;
                float            s = vdot_bf16(A, w, K8);
                for (int k = K8; k < K; k++) s += A[k] * bf16_to_f32(w[k]);
                out[m] = s;
            }
        });
        return;
    }
    constexpr int kBlk    = 256;
    const int     nblocks = (M + kBlk - 1) / kBlk;
    pool.parallel_for(nblocks, [&](int64_t b, int64_t e) {
        std::vector<float> blk(static_cast<size_t>(kBlk) * K);
        for (int64_t bi = b; bi < e; bi++) {
            const int m0 = static_cast<int>(bi) * kBlk, rows = std::min(kBlk, M - m0);
            for (size_t i = 0; i < static_cast<size_t>(rows) * K; i++)
                blk[i] = bf16_to_f32(W[static_cast<size_t>(m0) * K + i]);
            gemm_nt(n, rows, K, A, K, blk.data(), out + m0, M);
        }
    });
}

}  // namespace rokaiko::lb
