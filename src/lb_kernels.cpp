// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
#include "lb_kernels.hpp"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>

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

// ------------------------------------------------------------- binary matmul

namespace {

// Sum of a[k] over the columns whose sign bit is 1 (sign -1).
inline float masked_sum(const float * a, const uint32_t * w, int words) {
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
        for (int i = 0; i < n; i++) {
            float32x4_t s = vdupq_n_f32(0.f);
            for (int k = 0; k < kpad; k += 4) s = vaddq_f32(s, vld1q_f32(A + static_cast<size_t>(i) * kpad + k));
            total[i] = vaddvq_f32(s);
        }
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
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, rows, kpad, 1.f, A, kpad, blk.data(), kpad, 0.f,
                        out + m0, M);
        }
    });
}

// ------------------------------------------------------------- BF16 matmul

void bf16_matmul(ThreadPool & pool, const float * A, int n, const uint16_t * W, int M, int K, float * out) {
    if (n == 1) {
        pool.parallel_for(M, [&](int64_t b, int64_t e) {
            for (int64_t m = b; m < e; m++) {
                const uint16_t * w   = W + m * K;
                float32x4_t      acc = vdupq_n_f32(0.f);
                for (int k = 0; k < K; k += 4) {
                    const uint32x4_t u = vshll_n_u16(vld1_u16(w + k), 16);
                    acc                = vfmaq_f32(acc, vld1q_f32(A + k), vreinterpretq_f32_u32(u));
                }
                out[m] = vaddvq_f32(acc);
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
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, rows, K, 1.f, A, K, blk.data(), K, 0.f, out + m0,
                        M);
        }
    });
}

}  // namespace rokaiko::lb
