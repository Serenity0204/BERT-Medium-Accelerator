// On-board NPU self-test: GEMM and EW results against a C reference.
#include "npu_selftest.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cbo.h"
#include "npu_gemm.h"
#include "perf.h"

namespace
{
    uint32_t rng = 12345;
    int8_t rnd8() { rng = rng * 1664525u + 1013904223u; return static_cast<int8_t>(rng >> 24); }
    int32_t rnd(int lo, int hi) { rng = rng * 1664525u + 1013904223u; return lo + static_cast<int32_t>((rng >> 8) % static_cast<uint32_t>(hi - lo + 1)); }

    int32_t srdhm(int32_t a, int32_t b)
    {
        if (a == b && a == INT32_MIN) return INT32_MAX;
        const int64_t ab = static_cast<int64_t>(a) * b;
        const int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
        return static_cast<int32_t>((ab + nudge) / (1ll << 31));
    }
    int32_t rdbp(int32_t x, int e)
    {
        const int32_t mask = (1 << e) - 1;
        const int32_t rem = x & mask;
        const int32_t th = (mask >> 1) + (x < 0 ? 1 : 0);
        return (x >> e) + (rem > th ? 1 : 0);
    }
    int32_t mbqm(int32_t x, int32_t m, int shift)
    {
        const int ls = shift > 0 ? shift : 0, rs = shift > 0 ? 0 : -shift;
        return rdbp(srdhm(x * (1 << ls), m), rs);
    }

    alignas(32) int8_t X[64 * 72];
    alignas(32) int8_t W[72 * 48];
    alignas(32) int32_t B[48];
    alignas(32) int8_t O[64 * 56];
    alignas(32) int8_t R[64 * 56];

    int gemm_case(const char* name, int T, int K, int N, bool kmajor, bool bias)
    {
        const int xs = K + 3, os = N + 5;
        const int ws = kmajor ? ((N + 3) & ~3) : K + 1;
        for (int i = 0; i < T * xs; ++i) X[i] = rnd8();
        for (int i = 0; i < (kmajor ? K : N) * ws; ++i) W[i] = rnd8();
        for (int i = 0; i < N; ++i) B[i] = rnd(-20000, 20000);
        memset(O, 0x5A, sizeof(O));
        NpuGemm g{};
        g.x = X; g.x_stride = xs; g.w = W; g.w_stride = ws; g.w_kmajor = kmajor;
        g.bias = bias ? B : nullptr; g.out = O; g.out_stride = os;
        g.T = T; g.K = K; g.N = N;
        g.x_offset = 7; g.w_offset = 0;
        g.multiplier = 1518500250; g.shift = -9;
        g.out_offset = -3; g.act_min = -128; g.act_max = 127;
        const bool ok = npu_gemm(g);
        int bad = 0, stray = 0;
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < os; ++n)
            {
                const int8_t got = O[t * os + n];
                if (n >= N) { stray += got != 0x5A; continue; }
                int32_t acc = bias ? B[n] : 0;
                for (int k = 0; k < K; ++k)
                {
                    const int32_t w = kmajor ? W[k * ws + n] : W[n * ws + k];
                    acc += (X[t * xs + k] + g.x_offset) * (w + g.w_offset);
                }
                int32_t v = mbqm(acc, g.multiplier, g.shift) + g.out_offset;
                v = v < -128 ? -128 : v > 127 ? 127 : v;
                if (got != v)
                {
                    if (bad < 4) printf("  %s t=%d n=%d got=%d want=%d\n", name, t, n, got, (int)v);
                    ++bad;
                }
            }
        printf("[%s] gemm %s T=%d K=%d N=%d: ok=%d mismatches=%d stray=%d\n",
               bad || stray || !ok ? "FAIL" : "PASS", name, T, K, N, ok, bad, stray);
        return bad + stray + !ok;
    }

    int ew_case()
    {
        EwParams p{};
        p.mode = EwMode::Add;
        p.a_offset = 5; p.b_offset = -9; p.left_shift = 20;
        p.a_multiplier = 1073741824; p.a_shift = 0;
        p.b_multiplier = 1288490189; p.b_shift = -1;
        p.out_multiplier = 1717986918; p.out_shift = -19;
        p.out_offset = 2; p.act_min = -128; p.act_max = 127;
        ew_config(0, p);
        const int n = 256;
        for (int i = 0; i < 2 * n; ++i) X[i] = rnd8();
        ew_run<0>(X, X + n, O, n);
        int bad = 0;
        for (int i = 0; i < n; ++i)
        {
            const int32_t a = (X[i] + p.a_offset) * (1 << p.left_shift);
            const int32_t b = (X[n + i] + p.b_offset) * (1 << p.left_shift);
            const int32_t s = mbqm(a, p.a_multiplier, p.a_shift) + mbqm(b, p.b_multiplier, p.b_shift);
            int32_t v = mbqm(s, p.out_multiplier, p.out_shift) + p.out_offset;
            v = v < -128 ? -128 : v > 127 ? 127 : v;
            if (O[i] != v)
            {
                if (bad < 4) printf("  ew i=%d got=%d want=%d\n", i, O[i], (int)v);
                ++bad;
            }
        }
        printf("[%s] ew add n=%d mismatches=%d\n", bad ? "FAIL" : "PASS", n, bad);
        return bad;
    }

    // W = identity, multiplier 2^30 with shift 1 gives out[t][n] = X[t][n] + x_offset.
    void probe(const char* name, int T, int K, int xs, bool line_clean, int fill)
    {
        for (int i = 0; i < T * xs; ++i) X[i] = fill ? static_cast<int8_t>(fill) : static_cast<int8_t>((i * 7) & 0x3F);
        memset(W, 0, sizeof(W));
        for (int n = 0; n < K; ++n) W[n * K + n] = 1;
        memset(O, 0x5A, sizeof(O));
        if (line_clean)
            for (uintptr_t a = reinterpret_cast<uintptr_t>(X); a < reinterpret_cast<uintptr_t>(X) + sizeof(X) + sizeof(W); a += 32)
                cbo_clean(reinterpret_cast<const void*>(a));
        NpuGemm g{};
        g.x = X; g.x_stride = xs; g.w = W; g.w_stride = K; g.out = O; g.out_stride = K;
        g.T = T; g.K = K; g.N = K; g.multiplier = 1 << 30; g.shift = 1;
        g.act_min = -128; g.act_max = 127;
        npu_gemm(g);
        int bad = 0;
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < K; ++n)
                if (O[t * K + n] != X[t * xs + n]) ++bad;
        printf("[%s] probe %s T=%d K=%d xs=%d clean=%d mismatches=%d\n", bad ? "FAIL" : "PASS", name, T, K, xs, line_clean, bad);
        if (bad)
            for (int t = 0; t < (T < 3 ? T : 3); ++t)
            {
                printf("   t=%d got:", t);
                for (int n = 0; n < (K < 16 ? K : 16); ++n) printf(" %d", O[t * K + n]);
                printf("\n   t=%d want:", t);
                for (int n = 0; n < (K < 16 ? K : 16); ++n) printf(" %d", X[t * xs + n]);
                printf("\n");
            }
    }

    // Cycle costs of the NPU paths that the kernels use per element.
    void bench()
    {
        alignas(32) static int8_t a[512], b[512], o[512];
        uint32_t t0 = perf_get_mcycle();
        for (int i = 0; i < 256; ++i) npu_op<0x50>(0, 0);
        const uint32_t status = perf_get_mcycle() - t0;
        t0 = perf_get_mcycle();
        for (int i = 0; i < 4; ++i) ew_run<0>(a, b, o, 512);
        const uint32_t ew = perf_get_mcycle() - t0;
        t0 = perf_get_mcycle();
        for (int i = 0; i < 4; ++i) memcpy(o, a, 512);
        const uint32_t copy = perf_get_mcycle() - t0;
        t0 = perf_get_mcycle();
        npu_cache_clean();
        const uint32_t clean = perf_get_mcycle() - t0;
        alignas(32) static int8_t big[65536];
        t0 = perf_get_mcycle();
        npu_cache_invalidate(big, sizeof(big));
        const uint32_t inval = perf_get_mcycle() - t0;
        printf("bench: invalidate 64KB %u cyc\n", (unsigned)inval);
        printf("bench: status op %u cyc, ew %u cyc/word (push+pop), memcpy %u cyc/word, fence.i %u cyc\n",
               (unsigned)(status / 256), (unsigned)(ew / 512), (unsigned)(copy / 512), (unsigned)clean);
    }

    int copy_case(int piece)
    {
        // Transpose-like gather: 125 rows of 64 bytes, 512 apart, into a dense block.
        static int8_t* src = nullptr;
        static int8_t* dst = nullptr;
        alignas(32) static int8_t src_buf[125 * 512 + 64];
        alignas(32) static int8_t dst_buf[125 * 64 + 64];
        src = src_buf + 3;   // unaligned source on purpose
        dst = dst_buf;
        for (int i = 0; i < 125 * 512; ++i) src[i] = rnd8();
        memset(dst_buf, 0x5A, sizeof(dst_buf));
        const uint32_t t0 = perf_get_mcycle();
        const bool ok = npu_copy_rows(src + 64, 512, dst, 64, 125, 64, piece);
        const uint32_t cycles = perf_get_mcycle() - t0;
        int bad = 0;
        for (int r = 0; r < 125; ++r)
            for (int k = 0; k < 64; ++k) bad += dst[r * 64 + k] != src[64 + r * 512 + k];
        for (int i = 125 * 64; i < static_cast<int>(sizeof(dst_buf)); ++i) bad += dst_buf[i] != 0x5A;
        printf("[%s] copy piece=%d 125x64: ok=%d mismatches=%d cycles=%u\n", bad || !ok ? "FAIL" : "PASS",
               piece, ok, bad, (unsigned)cycles);
        return bad + !ok;
    }
} // namespace

void npu_selftest()
{
    printf("NPU status 0x%x\n", static_cast<unsigned>(npu_op<0x50>(0, 0)));
    probe("k4", 2, 4, 4, false, 0);
    probe("k8", 3, 8, 8, false, 0);
    probe("k8_fill1", 3, 8, 8, false, 1);
    probe("k8_lineclean", 3, 8, 8, true, 0);
    probe("k16", 9, 16, 16, false, 0);
    probe("k16_stride19", 9, 16, 19, false, 0);
    int fails = 0;
    fails += gemm_case("small", 3, 8, 5, false, false);
    fails += gemm_case("small", 3, 8, 5, false, false);
    fails += gemm_case("rowmajor", 37, 69, 45, false, true);
    fails += gemm_case("kmajor", 29, 70, 44, true, false);
    fails += gemm_case("tiny", 1, 1, 1, false, true);
    fails += ew_case();
    fails += copy_case(16);
    fails += copy_case(32);
    fails += copy_case(64);
    bench();
    printf("NPU selftest %s\n", fails ? "FAIL" : "PASS");
}
