// On-board NPU self-test: GEMM and row-unit results against a C reference.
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

    // blocked: W and the output per block of kNpuCols columns (w_block, out_block)
    int gemm_case(const char* name, int T, int K, int N, bool kmajor, bool bias, bool blocked = false)
    {
        const int blocks = (N + kNpuCols - 1) / kNpuCols;
        const int xs = K + 3, os = blocked ? kNpuCols : N + 5;
        const int ws = blocked ? kNpuCols : kmajor ? ((N + 3) & ~3) : K + 1;
        for (int i = 0; i < T * xs; ++i) X[i] = rnd8();
        for (int i = 0; i < (blocked ? blocks * K : kmajor ? K : N) * ws; ++i) W[i] = rnd8();
        for (int i = 0; i < N; ++i) B[i] = rnd(-20000, 20000);
        memset(O, 0x5A, sizeof(O));
        NpuGemm g{};
        g.x = X; g.x_stride = xs; g.w = W; g.w_stride = ws; g.w_kmajor = kmajor;
        g.bias = bias ? B : nullptr; g.out = O; g.out_stride = os;
        g.T = T; g.K = K; g.N = N;
        g.x_offset = 7; g.w_offset = 0;
        g.multiplier = 1518500250; g.shift = -9;
        g.out_offset = -3; g.act_min = -128; g.act_max = 127;
        if (blocked) { g.w_block = K * kNpuCols; g.out_block = T * kNpuCols; }
        const bool ok = npu_gemm(g);
        int bad = 0, stray = 0;
        const int cols = blocked ? blocks * kNpuCols : os;   // bytes of a row to check
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < cols; ++n)
            {
                const int j = n / kNpuCols, c = n % kNpuCols;
                const int8_t got = blocked ? O[(j * T + t) * kNpuCols + c] : O[t * os + n];
                if (n >= N) { stray += got != 0x5A; continue; }
                int32_t acc = bias ? B[n] : 0;
                for (int k = 0; k < K; ++k)
                {
                    const int32_t w = blocked ? W[(j * K + k) * kNpuCols + c] : kmajor ? W[k * ws + n] : W[n * ws + k];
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

    // Constants of unit L (npu_ew.v): the residual ADD
    // sat8((a * 2^23 + b * mb + C) >>> 23).
    void add_constants(int32_t mb, int64_t c)
    {
        npu_row_table(kRowLnConst, 24, static_cast<uint32_t>(mb) & 0x1FFFFFF);
        npu_row_table(kRowLnConst, 25, static_cast<uint32_t>(c));
        npu_row_table(kRowLnConst, 26, static_cast<uint32_t>(c >> 32) & 0xFF);
    }

    // ADD jobs, rows of odd and even word counts.
    int add_case()
    {
        const int32_t mb = -5033165;                        // about -0.6
        const int64_t c = (int64_t{37} << 23) + 4194304;    // about 37.5
        add_constants(mb, c);
        int bad = 0;
        bool ok = true;
        for (int words = 15; words <= 16; ++words)
        {
            const int rows = 9, n = 4 * words;
            for (int i = 0; i < 2 * rows * n; ++i) X[i] = rnd8();
            memset(O, 0x5A, sizeof(O));
            npu_cache_clean();
            ok = npu_row_add_issue(X, n, X + rows * n, n, O, n, rows, words) && npu_wait() && ok;
            npu_cache_invalidate(O, sizeof(O));
            for (int i = 0; i < rows * n; ++i)
            {
                const int64_t z = X[i] * (int64_t{1} << 23) + X[rows * n + i] * static_cast<int64_t>(mb) + c;
                int64_t v = z >> 23;
                v = v < -128 ? -128 : v > 127 ? 127 : v;
                if (O[i] != v)
                {
                    if (bad < 4) printf("  add i=%d got=%d want=%d\n", i, O[i], (int)v);
                    ++bad;
                }
            }
            bad += O[rows * n] != 0x5A;
        }
        printf("[%s] add rows: ok=%d mismatches=%d\n", bad || !ok ? "FAIL" : "PASS", ok, bad);
        return bad + !ok;
    }

    // An ADD+LN job with constants that make the steps simple integer ones, so
    // that the C reference is short (table formats: npu_ew.v):
    //   x = sat8(a + b), mean = floor(sum x / n), var = floor(sum q(x) / n),
    //   q(x) = min(255, 4 |x - mean|) - 128, inv = (var + 128) / 4,
    //   g = sat8(inv * gamma >> 4),
    //   out = sat8(sat8(x * g >> 4) + sat8(beta - sat8(mean * g >> 4)))
    int sat8(int v) { return v < -128 ? -128 : v > 127 ? 127 : v; }

    int addln_case()
    {
        add_constants(1 << 23, 0);
        for (int i = 0; i < 24; ++i)
        {
            uint32_t v = 0;                                           // M: C, offsets and shifts 0
            if (i < 3) v = 1 << 23;                                   // M: m, so M = a * b >> 4
            if (i == 16 || i == 20 || i == 21) v = 1 << 23;           // A: SUB ma, ADD ma and mb
            if (i == 17) v = static_cast<uint32_t>(-(1 << 23)) & 0x1FFFFFF;   // A: SUB mb
            npu_row_table(kRowLnConst, i, v);
        }
        for (int i = 0; i < 128; ++i)
        {
            const int mean = 2 * i - 128;
            npu_row_table(kRowLnOffs, i,
                          (static_cast<uint32_t>(-64 * mean) & 0xFFFF) | (static_cast<uint32_t>(-64 * (mean + 1)) << 16));
        }
        alignas(32) static int8_t gamma[64], beta[64];
        for (int i = 0; i < 64; ++i) gamma[i] = rnd8();
        for (int i = 0; i < 64; ++i) beta[i] = rnd8();
        for (int i = 0; i < 16; ++i)
        {
            npu_row_table(kRowGamma, i, reinterpret_cast<const uint32_t*>(gamma)[i]);
            npu_row_table(kRowBeta, i, reinterpret_cast<const uint32_t*>(beta)[i]);
        }
        for (int i = 0; i < 512; ++i)
        {
            const uint32_t lo = 2 * i < 255 ? 2 * i : 255, hi = 2 * i + 1 < 255 ? 2 * i + 1 : 255;
            npu_row_table(kRowLnSqd, i, (lo << 4) | (hi << 20));
        }
        int bad = 0;
        bool ok = true;
        for (int words = 15; words <= 16; ++words)
        {
            const int rows = 7, n = 4 * words;
            for (int i = 0; i < 256; ++i)
            {
                // the searches give v from a sum of n * v on
                npu_row_table(kRowMeanThr, i, static_cast<uint32_t>((i - 128) * n) & 0x3FFFF);
                npu_row_table(kRowVarThr, i, static_cast<uint32_t>((i - 128) * n) & 0x3FFFF);
                npu_row_table(kRowInv, i, 0x100 | (i >> 2));
            }
            for (int i = 0; i < 2 * rows * n; ++i) X[i] = static_cast<int8_t>(rnd(-90, 90));
            memset(O, 0x5A, sizeof(O));
            npu_cache_clean();
            ok = npu_row_add_ln_issue(X, n, X + rows * n, n, O, n, rows, words) && npu_wait_flags() == 0 && ok;
            npu_cache_invalidate(O, sizeof(O));
            for (int r = 0; r < rows; ++r)
            {
                int x[64], sum = 0, sq = 0;
                for (int k = 0; k < n; ++k) sum += x[k] = sat8(X[r * n + k] + X[(rows + r) * n + k]);
                const int mean = sat8((sum + 128 * n) / n - 128);
                for (int k = 0; k < n; ++k)
                {
                    const int d = 4 * (x[k] > mean ? x[k] - mean : mean - x[k]);
                    sq += (d < 255 ? d : 255) - 128;
                }
                const int inv = (sat8((sq + 128 * n) / n - 128) + 128) >> 2;
                for (int k = 0; k < n; ++k)
                {
                    const int g = sat8((inv * gamma[k]) >> 4);
                    const int want = sat8(sat8((x[k] * g) >> 4) + sat8(beta[k] - sat8((mean * g) >> 4)));
                    if (O[r * n + k] != want)
                    {
                        if (bad < 4) printf("  addln r=%d k=%d got=%d want=%d\n", r, k, O[r * n + k], want);
                        ++bad;
                    }
                }
            }
            bad += O[rows * n] != 0x5A;
        }
        printf("[%s] add+ln rows: ok=%d mismatches=%d\n", bad || !ok ? "FAIL" : "PASS", ok, bad);
        return bad + !ok;
    }

    // An FFN pair that stays on chip: a row job forwards X into the small X
    // buffer, GEMM A (K 32, N 2048) leaves its output in the big one, GEMM B
    // (K 2048) reads it with W rows kept at their own k.
    int ffx_case()
    {
        constexpr int T = 20, K1 = 32, N1 = 2048, N2 = 16;
        static_assert(N2 <= kNpuCols, "one column block");
        alignas(32) static int8_t in[T * K1], zeros[T * K1], ln[T * K1], w1[N1 * K1], w2[N1 * kNpuCols];
        alignas(32) static int8_t mid[T * N1], out[T * N2];
        alignas(32) static int32_t bias[N2];
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < K1; ++k)
            {
                // whole columns of a group at the zero point
                in[t * K1 + k] = (t / 16 + k) % 3 == 0 ? -128 : rnd8();
            }
        // column n of GEMM A's output is column n % K1 of X, or dead
        memset(w1, 0, sizeof(w1));
        for (int n = 0; n < N1; ++n)
            if (n % 5 == 0 || n > 2040) w1[n * K1 + n % K1] = 1;
        for (int i = 0; i < N1 * kNpuCols; ++i) w2[i] = rnd8();
        for (int i = 0; i < N2; ++i) bias[i] = rnd(-20000, 20000);
        if (!npu_ffx_supported()) return 0;
        add_constants(1 << 23, 0);   // in + zeros
        NpuGemm a{};
        a.x = ln; a.x_stride = K1; a.w = w1; a.w_stride = K1; a.out = mid; a.out_stride = N1;
        a.T = T; a.K = K1; a.N = N1; a.x_offset = 128; a.multiplier = 1 << 30; a.shift = 1;
        a.out_offset = -128; a.act_min = -128; a.act_max = 127;
        NpuGemm b{};
        b.x = mid; b.x_stride = N1; b.w = w2; b.w_stride = kNpuCols; b.w_kmajor = true; b.w_block = N1 * kNpuCols;
        b.bias = bias; b.out = out; b.out_stride = N2; b.T = T; b.K = N1; b.N = N2;
        b.x_offset = 128; b.w_offset = -3; b.multiplier = 1518500250; b.shift = -11;
        b.out_offset = 4; b.act_min = -128; b.act_max = 127;
        npu_cache_clean();
        bool ok = npu_row_add_issue(in, K1, zeros, K1, ln, K1, T, K1 / 4, true, true);
        npu_ffx_record();
        npu_gemm_issue(a, true);
        npu_ffx_apply(N1);
        npu_gemm_issue(b, true);
        npu_kskip_off();
        ok = npu_wait() && ok;
        npu_cache_invalidate(out, sizeof(out));
        npu_x_forget();
        int bad = 0;
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < N2; ++n)
            {
                int32_t acc = bias[n];
                for (int k = 0; k < N1; ++k)
                {
                    const int32_t y = k % 5 == 0 || k > 2040 ? in[t * K1 + k % K1] : -128;
                    acc += (y + b.x_offset) * (w2[k * kNpuCols + n] + b.w_offset);   // one block: [K][kNpuCols]
                }
                int32_t v = mbqm(acc, b.multiplier, b.shift) + b.out_offset;
                v = v < -128 ? -128 : v > 127 ? 127 : v;
                if (out[t * N2 + n] != v)
                {
                    if (bad < 4) printf("  ffx t=%d n=%d got=%d want=%d\n", t, n, out[t * N2 + n], (int)v);
                    ++bad;
                }
            }
        printf("[%s] ffx T=%d K=%d N=%d: ok=%d mismatches=%d\n", bad || !ok ? "FAIL" : "PASS", T, K1, N1, ok, bad);
        return bad + !ok;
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
        alignas(32) static int8_t a[512], o[512];
        uint32_t t0 = perf_get_mcycle();
        for (int i = 0; i < 256; ++i) npu_op<0x50>(0, 0);
        const uint32_t status = perf_get_mcycle() - t0;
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
        printf("bench: status op %u cyc, memcpy %u cyc/word, fence.i %u cyc\n",
               (unsigned)(status / 256), (unsigned)(copy / 512), (unsigned)clean);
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
    fails += gemm_case("blocked45", 29, 70, 45, true, true, true);
    fails += gemm_case("blocked24", 33, 66, 24, true, true, true);
    fails += gemm_case("tiny", 1, 1, 1, false, true);
    fails += add_case();
    fails += addln_case();
    fails += ffx_case();
    fails += copy_case(16);
    fails += copy_case(32);
    fails += copy_case(64);
    bench();
    printf("NPU selftest %s\n", fails ? "FAIL" : "PASS");
}
