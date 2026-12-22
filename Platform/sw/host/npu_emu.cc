// Host-side functional model of NPU.v at the CFU instruction level (funct3 = 4),
// used by the x86 test build (Makefile.host). It replaces app/software_cfu.cc so
// the real driver (project/npu_gemm.cc) and kernels run unchanged. Arithmetic
// follows hw/sim/gen.py, which the RTL regression checks bit for bit.
// Addresses are 32-bit: the host binary is linked without PIE so static data
// (arena, model, buffers) sits below 4 GB.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <deque>
#include <vector>

#include "software_cfu.h"

namespace
{
    int64_t g_ops[8];
    uint64_t g_npu_cycles;   // rough busy estimate (loads at 4 B/cycle, MACs at 512/cycle)

    inline int8_t* P(uint32_t a)
    {
        if (a == 0)
        {
            fprintf(stderr, "npu_emu: null address\n");
            abort();
        }
        return reinterpret_cast<int8_t*>(static_cast<uintptr_t>(a));
    }
    inline int32_t wrap32(int64_t x) { return static_cast<int32_t>(static_cast<uint32_t>(x)); }
    int32_t srdhm(int32_t a, int32_t b)
    {
        if (a == INT32_MIN && b == INT32_MIN) return INT32_MAX;
        const int64_t ab = static_cast<int64_t>(a) * b;
        const int64_t nudge = ab >= 0 ? (1LL << 30) : 1 - (1LL << 30);
        const int64_t x = ab + nudge;
        const int64_t q = x >= 0 ? x / (1LL << 31) : -((-x) / (1LL << 31));
        return wrap32(q);
    }
    int32_t rdbp(int32_t x, int e)
    {
        if (e == 0) return x;
        const int32_t mask = static_cast<int32_t>((1LL << e) - 1);
        const int32_t rem = x & mask;
        const int32_t thr = (mask >> 1) + (x < 0 ? 1 : 0);
        return (x >> e) + (rem > thr ? 1 : 0);
    }
    int32_t mbqm(int32_t x, int32_t m, int shift)
    {
        const int ls = std::max(shift, 0), rs = std::max(-shift, 0);
        return rdbp(srdhm(wrap32(static_cast<int64_t>(x) << ls), m), rs);
    }
    int32_t sext(uint32_t v, int bits)
    {
        const uint32_t m = 1u << (bits - 1);
        v &= (bits == 32) ? 0xFFFFFFFFu : ((1u << bits) - 1);
        return static_cast<int32_t>((v ^ m) - m);
    }

    // ---- GEMM ----
    uint32_t cfg[16];
    struct WBuf
    {
        uint32_t w, bias;
        bool kmajor;
        bool full;            // gathered rows kept at their own k
        bool fetched[2048];   // the rows a full load fetched
    } wbuf[2];
    int8_t xbuf[128 * 2048];
    int x_rows;
    int x_K = -1;   // row length the X buffer holds (LOAD_X K, or 4 * words of a forwarding row job)

    // k-skip state (CFG 15)
    bool sk_rec, sk_apply, sk_gs;
    bool x_from_load;   // the X buffer was written by a LOAD_X (group-skip bitmap valid)
    bool sk_ffx, sk_full;
    // small X buffer: rows a forwarding row job left there
    int8_t xsmall[128 * 512];
    int xs_rows;
    int xs_K = -1;
    // group-skip bitmap, one bit per (group of 16 rows, k), written by LOAD_X and ffx RUNs
    bool gsbm[8][2048];
    // the X buffer was written by ffx RUNs: which 16-column blocks, and their zero point
    bool x_from_ffx;
    bool ffx_blk[128];
    int ffx_zp;

    // Row 0 of a group writes the bit, the other rows only set it.
    void gs_write(int t, int k, bool nonzero)
    {
        if ((t & 15) == 0 || nonzero) gsbm[t >> 4][k] = nonzero;
    }

    // ffn1 of an ffx RUN is not written. Its bytes are filled with a pattern, and
    // a later NPU read that still finds the pattern there aborts.
    struct Range
    {
        uint32_t lo, hi;
    };
    std::vector<Range> stale;
    inline uint8_t poison(uint32_t a) { return static_cast<uint8_t>((a * 131u) ^ (a >> 8) ^ 0x5B); }
    void check_read(uint32_t a, uint32_t n)
    {
        for (const Range& r : stale)
        {
            const uint32_t lo = std::max(a, r.lo), hi = std::min(a + n, r.hi);
            int same = 0;
            for (uint32_t p = lo; p < hi; ++p)
            {
                same = static_cast<uint8_t>(*P(p)) == poison(p) ? same + 1 : 0;
                if (same == 8) { fprintf(stderr, "npu_emu: DDR read of a stale ffx output at 0x%x\n", p); abort(); }
            }
        }
    }
    int sk_kfull, sk_blk;
    bool kmask[2048];
    int kmask_count;
    int kept_index[2048];   // packed k' -> original k

    void kskip_cfg(uint32_t v)
    {
        sk_rec = v & 1;
        if (v & 2)
        {
            std::fill_n(kmask, 2048, false);
            kmask_count = 0;
        }
        sk_apply = (v & 4) != 0;
        sk_gs = (v & 8) != 0;
        sk_ffx = (v & 16) != 0;
        sk_full = (v & 32) != 0;
        sk_kfull = (v >> 16) & 0xFFF;
        sk_blk = 0;
    }

    // Packed column list for the current apply; checks K' against the mask.
    void kskip_index(int K)
    {
        int n = 0;
        for (int k = 0; k < sk_kfull; ++k)
            if (kmask[k]) kept_index[n++] = k;
        if (n != K) { fprintf(stderr, "npu_emu: k-skip K=%d but %d columns kept\n", K, n); abort(); }
    }

    void lx(uint32_t a, uint32_t b)
    {
        const int rows = (b >> 16) & 0xFF, stride = b & 0xFFFF, K = cfg[0] & 0xFFF;
        if (rows > 128 || K > 2048 || (rows + 15) / 16 * ((K + 3) / 4) > 4096)
        {
            fprintf(stderr, "npu_emu: LX rows=%d K=%d exceeds the X buffer\n", rows, K);
            abort();
        }
        if (sk_apply)
        {
            if ((a & 3) || (stride & 3)) { fprintf(stderr, "npu_emu: k-skip X rows not word-aligned\n"); abort(); }
            kskip_index(K);
            for (int r = 0; r < rows; ++r)
            {
                check_read(a + r * stride, sk_kfull);
                for (int k = 0; k < K; ++k) xbuf[r * K + k] = P(a + r * stride)[kept_index[k]];
            }
        }
        else
        {
            for (int r = 0; r < rows; ++r)
            {
                check_read(a + r * stride, K);
                memcpy(xbuf + r * K, P(a + r * stride), K);
            }
        }
        const int32_t xo = sext(cfg[4], 10);   // as configured at the load
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < K; ++k) gs_write(r, k, xbuf[r * K + k] + xo != 0);
        x_from_ffx = false;
        x_rows = rows;
        x_K = K;
        x_from_load = true;
        g_npu_cycles += static_cast<uint64_t>(rows) * (((sk_apply ? sk_kfull : K) + 3) / 4);
    }

    void run(int buf, uint32_t out, int cols)
    {
        const int K = cfg[0] & 0xFFF, T = cfg[1] & 0xFF, ws = cfg[2] & 0xFFFF, os = cfg[3] & 0xFFFF;
        const int32_t xo = sext(cfg[4], 10), wo = sext(cfg[5], 10), mult = static_cast<int32_t>(cfg[6]);
        const int shift = sext(cfg[7], 8);
        const int32_t zp = static_cast<int32_t>(cfg[8]), amin = static_cast<int32_t>(cfg[9]),
                      amax = static_cast<int32_t>(cfg[10]);
        const WBuf& wb = wbuf[buf];
        // X: the small buffer (ffx) or the big one
        const int8_t* xb = xbuf;
        if (sk_ffx)
        {
            if (T > xs_rows || K != xs_K)
            {
                fprintf(stderr, "npu_emu: ffx RUN T=%d K=%d, small X buffer holds %d rows of %d\n", T, K, xs_rows, xs_K);
                abort();
            }
            if (cols != 16 || T > 128) { fprintf(stderr, "npu_emu: ffx RUN cols=%d T=%d\n", cols, T); abort(); }
            xb = xsmall;
        }
        else
        {
            if (T > x_rows) { fprintf(stderr, "npu_emu: RUN T=%d > X rows %d\n", T, x_rows); abort(); }
            if (K != x_K) { fprintf(stderr, "npu_emu: RUN K=%d but the X buffer holds rows of %d\n", K, x_K); abort(); }
            if (x_from_ffx)
            {
                for (int i = 0; i < 128; ++i)
                    if (!ffx_blk[i]) { fprintf(stderr, "npu_emu: RUN on ffx rows, block %d never written\n", i); abort(); }
                if (sk_gs && -xo != ffx_zp) { fprintf(stderr, "npu_emu: group skip with x_off %d, ffx zp %d\n", xo, ffx_zp); abort(); }
            }
        }
        const bool skip_groups = sk_gs && !sk_ffx;
        if (sk_full && sk_apply)
        {
            if (!wb.full) { fprintf(stderr, "npu_emu: RUN in full mode without a full W load\n"); abort(); }
            if (K != sk_kfull) { fprintf(stderr, "npu_emu: full mode with K=%d, kfull=%d\n", K, sk_kfull); abort(); }
        }
        else if (sk_apply)
        {
            if ((wb.w & 3) || (ws & 3)) { fprintf(stderr, "npu_emu: k-skip W must be aligned\n"); abort(); }
            kskip_index(K);
        }
        if (skip_groups && !x_from_load && !x_from_ffx)
        {
            fprintf(stderr, "npu_emu: group skip without a LOAD_X\n");
            abort();
        }
        const bool full = sk_full && sk_apply;
        // The k each group runs over: all of them, or with group skip the ones
        // whose bitmap bit is set, plus 4 * (k4 - 1) if the last word has none.
        // MAC cycles: two k per cycle within a word of four; the group-skip scan
        // reads eight k per cycle; the drain takes eight cycles per row.
        std::vector<int> ks[8];
        uint64_t mac = 0;
        for (int g0 = 0; g0 < T; g0 += 16)
        {
            std::vector<int>& S = ks[g0 >> 4];
            int n = (K + 1) / 2;
            if (skip_groups)
            {
                n = 0;
                for (int k0 = 0; k0 < K; k0 += 4)
                {
                    int bits = 0;
                    for (int k = k0; k < std::min(K, k0 + 4); ++k)
                        if (gsbm[g0 >> 4][k]) { S.push_back(k); ++bits; }
                    if (bits == 0 && k0 + 4 >= K) { S.push_back(k0); bits = 1; }
                    n += (bits + 1) / 2;
                }
                n = std::max(n, (K + 7) / 8) + 4;
            }
            else
            {
                for (int k = 0; k < K; ++k) S.push_back(k);
            }
            mac += static_cast<uint64_t>(std::max(n, 8 * std::min(16, T - g0)));
        }
        const int blk = sk_blk++;
        if ((sk_rec || sk_ffx) && blk >= 128) { fprintf(stderr, "npu_emu: recording past 128 RUNs\n"); abort(); }
        if (sk_ffx)
        {
            if (blk == 0)
            {
                std::fill_n(ffx_blk, 128, false);
                ffx_zp = zp;
                x_rows = T;
            }
            if (T != x_rows || zp != ffx_zp) { fprintf(stderr, "npu_emu: ffx RUNs differ in T or zp\n"); abort(); }
            ffx_blk[blk] = true;
            x_K = 2048;
            x_from_ffx = true;
            x_from_load = false;
            const uint32_t end = out + (T - 1) * os + 16;
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < 16; ++c)
                {
                    const uint32_t p = out + t * os + c;
                    *P(p) = static_cast<int8_t>(poison(p));
                }
            bool known = false;
            for (const Range& r : stale) known = known || (r.lo == out && r.hi == end);
            if (!known) stale.push_back({out, end});
        }
        for (int c = 0; c < cols; ++c)
        {
            const int32_t bias = wb.bias ? reinterpret_cast<const int32_t*>(P(wb.bias))[c] : 0;
            // the W buffer's column c by buffer index; rows a full load did not
            // fetch hold garbage
            static int8_t wv[2048];
            for (int k = 0; k < K; ++k)
            {
                if (full && !wb.fetched[k])
                {
                    wv[k] = static_cast<int8_t>(k * 37 + c * 11 + 93);
                    continue;
                }
                const int kk = sk_apply && !full ? kept_index[k] : k;
                wv[k] = wb.kmajor ? P(wb.w)[kk * ws + c] : P(wb.w)[c * ws + kk];
            }
            for (int t = 0; t < T; ++t)
            {
                int32_t acc = bias;
                const int8_t* x = xb + t * K;
                for (int k : ks[t >> 4]) acc += (x[k] + xo) * (wv[k] + wo);
                int32_t o = mbqm(acc, mult, shift) + zp;
                o = std::min(std::max(o, amin), amax);
                const bool nonzero = static_cast<int8_t>(o) != static_cast<int8_t>(zp);
                if (sk_ffx)
                {
                    xbuf[t * 2048 + 16 * blk + c] = static_cast<int8_t>(o);
                    gs_write(t, 16 * blk + c, nonzero);
                }
                else
                {
                    P(out)[t * os + c] = static_cast<int8_t>(o);
                }
                if (sk_rec && nonzero && !kmask[16 * blk + c])
                {
                    kmask[16 * blk + c] = true;
                    ++kmask_count;
                }
            }
        }
        // W load (board: about 5 cycles per AXI burst plus 1 per beat). k-major
        // rows of 16 bytes: one burst per row, or with stride 16 (W stored per
        // block) one per run of rows, a single dropped row between kept ones
        // fetched too, at most 64 rows.
        uint64_t load;
        if (wb.kmajor && ws == 16)
        {
            int bursts = 0, rows = 0, n = 0, prev = -9;
            const int count = full ? 2048 : K;
            for (int i = 0; i < count; ++i)
            {
                if (full && !wb.fetched[i]) continue;
                const int k = sk_apply && !full ? kept_index[i] : i;
                const int step = k - prev;
                prev = k;
                if ((step == 1 || step == 2) && n + step <= 64) { n += step; rows += step; }
                else { ++bursts; n = 1; ++rows; }
            }
            load = 5ull * bursts + 4ull * rows;
        }
        else if (wb.kmajor)
            load = 9ull * K;
        else
            load = 16ull * (sk_apply ? sk_kfull : K) / 4 + 80;
        g_npu_cycles += std::max(load, mac);
    }

    // ---- EW ----
    struct Slot
    {
        int32_t f[14];   // oa ob l1 m1 r1 m2 r2 lo mo ro zo mn mx mode
    } slots[8];
    int8_t ew(int s, int8_t a, int8_t b)
    {
        const int32_t* f = slots[s].f;
        const int32_t a2 = a + f[0], b2 = b + f[1];
        const int mode = f[13] & 3;
        int32_t raw;
        if (mode == 0)
            raw = a2 * b2;
        else
        {
            const int32_t qa = mbqm(wrap32(static_cast<int64_t>(a2) << f[2]), f[3], -f[4]);
            const int32_t qb = mbqm(wrap32(static_cast<int64_t>(b2) << f[2]), f[5], -f[6]);
            raw = mode == 1 ? qa + qb : qa - qb;
            if (mode == 3) raw = wrap32(static_cast<int64_t>(raw) * raw);
        }
        int32_t o = mbqm(wrap32(static_cast<int64_t>(raw) << f[7]), f[8], -f[9]) + f[10];
        return static_cast<int8_t>(std::min(std::max(o, f[11]), f[12]));
    }
    uint32_t ew_word(int s, uint32_t a, uint32_t b)
    {
        uint32_t r = 0;
        for (int i = 0; i < 4; ++i)
            r |= static_cast<uint32_t>(static_cast<uint8_t>(ew(s, static_cast<int8_t>(a >> (8 * i)),
                                                               static_cast<int8_t>(b >> (8 * i)))))
                 << (8 * i);
        return r;
    }
    std::deque<uint32_t> ew_fifo;

    // ---- row unit tables ----
    int32_t mean_thr[256], var_thr[256], inv_lut[256];
    uint8_t col_class[128];
    uint32_t gamma_w[128], beta_w[128];
    int8_t pre_tab[1024];
    uint32_t a_off[128];
    int32_t exp0[256], accum[256];
    uint32_t err_flags;

    // ---- fast LayerNorm path (tables 10 and 11), modelled with the hardware's formulas ----
    uint32_t lf[16], lf_sb[128];
    uint32_t lf_written;       // table 10 entries written so far
    uint64_t lf_sb_written[2];
    bool lf_stale;             // EW slots 0..5 changed since entry 15 was written

    void table(int sel, int idx, uint32_t v)
    {
        switch (sel)
        {
        case 0: mean_thr[idx & 255] = sext(v, 18); break;
        case 1: var_thr[idx & 255] = sext(v, 18); break;
        case 2: inv_lut[idx & 255] = static_cast<int32_t>(v & 0x1FF); break;
        case 3: col_class[idx & 127] = v & 3; break;
        case 4: gamma_w[idx & 127] = v; break;
        case 5: beta_w[idx & 127] = v; break;
        case 6: pre_tab[idx & 1023] = static_cast<int8_t>(v); break;
        case 9: a_off[idx & 127] = v & 0xFFFFFF; break;
        case 7: exp0[idx & 255] = static_cast<int32_t>(v); break;
        case 8: accum[idx & 255] = static_cast<int32_t>(v); break;
        case 10:
            lf[idx & 15] = v;
            lf_written |= 1u << (idx & 15);
            if ((idx & 15) == 15) lf_stale = false;
            break;
        case 11:
            lf_sb[idx & 127] = v;
            lf_sb_written[(idx >> 6) & 1] |= 1ull << (idx & 63);
            break;
        default: fprintf(stderr, "npu_emu: table %d\n", sel); abort();
        }
    }
    int search(const int32_t* thr, int32_t sum)
    {
        int lo = 0;
        for (int bit = 7; bit >= 0; --bit)
        {
            const int cand = lo | (1 << bit);
            if (thr[cand] <= sum) lo = cand;
        }
        return lo - 128;
    }
    int64_t lf_c(int lo_entry) { return sext(lf[lo_entry + 1], 16) * (1LL << 32) + lf[lo_entry]; }
    // unit M, register set k (0: MUL(mean, gain), 1: MUL(x, gain))
    int8_t m_mul(int k, int8_t a, int8_t b)
    {
        const int32_t p = (a + sext(lf[8 + k], 10)) * (b + sext(lf[8 + k] >> 16, 10));
        uint64_t c = static_cast<uint64_t>(lf_c(2 + 2 * k)) & 0xFFFFFFFFFFFFull;
        if (p < 0) c = (c & ~(0xFFFFull << 24)) | (static_cast<uint64_t>(lf[6 + k] & 0xFFFF) << 24);
        const int64_t cs = static_cast<int64_t>(c << 16) >> 16;
        const int64_t sum = static_cast<int64_t>(p) * (lf[k] & 0xFFFFFF) + cs;
        const int64_t u = sum >> (27 + ((lf[10] >> (4 * k)) & 15));
        return static_cast<int8_t>(std::min<int64_t>(127, std::max<int64_t>(-128, u)));
    }
    // one Q lane: the squared difference of x against the scaled mean
    int8_t q_square(int8_t x, int8_t mean)
    {
        const int i = static_cast<uint8_t>(mean) ^ 0x80;
        const int32_t sb = sext(lf_sb[i >> 1] >> (16 * (i & 1)), 16);
        const int64_t d = (x + sext(lf[14], 10)) * 64 - sb;
        if (d * d >= (1LL << 30)) { fprintf(stderr, "npu_emu: Q lane d^2 = %lld overflows\n", static_cast<long long>(d * d)); abort(); }
        const int64_t c = lf_c(12);
        if (c < 0) { fprintf(stderr, "npu_emu: Q lane C is negative\n"); abort(); }
        const int64_t p1 = ((d * d) & 0x1FFFF) * (lf[11] & 0xFFFFFF) + c;
        const int64_t p2 = ((d * d) >> 17) * (lf[11] & 0xFFFFFF) + (p1 >> 17);
        const uint32_t u = static_cast<uint32_t>((p2 >> 23) & 0xFFFF) >> ((lf[14] >> 16) & 7);
        return static_cast<int8_t>(static_cast<int>(std::min(u, 255u)) - 128);
    }
    inline int8_t byte_of(const uint32_t* w, int i) { return static_cast<int8_t>(w[i >> 2] >> (8 * (i & 3))); }

    int32_t sat_shl(int32_t x, int e)
    {
        const int64_t th = (1LL << (31 - e)) - 1;
        if (x > th) return INT32_MAX;
        if (x < -th) return INT32_MIN;
        return static_cast<int32_t>(static_cast<int64_t>(x) << e);
    }
    void get_reciprocal(int32_t x, int32_t* scale, int* nbu)
    {
        int clz = 0;
        while (clz < 32 && !((static_cast<uint32_t>(x) << clz) & 0x80000000u)) ++clz;
        *nbu = 12 - clz;
        const int32_t ssmo = wrap32((static_cast<int64_t>(x) << clz) - (1LL << 31));
        const int64_t sm = static_cast<int64_t>(ssmo) + 0x7FFFFFFF;
        const int32_t hd = static_cast<int32_t>(sm >= 0 ? (sm + 1) / 2 : -((-sm + 1) / 2));
        int32_t xx = wrap32(1515870810LL + srdhm(hd, -1010580540));
        for (int i = 0; i < 3; ++i)
        {
            const int32_t hdx = srdhm(hd, xx);
            const int32_t om = wrap32((1LL << 29) - hdx);
            xx = wrap32(static_cast<int64_t>(xx) + sat_shl(srdhm(xx, om), 2));
        }
        *scale = sat_shl(xx, 1);
    }

    void row_job(int job, uint32_t a, uint32_t b)
    {
        const uint32_t o = cfg[11];
        const int as = cfg[12] & 0xFFFF, bs = cfg[12] >> 16, os = cfg[13] & 0xFFFF;
        const int rows = cfg[14] & 0xFF, words = (cfg[14] >> 8) & 0xFF, slot = (cfg[14] >> 16) & 7;
        const bool fwd = (cfg[14] >> 19) & 1;
        const bool small = (cfg[14] >> 20) & 1;
        if (fwd && (job == 2 || rows > 128 || words > 128))
        {
            fprintf(stderr, "npu_emu: X forwarding with job %d rows %d words %d\n", job, rows, words);
            abort();
        }
        ++g_ops[job];
        static const char* const kOff[4] = {"NPU_EMU_NO_EW", "NPU_EMU_NO_LN", "NPU_EMU_NO_SMX", "NPU_EMU_NO_LN"};
        if (getenv(kOff[job]))
        {
            err_flags |= (job == 1 || job == 3) ? 4 : 1;
            return;
        }
        const bool fast = (job == 1 || job == 3) && (lf[15] & 1);
        const bool sq_half = fast && words >= 2 && !(words & 1);
        if (fast && (lf_stale || (lf_written & 0xFFFF) != 0xFFFF || lf_sb_written[0] != ~0ull ||
                     lf_sb_written[1] != ~0ull))
        {
            fprintf(stderr, "npu_emu: fast LayerNorm with constants missing or older than the EW slots\n");
            abort();
        }
        if (fast) ++g_ops[5];
        for (int r = 0; r < rows; ++r)
        {
            const uint32_t n_in = job == 2 ? words : 4 * words;
            check_read(as == 0xFFFF ? a + a_off[r & 127] : a + r * as, n_in);
            if (job == 0 || job == 3) check_read(b + r * bs, n_in);
            int8_t* out = P(o + r * os);
            if (job == 0)
            {
                const int8_t* pa = P(a + r * as);
                const int8_t* pb = P(b + r * bs);
                for (int i = 0; i < 4 * words; ++i) out[i] = ew(slot, pa[i], pb[i]);
                g_npu_cycles += 2 * words;
            }
            else if (job == 1 || job == 3)
            {
                // job 3: LayerNorm of the ADD (slot) of an A row and a B row
                int8_t added[512];
                if (as == 0xFFFF && r >= 128) { fprintf(stderr, "npu_emu: gathered rows > 128\n"); abort(); }
                const int8_t* x = P(as == 0xFFFF ? a + a_off[r] : a + r * as);
                const int n = 4 * words;
                if (job == 3)
                {
                    const int8_t* pb = P(b + r * bs);
                    for (int i = 0; i < n; ++i) added[i] = ew(slot, x[i], pb[i]);
                    x = added;
                    g_npu_cycles += words;
                }
                int32_t sum = 0;
                for (int i = 0; i < n; ++i) sum += x[i];
                const int8_t mean = static_cast<int8_t>(search(mean_thr, sum));
                int32_t sq = 0;
                const int n_ew = sq_half ? n / 2 : n;
                for (int i = 0; i < n_ew; ++i) sq += ew(0, x[i], mean);
                for (int i = n_ew; i < n; ++i) sq += q_square(x[i], mean);
                const int var = search(var_thr, sq);
                const int32_t iv = inv_lut[var + 128];
                {
                    static int last_var = 1000, last_mean = 1000;
                    static long long n_rows, n_same_inv, n_same_both;
                    ++n_rows;
                    if (r > 0 && var == last_var) { ++n_same_inv; if (mean == last_mean) ++n_same_both; }
                    last_var = var;
                    last_mean = mean;
                    if (getenv("NPU_EMU_LNSTAT") && (n_rows % 2000) == 0)
                        fprintf(stderr, "ln rows %lld same inv %lld same mean+inv %lld\n", n_rows, n_same_inv, n_same_both);
                }
                if (!(iv & 0x100)) err_flags |= 4;
                const int8_t inv = static_cast<int8_t>(iv);
                for (int i = 0; i < n; ++i)
                {
                    const int8_t g = ew(1, inv, byte_of(gamma_w, i));
                    const int8_t mm = fast ? m_mul(0, mean, g) : ew(2, mean, g);
                    const int8_t off = ew(3, byte_of(beta_w, i), mm);
                    const int8_t mx = fast ? m_mul(1, x[i], g) : ew(4, x[i], g);
                    out[i] = ew(5, mx, off);
                }
                g_npu_cycles += fast ? 3 * words + (sq_half ? words / 2 : words) : 7 * words;
            }
            else
            {
                const int8_t* x = P(a + r * as);
                const int n = words;
                int v[128];
                int mx = -128;
                for (int i = 0; i < n; ++i)
                {
                    v[i] = pre_tab[col_class[i] * 256 + x[i] + 128];
                    mx = std::max(mx, v[i]);
                }
                if (slot & 1)
                {
                    ++g_ops[4];
                    // monotone mode: the hardware takes max over classes of pre[c][largest score]
                    int cm[4] = {-129, -129, -129, -129};
                    for (int i = 0; i < n; ++i) cm[col_class[i]] = std::max(cm[col_class[i]], static_cast<int>(x[i]));
                    int m2 = -128;
                    for (int c = 0; c < 4; ++c)
                        if (cm[c] >= -128) m2 = std::max(m2, static_cast<int>(pre_tab[c * 256 + cm[c] + 128]));
                    if (m2 != mx)
                    {
                        fprintf(stderr, "npu_emu: monotone softmax max %d != %d\n", m2, mx);
                        abort();
                    }
                }
                int32_t sum = 0;
                for (int i = 0; i < n; ++i) sum += accum[mx - v[i]];
                int32_t scale;
                int nbu;
                get_reciprocal(sum, &scale, &nbu);
                for (int i = 0; i < n; ++i)
                {
                    const int32_t q = rdbp(srdhm(scale, exp0[mx - v[i]]), nbu + 23) - 128;
                    out[i] = static_cast<int8_t>(std::min(std::max(q, -128), 127));
                }
                g_npu_cycles += 3 * n + 60;
            }
        }
        if (fwd && small)
        {
            for (int r = 0; r < rows; ++r) memcpy(xsmall + r * 4 * words, P(o + r * os), 4 * words);
            xs_rows = rows;
            xs_K = 4 * words;
        }
        else if (fwd)
        {
            x_from_ffx = false;
            // the output rows become the X operand of the next RUN (K = 4 * words)
            for (int r = 0; r < rows; ++r) memcpy(xbuf + r * 4 * words, P(o + r * os), 4 * words);
            x_rows = rows;
            x_K = 4 * words;
            x_from_load = false;
        }
    }

    // The rows a full LOAD_W fetches: the k-mask at the load.
    void lw(int buf, uint32_t a, uint32_t b, bool kmajor)
    {
        WBuf& w = wbuf[buf];
        w.w = a;
        w.bias = b;
        w.kmajor = kmajor;
        w.full = sk_full && sk_apply && kmajor;
        if (w.full)
        {
            if ((cfg[2] & 0xFFFF) != 16 || (a & 15)) { fprintf(stderr, "npu_emu: full W load needs merged bursts\n"); abort(); }
            std::copy_n(kmask, 2048, w.fetched);
        }
    }
} // namespace

extern "C" void npu_emu_report(void)
{
    fprintf(stderr, "npu_emu: monotone softmax rows %lld\n", static_cast<long long>(g_ops[4]));
    fprintf(stderr, "npu_emu: row jobs ew=%lld ln=%lld smx=%lld, est. NPU busy %llu cycles\n",
            static_cast<long long>(g_ops[0]), static_cast<long long>(g_ops[1]),
            static_cast<long long>(g_ops[2]), static_cast<unsigned long long>(g_npu_cycles));
    fprintf(stderr, "npu_emu: fast LayerNorm jobs %lld\n", static_cast<long long>(g_ops[5]));
}
extern "C" uint64_t npu_emu_cycles(void) { return g_npu_cycles; }

uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1, CfuWord rs2)
{
    if (funct3 != 4) return 0;
    const uint32_t a = static_cast<uint32_t>(rs1), b = static_cast<uint32_t>(rs2);
    switch (funct7 >> 4)
    {
    case 0:
        cfg[b & 15] = a;
        if ((b & 15) == 15) kskip_cfg(a);
        return 0;
    case 1:
        if (funct7 & 8)
            row_job(funct7 & 3, a, b);
        else
            lx(a, b);
        return 0;
    case 2:
        lw(funct7 & 1, a, b, (funct7 & 2) != 0);
        return 0;
    case 3: run(funct7 & 1, a, static_cast<int>(b & 31)); return 0;
    case 4:
    {
        const uint32_t e = err_flags;
        err_flags = 0;
        return e;
    }
    case 5: return (funct7 & 8) ? static_cast<uint32_t>(kmask_count) : 0x20;
    case 6:
        if (b & 0x80000000u)
            table((b >> 16) & 15, b & 1023, a);
        else
        {
            slots[(b >> 4) & 7].f[b & 15] = static_cast<int32_t>(a);
            if (((b >> 4) & 7) < 6) lf_stale = true;
        }
        return 0;
    case 7:
        if (funct7 & 8)
        {
            if (ew_fifo.empty()) { fprintf(stderr, "npu_emu: EW pop on empty FIFO\n"); abort(); }
            const uint32_t r = ew_fifo.front();
            ew_fifo.pop_front();
            return r;
        }
        ew_fifo.push_back(ew_word(funct7 & 7, a, b));
        return 0;
    }
    return 0;
}

uint32_t software_cfu(CfuWord rs1, CfuWord rs2, uint32_t func)
{
    (void)rs1;
    (void)rs2;
    (void)func;
    return 0;
}
extern "C" unsigned long long npu_emu_cycles_ull(void) { return g_npu_cycles; }
