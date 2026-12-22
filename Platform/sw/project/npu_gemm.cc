#include "npu_gemm.h"

#include <stdio.h>
#include <stdlib.h>

#include "cbo.h"

namespace
{
    constexpr uintptr_t kCacheLine = 32;
    constexpr int kXWordsPerBank = 4096;   // X buffer: groups of 16 tokens * ceil(K / 4) <= 4096
    constexpr int kMaxChunk = 128;         // tokens per X load

    enum CfgReg : uint32_t
    {
        kCfgK,
        kCfgT,
        kCfgWStride,
        kCfgOutStride,
        kCfgXOffset,
        kCfgWOffset,
        kCfgMultiplier,
        kCfgShift,
        kCfgOutOffset,
        kCfgActMin,
        kCfgActMax,
        kCfgKSkip = 15,
    };

    inline uint32_t addr(const void* p) { return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)); }
    inline void cfg(uint32_t reg, uint32_t value) { npu_op<0x00>(value, reg); }

    inline void load_w(int buf, bool kmajor, uint32_t w, uint32_t bias)
    {
        switch ((kmajor ? 2 : 0) | (buf & 1))
        {
        case 0: npu_op<0x20>(w, bias); break;
        case 1: npu_op<0x21>(w, bias); break;
        case 2: npu_op<0x22>(w, bias); break;
        default: npu_op<0x23>(w, bias); break;
        }
    }

    inline void run(int buf, uint32_t out, int cols)
    {
        if (buf & 1)
            npu_op<0x31>(out, cols);
        else
            npu_op<0x30>(out, cols);
    }

    int chunk_tokens(int K)
    {
        const int k4 = (K + 3) / 4;
        const int cap = kXWordsPerBank / k4 * 16;
        return cap < kMaxChunk ? cap : kMaxChunk;
    }
} // namespace

bool npu_gemm_enabled()
{
#ifdef CFU_SOFTWARE_DEFINED
    return false;
#else
    return true;
#endif
}

bool npu_gemm_supported(const NpuGemm& g)
{
    if (!npu_gemm_enabled()) return false;
#ifdef NPU_HOST_EMU
    if (getenv("NPU_EMU_NO_GEMM")) return false;
#endif
    if (!g.x || !g.w || !g.out || g.T < 1 || g.K < 1 || g.K > 2048 || g.N < 1) return false;
    if (g.x_stride < g.K || g.x_stride > 0xFFFF || g.out_stride > 0xFFFF) return false;
    if (g.out_block ? g.out_stride < 16 || g.out_block < (g.T - 1) * g.out_stride + 16 : g.out_stride < g.N)
        return false;
    if (g.w_stride < 1 || g.w_stride > 0xFFFF) return false;
    if (g.x_offset < -256 || g.x_offset > 255 || g.w_offset < -256 || g.w_offset > 255) return false;
    if (g.shift < -31 || g.shift > 30 || g.multiplier < 0) return false;
    if (g.bias && (addr(g.bias) & 3)) return false;
    if (g.w_kmajor && ((addr(g.w) & 3) || (g.w_stride & 3))) return false;
    if (g.w_block && (!g.w_kmajor || (addr(g.w) & 15) || g.w_stride != 16 || (g.w_block & 15))) return false;
    return true;
}

void npu_cache_clean()
{
#if defined(__riscv)
    // fence.i walks the data cache and writes back every dirty line.
    __asm__ volatile("fence.i" ::: "memory");
#endif
}

void npu_cache_invalidate(const void* p, size_t bytes)
{
    if (!bytes) return;
    const uintptr_t first = reinterpret_cast<uintptr_t>(p) & ~(kCacheLine - 1);
    const uintptr_t last = (reinterpret_cast<uintptr_t>(p) + bytes - 1) & ~(kCacheLine - 1);
    for (uintptr_t line = first; line <= last; line += kCacheLine)
        cbo_invalidate(reinterpret_cast<const void*>(line));
}

void npu_cache_clean_range(const void* p, size_t bytes)
{
    if (!bytes) return;
    const uintptr_t first = reinterpret_cast<uintptr_t>(p) & ~(kCacheLine - 1);
    const uintptr_t last = (reinterpret_cast<uintptr_t>(p) + bytes - 1) & ~(kCacheLine - 1);
    for (uintptr_t line = first; line <= last; line += kCacheLine)
        cbo_clean(reinterpret_cast<const void*>(line));
}

void npu_gemm_issue(const NpuGemm& g, bool x_loaded)
{
    const int chunk = chunk_tokens(g.K);
    const int blocks = (g.N + 15) / 16;
    for (int t0 = 0; t0 < g.T; t0 += chunk)
    {
        const int tokens = g.T - t0 < chunk ? g.T - t0 : chunk;
        cfg(kCfgK, g.K);
        cfg(kCfgT, tokens);
        cfg(kCfgWStride, g.w_stride);
        cfg(kCfgOutStride, g.out_stride);
        cfg(kCfgXOffset, static_cast<uint32_t>(g.x_offset) & 0x3FF);
        cfg(kCfgWOffset, static_cast<uint32_t>(g.w_offset) & 0x3FF);
        cfg(kCfgMultiplier, g.multiplier);
        cfg(kCfgShift, static_cast<uint32_t>(g.shift) & 0xFF);
        cfg(kCfgOutOffset, g.out_offset);
        cfg(kCfgActMin, g.act_min);
        cfg(kCfgActMax, g.act_max);
        if (!x_loaded || g.T > chunk)
        {
            npu_op<0x10>(addr(g.x + t0 * g.x_stride), (tokens << 16) | g.x_stride);
            npu_x_forget();
        }

        const uint32_t out = addr(g.out + t0 * g.out_stride);
        const int out_step = g.out_block ? g.out_block : 16;   // between 16-column blocks
        auto issue_load = [&](int j) {
            const uint32_t w = g.w_block    ? addr(g.w + j * g.w_block)
                               : g.w_kmajor ? addr(g.w + 16 * j)
                                            : addr(g.w + 16 * j * g.w_stride);
            load_w(j, g.w_kmajor, w, g.bias ? addr(g.bias + 16 * j) : 0);
        };
        issue_load(0);
        if (blocks > 1) issue_load(1);
        for (int j = 0; j < blocks; ++j)
        {
            const int cols = g.N - 16 * j < 16 ? g.N - 16 * j : 16;
            run(j, out + j * out_step, cols);
            if (j + 2 < blocks) issue_load(j + 2);
        }
    }
}

uint32_t npu_wait_flags() { return npu_op<0x40>(0, 0); }

void npu_kskip_record(bool clear) { cfg(kCfgKSkip, clear ? 3u : 1u); }
void npu_kskip_apply(int kfull, bool group_skip)
{
    cfg(kCfgKSkip, 4u | (group_skip ? 8u : 0u) | (static_cast<uint32_t>(kfull) << 16));
}
void npu_group_skip_on() { cfg(kCfgKSkip, 8u); }
bool npu_ffx_supported()
{
#ifdef NPU_HOST_EMU
    if (getenv("NPU_EMU_NO_FFX")) return false;
#endif
    return npu_gemm_enabled();
}
void npu_ffx_record() { cfg(kCfgKSkip, 1u | 2u | 16u); }
void npu_ffx_apply(int kfull) { cfg(kCfgKSkip, 4u | 8u | 32u | (static_cast<uint32_t>(kfull) << 16)); }
void npu_kskip_off() { cfg(kCfgKSkip, 0u); }
int npu_kskip_count() { return static_cast<int>(npu_op<0x58>(0, 0) & 0xFFF); }

bool npu_wait()
{
    const uint32_t status = npu_op<0x40>(0, 0);
    if (status != 0) printf("NPU error flags 0x%x\n", static_cast<unsigned>(status));
    return status == 0;
}

bool npu_gemm(const NpuGemm& g)
{
    if (!npu_gemm_supported(g)) return false;
    npu_cache_clean();
    npu_gemm_issue(g);
    const bool ok = npu_wait();
    const int last = (g.N - 1) / 16;   // last 16-column block
    const size_t end = g.out_block ? static_cast<size_t>(last) * g.out_block + (g.N - 16 * last) : g.N;
    npu_cache_invalidate(g.out, static_cast<size_t>(g.T - 1) * g.out_stride + end);
    return ok;
}

namespace
{
    // 64x64 identity, rows 64 bytes apart. A CPU-written copy was not always
    // visible to the NPU after the write-back, so it is constant data instead.
    alignas(32) const int8_t identity[64 * 64] = {
#include "npu_identity.inc"
    };
}

bool npu_copy_rows_issue(const int8_t* src, int src_stride, int8_t* dst, int dst_stride,
                         int rows, int len, int piece)
{
    if (!npu_gemm_enabled() || rows < 1 || len < 1) return false;
#ifdef NPU_HOST_EMU
    if (getenv("NPU_EMU_NO_COPY")) return false;
#endif
    if (piece != 16 && piece != 32 && piece != 64) piece = 32;
    if (src_stride < len || src_stride > 0xFFFF || dst_stride < len || dst_stride > 0xFFFF) return false;
    NpuGemm g{};
    g.x_stride = src_stride;
    g.w = identity;
    g.w_stride = 64;
    g.out_stride = dst_stride;
    g.T = rows;
    g.multiplier = 1 << 30;   // MultiplyByQuantizedMultiplier(x, 2^30, 1) == x
    g.shift = 1;
    g.act_min = -128;
    g.act_max = 127;
    for (int p = 0; p < len; p += piece)
    {
        g.x = src + p;
        g.out = dst + p;
        g.K = g.N = len - p < piece ? len - p : piece;
        npu_gemm_issue(g);
    }
    return true;
}

bool npu_copy_rows(const int8_t* src, int src_stride, int8_t* dst, int dst_stride,
                   int rows, int len, int piece)
{
    if (!npu_gemm_enabled() || src_stride < len || dst_stride < len) return false;
    npu_cache_clean();
    if (!npu_copy_rows_issue(src, src_stride, dst, dst_stride, rows, len, piece)) return false;
    const bool ok = npu_wait();
    npu_cache_invalidate(dst, static_cast<size_t>(rows - 1) * dst_stride + len);
    return ok;
}

namespace
{
    constexpr uint32_t kCfgRowOut = 11, kCfgRowStrides = 12, kCfgRowOutStride = 13, kCfgRowShape = 14;
    bool row_ok(const void* p, int stride) { return ((addr(p) | static_cast<uint32_t>(stride)) & 3) == 0 && stride <= 0xFFFF; }
    void row_cfg(int8_t* out, int a_stride, int b_stride, int out_stride, int rows, int words, int slot,
                 bool fwd_x = false, bool x_small = false)
    {
        cfg(kCfgRowOut, addr(out));
        cfg(kCfgRowStrides, (static_cast<uint32_t>(b_stride) << 16) | static_cast<uint32_t>(a_stride));
        cfg(kCfgRowOutStride, static_cast<uint32_t>(out_stride));
        cfg(kCfgRowShape, (fwd_x && x_small ? 1u << 20 : 0u) | (fwd_x ? 1u << 19 : 0u) | (static_cast<uint32_t>(slot) << 16) |
                              (static_cast<uint32_t>(words) << 8) | static_cast<uint32_t>(rows));
    }

    // What the X buffer holds after a forwarding row job.
    struct XResident
    {
        const int8_t* x;
        int stride, K, T;
        bool small;   // in the small X buffer
    } g_x_resident = {nullptr, 0, 0, 0, false};

    // Forwarding needs the rows to fit one X load (16-token groups of K / 4 words).
    bool forward_ok(int rows, int words) { return rows <= kMaxChunk && (rows + 15) / 16 * words <= kXWordsPerBank; }
}

bool npu_row_ew_issue(const int8_t* a, int a_stride, const int8_t* b, int b_stride, int8_t* out,
                      int out_stride, int rows, int words, int slot, bool fwd_x, bool x_small)
{
    if (!npu_gemm_enabled() || rows < 1 || rows > 255 || words < 1 || words > 128) return false;
    if (!row_ok(a, a_stride) || !row_ok(b, b_stride) || out_stride > 0xFFFF) return false;
    fwd_x = fwd_x && forward_ok(rows, words);
    row_cfg(out, a_stride, b_stride, out_stride, rows, words, slot, fwd_x, x_small);
    npu_op<0x18>(addr(a), addr(b));
    if (fwd_x) g_x_resident = XResident{out, out_stride, 4 * words, rows, x_small};
    return true;
}

bool npu_row_ew(const int8_t* a, const int8_t* b, int8_t* out, int n, int slot)
{
    if (!npu_gemm_enabled() || (n & 3) || !row_ok(a, 0) || !row_ok(b, 0) || !row_ok(out, 0)) return false;
    npu_cache_clean();
    int done = 0;
    while (n - done >= 512)
    {
        const int rows = (n - done) / 512 < 255 ? (n - done) / 512 : 255;
        npu_row_ew_issue(a + done, 512, b + done, 512, out + done, 512, rows, 128, slot);
        done += rows * 512;
    }
    if (done < n) npu_row_ew_issue(a + done, 512, b + done, 512, out + done, 512, 1, (n - done) / 4, slot);
    const bool ok = npu_wait();
    npu_cache_invalidate(out, n);
    return ok;
}

bool npu_row_ln_issue(const int8_t* x, int x_stride, int8_t* out, int out_stride, int rows, int words)
{
    if (!npu_gemm_enabled() || rows < 1 || rows > 255 || words < 1 || words > 128) return false;
    if (!row_ok(x, x_stride) || out_stride > 0xFFFF) return false;
    row_cfg(out, x_stride, 0, out_stride, rows, words, 0);
    npu_op<0x19>(addr(x), 0);
    return true;
}

bool npu_row_add_ln_issue(const int8_t* a, int a_stride, const int8_t* b, int b_stride, int8_t* out,
                          int out_stride, int rows, int words, int slot, bool fwd_x, bool x_small)
{
    if (!npu_gemm_enabled() || rows < 1 || rows > 255 || words < 1 || words > 128) return false;
    if (!row_ok(a, a_stride) || !row_ok(b, b_stride) || out_stride > 0xFFFF) return false;
    fwd_x = fwd_x && forward_ok(rows, words);
    row_cfg(out, a_stride, b_stride, out_stride, rows, words, slot, fwd_x, x_small);
    npu_op<0x1B>(addr(a), addr(b));
    g_x_resident = fwd_x ? XResident{out, out_stride, 4 * words, rows, x_small} : XResident{};
    return true;
}

bool npu_row_add_ln_gather_issue(const int8_t* a, const int8_t* b, int b_stride, int8_t* out, int out_stride,
                                 int rows, int words, int slot, bool fwd_x)
{
    if (!npu_gemm_enabled() || rows < 1 || rows > 128 || words < 1 || words > 128) return false;
    if (!row_ok(a, 0) || !row_ok(b, b_stride) || out_stride > 0xFFFF) return false;
    fwd_x = fwd_x && forward_ok(rows, words);
    row_cfg(out, 0xFFFF, b_stride, out_stride, rows, words, slot, fwd_x);
    npu_op<0x1B>(addr(a), addr(b));
    g_x_resident = fwd_x ? XResident{out, out_stride, 4 * words, rows, false} : XResident{};
    return true;
}

namespace
{
    bool resident(const int8_t* x, int x_stride, int K, int T, bool small)
    {
        return x && x == g_x_resident.x && x_stride == g_x_resident.stride && K == g_x_resident.K &&
               T >= 1 && T <= g_x_resident.T && small == g_x_resident.small;
    }
}

bool npu_x_resident(const int8_t* x, int x_stride, int K, int T) { return resident(x, x_stride, K, T, false); }
bool npu_x_resident_small(const int8_t* x, int x_stride, int K, int T) { return resident(x, x_stride, K, T, true); }

void npu_x_forget() { g_x_resident = {}; }

bool npu_row_smx_issue(const int8_t* in, int in_stride, int8_t* out, int out_stride, int rows, int len,
                       bool monotone)
{
    if (!npu_gemm_enabled() || rows < 1 || rows > 255 || len < 1 || len > 128) return false;
    if (in_stride > 0xFFFF || out_stride > 0xFFFF) return false;
    row_cfg(out, in_stride, 0, out_stride, rows, len, monotone ? 1 : 0);
    npu_op<0x1A>(addr(in), 0);
    return true;
}

void ew_config(int slot, const EwParams& p)
{
    const bool addsub = p.mode != EwMode::Mul;
    const int32_t values[14] = {
        p.a_offset,
        p.b_offset,
        addsub ? p.left_shift : 0,
        p.a_multiplier,
        -p.a_shift,
        p.b_multiplier,
        -p.b_shift,
        p.out_shift > 0 ? p.out_shift : 0,
        p.out_multiplier,
        p.out_shift < 0 ? -p.out_shift : 0,
        p.out_offset,
        p.act_min,
        p.act_max,
        static_cast<int32_t>(p.mode),
    };
    for (int f = 0; f < 14; ++f)
        npu_op<0x60>(static_cast<uint32_t>(values[f]), (slot << 4) | f);
}

#ifdef TFLM_MODEL_ENABLED
#include "tensorflow/lite/kernels/internal/types.h"

EwParams ew_params_mul(const tflite::ArithmeticParams& p)
{
    EwParams e{};
    e.mode = EwMode::Mul;
    e.a_offset = p.input1_offset;
    e.b_offset = p.input2_offset;
    e.out_multiplier = p.output_multiplier;
    e.out_shift = p.output_shift;
    e.out_offset = p.output_offset;
    e.act_min = p.quantized_activation_min;
    e.act_max = p.quantized_activation_max;
    return e;
}

EwParams ew_params_addsub(const tflite::ArithmeticParams& p, EwMode mode)
{
    EwParams e{};
    e.mode = mode;
    e.a_offset = p.input1_offset;
    e.b_offset = p.input2_offset;
    e.left_shift = p.left_shift;
    e.a_multiplier = p.input1_multiplier;
    e.a_shift = p.input1_shift;
    e.b_multiplier = p.input2_multiplier;
    e.b_shift = p.input2_shift;
    e.out_multiplier = p.output_multiplier;
    e.out_shift = p.output_shift;
    e.out_offset = p.output_offset;
    e.act_min = p.quantized_activation_min;
    e.act_max = p.quantized_activation_max;
    return e;
}
#endif
