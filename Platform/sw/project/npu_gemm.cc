#include "npu_gemm.h"

#include <stdio.h>

#include "cbo.h"

namespace
{
    constexpr uintptr_t kCacheLine = 32;
    constexpr int kXWordsPerBank = 4096;   // X buffer: groups * ceil(K / 4) <= 4096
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
        const int cap = kXWordsPerBank / k4 * 8;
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
    if (!g.x || !g.w || !g.out || g.T < 1 || g.K < 1 || g.K > 2048 || g.N < 1) return false;
    if (g.x_stride < g.K || g.x_stride > 0xFFFF || g.out_stride < g.N || g.out_stride > 0xFFFF) return false;
    if (g.w_stride < 1 || g.w_stride > 0xFFFF) return false;
    if (g.x_offset < -256 || g.x_offset > 255 || g.w_offset < -256 || g.w_offset > 255) return false;
    if (g.shift < -31 || g.shift > 30 || g.multiplier < 0) return false;
    if (g.bias && (addr(g.bias) & 3)) return false;
    if (g.w_kmajor && ((addr(g.w) & 3) || (g.w_stride & 3))) return false;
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
            npu_op<0x10>(addr(g.x + t0 * g.x_stride), (tokens << 16) | g.x_stride);

        const uint32_t out = addr(g.out + t0 * g.out_stride);
        auto issue_load = [&](int j) {
            const uint32_t w = g.w_kmajor ? addr(g.w + 16 * j) : addr(g.w + 16 * j * g.w_stride);
            load_w(j, g.w_kmajor, w, g.bias ? addr(g.bias + 16 * j) : 0);
        };
        issue_load(0);
        if (blocks > 1) issue_load(1);
        for (int j = 0; j < blocks; ++j)
        {
            const int cols = g.N - 16 * j < 16 ? g.N - 16 * j : 16;
            run(j, out + 16 * j, cols);
            if (j + 2 < blocks) issue_load(j + 2);
        }
    }
}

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
    npu_cache_invalidate(g.out, static_cast<size_t>(g.T - 1) * g.out_stride + g.N);
    return ok;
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
