#ifndef PLATFORM_SW_PROJECT_NPU_GEMM_H_
#define PLATFORM_SW_PROJECT_NPU_GEMM_H_

#include <stddef.h>
#include <stdint.h>

#include "cfu.h"

// INT8 GEMM on the NPU:
//   out[t][n] = clamp(out_offset + MultiplyByQuantizedMultiplier(
//                 bias[n] + sum_k (x[t][k] + x_offset) * (W[n][k] + w_offset),
//                 multiplier, shift), act_min, act_max)
// x rows start every x_stride bytes. W is either row-major [N][K] (w_stride
// bytes per row) or, with w_kmajor, [K][N] (w_stride bytes per k).
struct NpuGemm
{
    const int8_t* x;
    int x_stride;
    const int8_t* w;
    int w_stride;
    bool w_kmajor;
    const int32_t* bias;
    int8_t* out;
    int out_stride;
    int T, K, N;
    int32_t x_offset, w_offset;
    int32_t multiplier;
    int shift;
    int32_t out_offset, act_min, act_max;
};

bool npu_gemm_enabled();
// True when the NPU can run this GEMM.
bool npu_gemm_supported(const NpuGemm& g);
// Write back dirty cache lines so the NPU reads what the CPU wrote.
void npu_cache_clean();
// Drop cached copies of a region the NPU wrote.
void npu_cache_invalidate(const void* p, size_t bytes);
// Queue the commands of one GEMM. With x_loaded, reuse the X rows already in
// the NPU (same x, T and K as the previous GEMM).
void npu_gemm_issue(const NpuGemm& g, bool x_loaded = false);
// Block until the NPU is idle. Returns false on an AXI error.
bool npu_wait();
// Clean, run, wait and invalidate the output.
bool npu_gemm(const NpuGemm& g);

// Elementwise unit: eight slots of quantized MUL / ADD / SUB / squared-difference.
enum class EwMode : uint32_t { Mul = 0, Add = 1, Sub = 2, SquaredDiff = 3 };
struct EwParams
{
    EwMode mode;
    int32_t a_offset, b_offset;
    int left_shift;                  // ADD/SUB/SQD input pre-shift
    int32_t a_multiplier, a_shift;   // TFLite shift (<= 0)
    int32_t b_multiplier, b_shift;
    int32_t out_multiplier, out_shift;
    int32_t out_offset, act_min, act_max;
};
// The unit computes (a' * m) << left_shift, exact while a' << left_shift fits in 32 bits.
inline bool ew_supported(const EwParams& p)
{
    return npu_gemm_enabled() && p.left_shift >= 0 && p.left_shift <= 21 &&
           p.a_shift <= 0 && p.b_shift <= 0 && p.out_shift <= 31 && p.out_shift >= -31 &&
           (p.mode == EwMode::Mul || p.out_shift <= 0);
}
void ew_config(int slot, const EwParams& p);

// One NPU instruction (CUSTOM-0, funct3 = 4) with a compile-time funct7.
template <int F7>
inline uint32_t npu_op(uint32_t a, uint32_t b)
{
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
    uint32_t r;
    __asm__ volatile(".insn r 0x0B, 4, %3, %0, %1, %2"
                     : "=r"(r)
                     : "r"(a), "r"(b), "i"(F7)
                     : "memory");
    return r;
#else
    return software_cfu_raw(4, F7, a, b);
#endif
}

#define EW_PUSH(slot, a, b) npu_op<0x70 | (slot)>((a), (b))
#define EW_POP() npu_op<0x78>(0, 0)

// out[i] = op(a[i], b[i]) over n bytes (n % 4 == 0, word-aligned pointers).
template <int Slot>
inline void ew_run(const int8_t* a, const int8_t* b, int8_t* out, int n)
{
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(a);
    const uint32_t* pb = reinterpret_cast<const uint32_t*>(b);
    uint32_t* po = reinterpret_cast<uint32_t*>(out);
    int words = n >> 2;
    while (words > 0)
    {
        const int chunk = words < 32 ? words : 32;
        for (int i = 0; i < chunk; ++i) EW_PUSH(Slot, pa[i], pb[i]);
        for (int i = 0; i < chunk; ++i) po[i] = EW_POP();
        pa += chunk;
        pb += chunk;
        po += chunk;
        words -= chunk;
    }
}

// Same, with a scalar broadcast as the first operand.
template <int Slot>
inline void ew_run_scalar_a(int8_t a, const int8_t* b, int8_t* out, int n)
{
    const uint32_t aw = 0x01010101u * static_cast<uint8_t>(a);
    const uint32_t* pb = reinterpret_cast<const uint32_t*>(b);
    uint32_t* po = reinterpret_cast<uint32_t*>(out);
    int words = n >> 2;
    while (words > 0)
    {
        const int chunk = words < 32 ? words : 32;
        for (int i = 0; i < chunk; ++i) EW_PUSH(Slot, aw, pb[i]);
        for (int i = 0; i < chunk; ++i) po[i] = EW_POP();
        pb += chunk;
        po += chunk;
        words -= chunk;
    }
}

// Same, with a scalar broadcast as the second operand.
template <int Slot>
inline void ew_run_scalar_b(const int8_t* a, int8_t b, int8_t* out, int n)
{
    const uint32_t bw = 0x01010101u * static_cast<uint8_t>(b);
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(a);
    uint32_t* po = reinterpret_cast<uint32_t*>(out);
    int words = n >> 2;
    while (words > 0)
    {
        const int chunk = words < 32 ? words : 32;
        for (int i = 0; i < chunk; ++i) EW_PUSH(Slot, pa[i], bw);
        for (int i = 0; i < chunk; ++i) po[i] = EW_POP();
        pa += chunk;
        po += chunk;
        words -= chunk;
    }
}

namespace tflite
{
    struct ArithmeticParams;
}
// Slot parameters from TFLite ArithmeticParams.
EwParams ew_params_mul(const tflite::ArithmeticParams& p);
EwParams ew_params_addsub(const tflite::ArithmeticParams& p, EwMode mode);

#endif
