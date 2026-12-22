#ifndef PLATFORM_SW_PROJECT_NPU_GEMM_H_
#define PLATFORM_SW_PROJECT_NPU_GEMM_H_

#include <stddef.h>
#include <stdint.h>
#ifdef NPU_HOST_EMU
#include <stdlib.h>
#endif

#include "cfu.h"

// INT8 GEMM on the NPU:
//   out[t][n] = clamp(out_offset + MultiplyByQuantizedMultiplier(
//                 bias[n] + sum_k (x[t][k] + x_offset) * (W[n][k] + w_offset),
//                 multiplier, shift), act_min, act_max)
// x rows start every x_stride bytes. W is either row-major [N][K] (w_stride
// bytes per row) or, with w_kmajor, [K][N] (w_stride bytes per k). With
// w_kmajor and w_block != 0, W is stored per block of 16 output columns:
// block j at w + j * w_block holds [K][16] (w_stride = 16, w 16-byte aligned),
// and the NPU fetches runs of rows in single bursts.
// With out_block != 0 the output is stored per block of 16 columns too: block j
// at out + j * out_block, its rows out_stride (>= 16) bytes apart. With
// out_stride 16 that is the w_block layout of a later k-major read.
struct NpuGemm
{
    const int8_t* x;
    int x_stride;
    const int8_t* w;
    int w_stride;
    bool w_kmajor;
    int w_block;
    const int32_t* bias;
    int8_t* out;
    int out_stride;
    int out_block;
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
// Write back the D-cache lines of [p, p + bytes) (cbo.clean), keeping them valid.
void npu_cache_clean_range(const void* p, size_t bytes);
// Queue the commands of one GEMM. With x_loaded, reuse the X rows already in
// the NPU (same x, T and K as the previous GEMM, or rows a forwarding row job
// left there: see npu_x_resident).
void npu_gemm_issue(const NpuGemm& g, bool x_loaded = false);
// Block until the NPU is idle. Returns false on an AXI error.
bool npu_wait();
// Clean, run, wait and invalidate the output.
bool npu_gemm(const NpuGemm& g);

// Strided byte copy on the NPU: rows of len bytes from src (src_stride apart)
// to dst (dst_stride apart). It runs as an exact identity GEMM, split into
// column pieces of at most `piece` bytes (16, 32 or 64). Queues the commands
// only: call npu_wait() and invalidate dst before the CPU reads it.
// Piece width used by the TRANSPOSE and RESHAPE kernels.
constexpr int kNpuCopyPiece = 32;
bool npu_copy_rows_issue(const int8_t* src, int src_stride, int8_t* dst, int dst_stride,
                         int rows, int len, int piece = 32);
// Clean, copy, wait and invalidate.
bool npu_copy_rows(const int8_t* src, int src_stride, int8_t* dst, int dst_stride,
                   int rows, int len, int piece = 32);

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
#ifdef NPU_HOST_EMU
    if (getenv("NPU_EMU_NO_EWU")) return false;
#endif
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

// LayerNorm (tables as for npu_row_ln_issue) of out-of-place ADD rows:
// row r is LN(slot(a[r], b[r])), the elementwise slot computed in the row
// unit, so the sum is never written to memory.
// With fwd_x (rows <= 128), the output rows are also written into the GEMM X
// buffer as rows of K = 4 * words: a GEMM on `out` may then skip its X load
// (see npu_x_resident). With x_small too, they go to the small X buffer
// instead, which only an ffx GEMM reads (see npu_x_resident_small).
bool npu_row_add_ln_issue(const int8_t* a, int a_stride, const int8_t* b, int b_stride, int8_t* out,
                          int out_stride, int rows, int words, int slot, bool fwd_x = false,
                          bool x_small = false);
// Same with A rows gathered: row r of A starts at a + offset[r], the byte
// offsets (word-aligned, < 16 MiB) written to table kRowAOffset beforehand; rows <= 128.
bool npu_row_add_ln_gather_issue(const int8_t* a, const int8_t* b, int b_stride, int8_t* out, int out_stride,
                                 int rows, int words, int slot, bool fwd_x = false);
// True when the X buffer holds rows [0, T) of x (row stride x_stride, row
// length K) from a forwarding row job, so npu_gemm_issue(g, true) may use
// them. Any GEMM that loads X ends it; so does npu_x_forget().
bool npu_x_resident(const int8_t* x, int x_stride, int K, int T);
// The same for rows a row job left in the small X buffer.
bool npu_x_resident_small(const int8_t* x, int x_stride, int K, int T);
void npu_x_forget();
// Row unit (DMA in and out, EW unit as the arithmetic pipeline).
// Tables: 0 mean thresholds, 1 variance thresholds, 2 inverse LUT (bit 8 =
// valid), all indexed by int8 value + 128; 3 softmax column class (0..3);
// 4 gamma words; 5 beta words; 6 softmax pre-table (class * 256 + score + 128);
// 7 softmax exp0; 8 softmax accum (both indexed by max - value).
// 10 and 11 select and feed the fast LayerNorm path: 10 holds the 24-bit
// constants of the two MULs (run in front of the elementwise unit) and of the
// second squared-difference unit, entry 15 turns the path on for the following
// LN and ADD+LN jobs; 11 holds the scaled mean of that unit, two int16 per
// entry (mean + 128 = 2i, 2i + 1). Constants as in npu_mq (npu_ew.v); software
// must prove them against the TFLite arithmetic, and write entry 15 = 0 for a
// LayerNorm it cannot.
enum NpuRowTable : uint32_t
{
    kRowMeanThr = 0, kRowVarThr = 1, kRowInv = 2, kRowClass = 3, kRowGamma = 4, kRowBeta = 5,
    kRowPre = 6, kRowExp0 = 7, kRowAccum = 8,
    kRowAOffset = 9,   // byte offsets of gathered A rows (a_stride kRowGather)
    kRowLnFast = 10, kRowLnSb = 11,
};
inline void npu_row_table(NpuRowTable table, int index, uint32_t value)
{
    npu_op<0x60>(value, 0x80000000u | (static_cast<uint32_t>(table) << 16) | static_cast<uint32_t>(index));
}
// out[r] = slot(a[r], b[r]) over `rows` rows of `words` words. Rows must be
// word-aligned; words <= 128, rows <= 255. Queues the job only. fwd_x and
// x_small forward the output rows as for npu_row_add_ln_issue.
bool npu_row_ew_issue(const int8_t* a, int a_stride, const int8_t* b, int b_stride, int8_t* out,
                      int out_stride, int rows, int words, int slot, bool fwd_x = false,
                      bool x_small = false);
// Clean, run out[i] = slot(a[i], b[i]) over n bytes (n % 4 == 0, aligned), wait, invalidate.
bool npu_row_ew(const int8_t* a, const int8_t* b, int8_t* out, int n, int slot);
// LayerNorm job over `rows` rows of `words` words (EW slots 0..5, tables loaded).
bool npu_row_ln_issue(const int8_t* x, int x_stride, int8_t* out, int out_stride, int rows, int words);
// Softmax job over `rows` rows of `len` bytes (len <= 128, any alignment),
// tables loaded. Queues the job only. monotone: every pre table row in use is
// non-decreasing, so the row max can come from the largest score per class.
bool npu_row_smx_issue(const int8_t* in, int in_stride, int8_t* out, int out_stride, int rows, int len,
                       bool monotone = false);
// K-skipping. npu_kskip_record(true) clears the k-mask and records it from the
// following GEMM: column c is set when any of its outputs differs from the
// output zero point. After npu_wait(), npu_kskip_count() returns the number of
// set columns K'. A GEMM issued after npu_kskip_apply(kfull) with K = K' reads
// X and row-major W rows of kfull bytes (word-aligned) and keeps only the set
// columns: exact when x + x_offset is zero in every dropped column.
// npu_kskip_off() ends recording or applying. All are queued commands.
// With group_skip, each RUN also skips, per group of 16 X rows, the k where
// x + x_offset is zero in all 16 rows (exact; the X rows must come from a
// LOAD_X, i.e. not from a forwarding row job).
void npu_kskip_record(bool clear);
void npu_kskip_apply(int kfull, bool group_skip = false);
void npu_group_skip_on();
void npu_kskip_off();
int npu_kskip_count();
// FFN pair without the DDR round trip (ffx). After npu_ffx_record(), a GEMM
// issued with x_loaded = true takes X from the small buffer and leaves its
// output in the NPU's X buffer and group-skip bitmap, not in memory, recording
// the k-mask as npu_kskip_record(true) does. It needs N = 2048, T <= 128,
// K <= 512. After npu_ffx_apply(2048), the next GEMM (x_loaded = true, K = 2048,
// the same T) uses that output as X. W must be k-major in per-block layout
// (w_block != 0); only its recorded rows are fetched. Exact when x + x_offset of
// the second GEMM is x - (output zero point of the first). End with
// npu_kskip_off(). No wait is needed in between.
bool npu_ffx_supported();
void npu_ffx_record();
void npu_ffx_apply(int kfull);

// NPU error flags: bit 0 read, bit 1 write, bit 2 LayerNorm hit an invalid inverse entry.
constexpr uint32_t kNpuErrLnInverse = 4;
// Like npu_wait() but returns the raw error flags (0 = ok), without printing.
uint32_t npu_wait_flags();

namespace tflite
{
    struct ArithmeticParams;
}
// Slot parameters from TFLite ArithmeticParams.
EwParams ew_params_mul(const tflite::ArithmeticParams& p);
EwParams ew_params_addsub(const tflite::ArithmeticParams& p, EwMode mode);

#endif
