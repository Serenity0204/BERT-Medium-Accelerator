#include "npu_gemm.h"

#include <stdio.h>

#include "bert_fusions.h"
#include "cbo.h"
#include "cfu.h"

namespace
{
    constexpr uintptr_t kCacheLine = 32;

    uint32_t dma_descriptor(NpuBank bank, uint16_t offset, uint16_t words)
    {
        return (static_cast<uint32_t>(bank) << 30) |
               (static_cast<uint32_t>(offset) << 16) | words;
    }

    bool valid_transfer(const void* ddr, NpuBank bank, uint16_t offset, uint16_t words)
    {
        const unsigned capacity = bank == NpuBank::A ? 1024 : 512;
        return ddr && (reinterpret_cast<uintptr_t>(ddr) & 3) == 0 &&
               bank <= NpuBank::C && words != 0 && offset + words <= capacity;
    }

    bool command_ok(const char* command, uint32_t status)
    {
        if (status != 0)
        {
            printf("NPU %s failed (status %u)\n", command, static_cast<unsigned>(status));
        }
        return status == 0;
    }

    void maintain_cache(const void* ddr, uint16_t words, bool clean)
    {
        const uintptr_t address = reinterpret_cast<uintptr_t>(ddr);
        const uintptr_t last = address + sizeof(uint32_t) * words - 1;
        for (uintptr_t line = address & ~(kCacheLine - 1);; line += kCacheLine)
        {
            if (clean)
                cbo_clean(reinterpret_cast<const void*>(line));
            else
                cbo_invalidate(reinterpret_cast<const void*>(line));
            if ((last & ~(kCacheLine - 1)) == line) break;
        }
    }
} // namespace

bool npu_burst_read(const void* ddr, NpuBank bank, uint16_t offset, uint16_t words)
{
    if (!valid_transfer(ddr, bank, offset, words)) return false;
    maintain_cache(ddr, words, true);
    return command_ok("BURST_READ", cfu_op4(0, ddr, dma_descriptor(bank, offset, words)));
}

bool npu_burst_write(void* ddr, NpuBank bank, uint16_t offset, uint16_t words)
{
    if (!valid_transfer(ddr, bank, offset, words)) return false;
    // Preserve dirty bytes outside the DMA range on its boundary cache lines.
    maintain_cache(ddr, words, true);
    const uint32_t status = cfu_op4(1, ddr, dma_descriptor(bank, offset, words));
    maintain_cache(ddr, words, false);
    return command_ok("BURST_WRITE", status);
}

bool npu_gemm_run(int rows, int cols, int depth)
{
    if (rows < 1 || rows > 32 || cols < 1 || cols > 16 ||
        depth < 1 || depth > 128) return false;
    return command_ok("GEMM_RUN", cfu_op4(2, (depth << 16) | (cols << 8) | rows, 0));
}

bool npu_gemm_enabled()
{
#ifdef CFU_SOFTWARE_DEFINED
    return false;
#else
    return true;
#endif
}

#ifdef TFLM_MODEL_ENABLED
#include <algorithm>

#include "tensorflow/lite/kernels/internal/common.h"

namespace
{
    constexpr int kRows = 32;
    constexpr int kCols = 16;
    constexpr int kDepth = 128;
    constexpr int kTokenBlock = 128;

    alignas(kCacheLine) uint32_t packed_a[kRows / 4 * kDepth];
    alignas(kCacheLine) uint32_t packed_b[kCols / 4 * kDepth];
    alignas(kCacheLine) int32_t packed_c[kRows * kCols];
    int32_t accum[kTokenBlock][kRows];

    int pack_vectors(const int8_t* data, int count, int stride, int depth,
                     uint32_t* packed, int32_t* sums, bool sum_vectors)
    {
        for (int group = 0; group < count; group += 4)
        {
            const int lanes = std::min(4, count - group);
            for (int lane = 0; lane < lanes; ++lane) sums[group + lane] = 0;
            for (int k = 0; k < depth; ++k)
            {
                uint32_t word = 0;
                for (int lane = 0; lane < lanes; ++lane)
                {
                    const int8_t value = data[(group + lane) * stride + k];
                    word |= static_cast<uint32_t>(static_cast<uint8_t>(value)) << (24 - 8 * lane);
                    if (sum_vectors) sums[group + lane] += value;
                }
                *packed++ = word;
            }
        }
        return (count + 3) / 4 * depth;
    }
} // namespace

void npu_pack_qkv_input(const int8_t* input, uint32_t* packed)
{
    constexpr int depth = bert_fusion::kWidth;
    int32_t unused_sums[kCols];
    for (int k = 0; k < depth; k += kDepth)
    {
        for (int col = 0; col < bert_fusion::kTokens; col += kCols)
        {
            const int cols = std::min(kCols, bert_fusion::kTokens - col);
            packed += pack_vectors(input + col * depth + k, cols, depth,
                                   kDepth, packed, unused_sums, false);
        }
    }
}

static bool matmul_int8(const tflite::FullyConnectedParams& params,
                        const int8_t* a, const int8_t* b, const int32_t* bias,
                        int rows, int cols, int depth, int8_t* output,
                        const uint32_t* packed_input)
{
    if (rows <= 0 || cols <= 0 || depth <= 0) return false;
    const int32_t a_offset = params.weights_offset;
    const int32_t b_offset = params.input_offset;
    if (packed_input && (cols != bert_fusion::kTokens ||
                         depth != bert_fusion::kWidth || a_offset != 0)) return false;
    for (int row0 = 0; row0 < rows; row0 += kRows)
    {
        const int tile_rows = std::min(kRows, rows - row0);
        for (int token0 = 0; token0 < cols; token0 += kTokenBlock)
        {
            const int tokens = std::min(kTokenBlock, cols - token0);
            for (int j = 0; j < tokens; ++j)
            {
                for (int i = 0; i < tile_rows; ++i)
                    accum[j][i] = bias ? bias[row0 + i] : 0;
            }

            for (int k0 = 0; k0 < depth; k0 += kDepth)
            {
                const int tile_depth = std::min(kDepth, depth - k0);
                int32_t a_sums[kRows];
                const int a_words = pack_vectors(a + row0 * depth + k0, tile_rows, depth,
                                                 tile_depth, packed_a, a_sums, b_offset != 0);
                if (!npu_burst_read(packed_a, NpuBank::A, 0, a_words)) return false;
                for (int col0 = 0; col0 < tokens; col0 += kCols)
                {
                    const int tile_cols = std::min(kCols, tokens - col0);
                    int32_t b_sums[kCols];
                    const uint32_t* b_tile = packed_b;
                    const int b_words = (tile_cols + 3) / 4 * tile_depth;
                    if (packed_input)
                    {
                        b_tile = packed_input + (k0 / kDepth * (kTokenBlock / kCols) + col0 / kCols) *
                                                    (kCols / 4 * kDepth);
                    }
                    else
                    {
                        pack_vectors(b + (token0 + col0) * depth + k0, tile_cols, depth,
                                     tile_depth, packed_b, b_sums, a_offset != 0);
                    }
                    const int c_words = (tile_cols + 3) / 4 * tile_rows * 4;
                    if (!npu_burst_read(b_tile, NpuBank::B, 0, b_words) ||
                        !npu_gemm_run(tile_rows, tile_cols, tile_depth) ||
                        !npu_burst_write(packed_c, NpuBank::C, 0, c_words)) return false;

                    // Restore the zero-point terms for the raw INT8 dot product.
                    for (int j = 0; j < tile_cols; ++j)
                    {
                        const int32_t correction = a_offset ? a_offset * (b_sums[j] + tile_depth * b_offset) : 0;
                        for (int i = 0; i < tile_rows; ++i)
                        {
                            const int c_index = ((j / 4) * tile_rows + i) * 4 + j % 4;
                            accum[col0 + j][i] += packed_c[c_index] + correction + b_offset * a_sums[i];
                        }
                    }
                }
            }

            for (int j = 0; j < tokens; ++j)
            {
                int8_t* out = output + (token0 + j) * rows + row0;
                for (int i = 0; i < tile_rows; ++i)
                {
                    int32_t value = tflite::MultiplyByQuantizedMultiplier(
                        accum[j][i], params.output_multiplier, params.output_shift);
                    value += params.output_offset;
                    value = std::max(value, params.quantized_activation_min);
                    out[i] = static_cast<int8_t>(std::min(value, params.quantized_activation_max));
                }
            }
        }
    }
    return true;
}
bool npu_matmul_int8(const tflite::FullyConnectedParams& params,
                     const int8_t* a, const int8_t* b, const int32_t* bias,
                     int rows, int cols, int depth, int8_t* output)
{
    return matmul_int8(params, a, b, bias, rows, cols, depth, output, nullptr);
}

bool npu_qkv_projection_int8(const tflite::FullyConnectedParams& params,
                             const int8_t* weights, const int32_t* bias,
                             const uint32_t* packed, int8_t* output)
{
    return matmul_int8(params, weights, nullptr, bias, bert_fusion::kWidth,
                       bert_fusion::kTokens, bert_fusion::kWidth, output, packed);
}
#endif
