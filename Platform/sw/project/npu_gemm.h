#ifndef PLATFORM_SW_PROJECT_NPU_GEMM_H_
#define PLATFORM_SW_PROJECT_NPU_GEMM_H_

#include <stdint.h>

namespace tflite
{
    struct FullyConnectedParams;
}

enum class NpuBank : uint32_t
{
    A,
    B,
    C
};

bool npu_burst_read(const void* ddr, NpuBank bank, uint16_t offset, uint16_t words);
bool npu_burst_write(void* ddr, NpuBank bank, uint16_t offset, uint16_t words);
bool npu_gemm_run(int rows, int cols, int depth);

bool npu_gemm_enabled();
constexpr int kPackedQkvWords = 16384;
void npu_pack_qkv_input(const int8_t* input, uint32_t* packed);
bool npu_matmul_int8(const tflite::FullyConnectedParams& params,
                     const int8_t* a, const int8_t* b, const int32_t* bias,
                     int rows, int cols, int depth, int8_t* output);
bool npu_qkv_projection_int8(const tflite::FullyConnectedParams& params,
                             const int8_t* weights, const int32_t* bias,
                             const uint32_t* packed, int8_t* output);

#endif
