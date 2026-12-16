/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include "tensorflow/lite/kernels/internal/reference/transpose.h"

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "npu_gemm.h"

namespace tflite {
namespace {

constexpr int kInputTensor = 0;
constexpr int kPermTensor = 1;
constexpr int kOutputTensor = 0;

struct TransposeContext {
  TransposeContext(TfLiteContext* context, TfLiteNode* node) {
    micro_context = GetMicroContext(context);
    input = micro_context->AllocateTempInputTensor(node, kInputTensor);
    perm = micro_context->AllocateTempInputTensor(node, kPermTensor);
    output = micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  }
  ~TransposeContext() {
    micro_context->DeallocateTempTfLiteTensor(input);
    micro_context->DeallocateTempTfLiteTensor(perm);
    micro_context->DeallocateTempTfLiteTensor(output);
  }
  MicroContext* micro_context;
  TfLiteTensor* input;
  TfLiteTensor* perm;
  TfLiteTensor* output;
};

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  TransposeContext op_context(context, node);

  // Ensure validity of input tensor.
  TF_LITE_ENSURE_MSG(context, NumDimensions(op_context.input) <= 6,
                     "Transpose op only supports 1D-5D input arrays.");
  TF_LITE_ENSURE_TYPES_EQ(context, op_context.input->type,
                          op_context.output->type);

  int dims = NumDimensions(op_context.input);
  const int32_t* perm_data = GetTensorData<int32_t>(op_context.perm);

  // Ensure validity of the permutations tensor as a 1D tensor.
  TF_LITE_ENSURE_EQ(context, NumDimensions(op_context.perm), 1);
  TF_LITE_ENSURE_EQ(context, op_context.perm->dims->data[0], dims);
  for (int idx = 0; idx < dims; ++idx) {
    TF_LITE_ENSURE_MSG(context, (perm_data[idx] >= 0 && perm_data[idx] < dims),
                       "Transpose op permutations array is out of bounds.");
  }

  return kTfLiteOk;
}

// INT8 transpose that keeps the last dimension in place: copy whole rows of
// the last dimension, a word at a time when they are aligned.
// Transpose that keeps the last dimension, as strided row copies on the NPU.
// Output dimension dims-2 is the row walk; each index of the dimensions
// before it is one copy of out_dim[dims-2] rows.
bool TransposeKeepLastInt8Npu(const TransposeParams& params,
                              const RuntimeShape& in_shape, const int8_t* in,
                              int8_t* out) {
  const int dims = params.perm_count;
  if (dims < 2 || dims > 6 || params.perm[dims - 1] != dims - 1) return false;
  const int row = in_shape.Dims(dims - 1);
  int in_stride[6];
  in_stride[dims - 1] = 1;
  for (int i = dims - 2; i >= 0; --i)
    in_stride[i] = in_stride[i + 1] * in_shape.Dims(i + 1);
  int out_dim[6], step[6], idx[6] = {0, 0, 0, 0, 0, 0};
  for (int i = 0; i < dims - 1; ++i) {
    out_dim[i] = in_shape.Dims(params.perm[i]);
    step[i] = in_stride[params.perm[i]];
  }
  const int rows = out_dim[dims - 2];
  const int src_stride = step[dims - 2];
  int copies = 1;
  for (int i = 0; i < dims - 2; ++i) copies *= out_dim[i];
  // Worth it only for large tensors; the NPU needs strides of 16 bits.
  if (rows * row * copies < 4096 || src_stride < row || src_stride > 0xFFFF ||
      !npu_gemm_enabled())
    return false;
  npu_cache_clean();
  for (int c = 0; c < copies; ++c) {
    int offset = 0;
    for (int i = 0; i < dims - 2; ++i) offset += idx[i] * step[i];
    npu_copy_rows_issue(in + offset, src_stride, out + c * rows * row, row, rows, row,
                        kNpuCopyPiece);
    for (int i = dims - 3; i >= 0; --i) {
      if (++idx[i] < out_dim[i]) break;
      idx[i] = 0;
    }
  }
  const bool ok = npu_wait();
  npu_cache_invalidate(out, static_cast<size_t>(copies) * rows * row);
  return ok;
}

bool TransposeKeepLastInt8(const TransposeParams& params,
                           const RuntimeShape& in_shape, const int8_t* in,
                           int8_t* out) {
  const int dims = params.perm_count;
  if (dims < 2 || dims > 6 || params.perm[dims - 1] != dims - 1) return false;
  const int row = in_shape.Dims(dims - 1);
  int in_stride[6];
  in_stride[dims - 1] = 1;
  for (int i = dims - 2; i >= 0; --i)
    in_stride[i] = in_stride[i + 1] * in_shape.Dims(i + 1);
  // Output dimension i walks input dimension perm[i].
  int out_dim[6], step[6], idx[6] = {0, 0, 0, 0, 0, 0};
  for (int i = 0; i < dims - 1; ++i) {
    out_dim[i] = in_shape.Dims(params.perm[i]);
    step[i] = in_stride[params.perm[i]];
  }
  const bool words = ((reinterpret_cast<uintptr_t>(in) |
                       reinterpret_cast<uintptr_t>(out) | row) & 3) == 0;
  for (int i = 0; i < dims - 1; ++i)
    if (words && (step[i] & 3)) return false;
  int offset = 0;
  while (true) {
    if (words) {
      const uint32_t* s = reinterpret_cast<const uint32_t*>(in + offset);
      uint32_t* d = reinterpret_cast<uint32_t*>(out);
      for (int k = 0; k < row / 4; ++k) d[k] = s[k];
    } else {
      for (int k = 0; k < row; ++k) out[k] = in[offset + k];
    }
    out += row;
    int i = dims - 2;
    for (; i >= 0; --i) {
      offset += step[i];
      if (++idx[i] < out_dim[i]) break;
      offset -= step[i] * out_dim[i];
      idx[i] = 0;
    }
    if (i < 0) break;
  }
  return true;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* perm_tensor =
      tflite::micro::GetEvalInput(context, node, kPermTensor);
  const int32_t* perm_data = perm_tensor->data.i32;
  const int size = perm_tensor->dims->data[0];
  TransposeParams params;
  params.perm_count = size;
  for (int i = 0; i < size; ++i) {
    params.perm[i] = perm_data[i];
  }

  // Transpose kernel only does rearranging values not numeric evaluations
  // on each cell. It's safe to implement per size of scalar type and this
  // trick keeps the total code size in a reasonable range.
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kInputTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);
  switch (input->type) {
    case kTfLiteFloat32:
      reference_ops::Transpose(params, tflite::micro::GetTensorShape(input),
                               tflite::micro::GetTensorData<float>(input),
                               tflite::micro::GetTensorShape(output),
                               tflite::micro::GetTensorData<float>(output));
      break;
    case kTfLiteInt8:
      if (TransposeKeepLastInt8Npu(params, tflite::micro::GetTensorShape(input),
                                   tflite::micro::GetTensorData<int8_t>(input),
                                   tflite::micro::GetTensorData<int8_t>(output))) {
        break;
      }
      if (TransposeKeepLastInt8(params, tflite::micro::GetTensorShape(input),
                                tflite::micro::GetTensorData<int8_t>(input),
                                tflite::micro::GetTensorData<int8_t>(output))) {
        break;
      }
      reference_ops::Transpose(params, tflite::micro::GetTensorShape(input),
                               tflite::micro::GetTensorData<int8_t>(input),
                               tflite::micro::GetTensorShape(output),
                               tflite::micro::GetTensorData<int8_t>(output));
      break;
    default:
      MicroPrintf(
          "Type %s is currently not supported by Transpose. "
          "Only float32 and int8 is supported",
          TfLiteTypeGetName(input->type));
      return kTfLiteError;
  }

  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_TRANSPOSE() {
  return tflite::micro::RegisterOp(nullptr, Prepare, Eval);
}
}  // namespace tflite
