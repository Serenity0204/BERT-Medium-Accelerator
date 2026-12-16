/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/micro/kernels/mul.h"

#include <algorithm>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/mul.h"
#include "tensorflow/lite/kernels/internal/reference/process_broadcast_shapes.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {

namespace {
// int8 MUL with one constant single-element operand is a function of the
// other operand's int8 value: Prepare tabulates it with the same per-element
// arithmetic (MulElementwise), and Eval looks each element up.
struct OpDataMulLut {
  OpDataMul base;  // first, so that MulPrepare sees an OpDataMul
  int lut_side;    // 0: none, 1: input1 is the constant, 2: input2 is
  int8_t lut[256];
};

void* MulInitLut(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpDataMulLut));
}

TfLiteStatus MulPrepareLut(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(MulPrepare(context, node));
  OpDataMulLut* data = static_cast<OpDataMulLut*>(node->user_data);
  data->lut_side = 0;
  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kMulInput1Tensor);
  TfLiteTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kMulInput2Tensor);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kMulOutputTensor);
  if (input1 && input2 && output && input1->type == kTfLiteInt8 &&
      input2->type == kTfLiteInt8 && output->type == kTfLiteInt8 &&
      NumElements(output) ==
          std::max(NumElements(input1), NumElements(input2))) {
    TfLiteTensor* constant = nullptr;
    if (NumElements(input1) == 1 && IsConstantTensor(input1)) {
      data->lut_side = 1;
      constant = input1;
    } else if (NumElements(input2) == 1 && IsConstantTensor(input2)) {
      data->lut_side = 2;
      constant = input2;
    }
    if (constant != nullptr) {
      int8_t c[256], v[256];
      for (int i = 0; i < 256; ++i) {
        c[i] = GetTensorData<int8_t>(constant)[0];
        v[i] = static_cast<int8_t>(i - 128);
      }
      tflite::ArithmeticParams op_params = {};
      op_params.quantized_activation_min = data->base.output_activation_min;
      op_params.quantized_activation_max = data->base.output_activation_max;
      op_params.input1_offset = -data->base.input1_zero_point;
      op_params.input2_offset = -data->base.input2_zero_point;
      op_params.output_offset = data->base.output_zero_point;
      op_params.output_multiplier = data->base.output_multiplier;
      op_params.output_shift = data->base.output_shift;
      if (data->lut_side == 1)
        reference_integer_ops::MulElementwise(256, op_params, c, v, data->lut);
      else
        reference_integer_ops::MulElementwise(256, op_params, v, c, data->lut);
    }
  }
  if (input1) micro_context->DeallocateTempTfLiteTensor(input1);
  if (input2) micro_context->DeallocateTempTfLiteTensor(input2);
  if (output) micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}
}  // namespace

TfLiteStatus MulEval(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<TfLiteMulParams*>(node->builtin_data);

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataMul* data = static_cast<const OpDataMul*>(node->user_data);

  const TfLiteEvalTensor* input1 =
      tflite::micro::GetEvalInput(context, node, kMulInput1Tensor);
  const TfLiteEvalTensor* input2 =
      tflite::micro::GetEvalInput(context, node, kMulInput2Tensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kMulOutputTensor);

  const OpDataMulLut* lut = static_cast<const OpDataMulLut*>(node->user_data);
  if (lut->lut_side != 0) {
    const TfLiteEvalTensor* in = lut->lut_side == 1 ? input2 : input1;
    const int8_t* x = tflite::micro::GetTensorData<int8_t>(in);
    int8_t* y = tflite::micro::GetTensorData<int8_t>(output);
    const int n = tflite::micro::GetTensorShape(output).FlatSize();
    for (int i = 0; i < n; ++i) y[i] = lut->lut[static_cast<uint8_t>(x[i]) ^ 0x80];
    return kTfLiteOk;
  }

  switch (input1->type) {
    case kTfLiteInt8:
    case kTfLiteInt16:
    case kTfLiteInt32:
      EvalMulQuantizedReference(context, node, data, input1, input2, output);
      break;
    case kTfLiteFloat32:
      EvalMulFloatReference(context, node, params, data, input1, input2,
                            output);
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.",
                  TfLiteTypeGetName(input1->type), input1->type);
      return kTfLiteError;
  }

  return kTfLiteOk;
}

TfLiteRegistration Register_MUL() {
  return tflite::micro::RegisterOp(MulInitLut, MulPrepareLut, MulEval);
}

}  // namespace tflite
