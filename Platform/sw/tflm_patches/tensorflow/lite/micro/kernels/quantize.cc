/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/micro/kernels/quantize.h"

#include <algorithm>
#include <cmath>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_utils.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {
namespace {

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context,
                                           sizeof(OpDataQuantizeReference));
}

// float -> int8 as reference_ops::AffineQuantize, with the result of the
// previous element reused when the input repeats (an attention mask is runs
// of 1.0 and 0.0, and every division here is a software float call).
TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  auto* data = static_cast<OpDataQuantizeReference*>(node->user_data);
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  if (input->type != kTfLiteFloat32 || output->type != kTfLiteInt8)
    return EvalQuantizeReference(context, node);
  const int32_t zero_point = data->quantization_params.zero_point;
  const double scale = data->quantization_params.scale;
  const int n = MatchingFlatSize(tflite::micro::GetTensorShape(input),
                                 tflite::micro::GetTensorShape(output));
  const float* x = tflite::micro::GetTensorData<float>(input);
  int8_t* y = tflite::micro::GetTensorData<int8_t>(output);
  float last = 0.0f;
  int8_t last_out = 0;
  bool have = false;
  for (int i = 0; i < n; i++) {
    const float val = x[i];
    if (!have || !(val == last) || std::signbit(val) != std::signbit(last)) {
      const int32_t unclamped =
          static_cast<int32_t>(TfLiteRound(val / static_cast<float>(scale))) +
          zero_point;
      last_out = static_cast<int8_t>(
          std::min(std::max(unclamped, static_cast<int32_t>(-128)),
                   static_cast<int32_t>(127)));
      last = val;
      have = true;
    }
    y[i] = last_out;
  }
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration Register_QUANTIZE() {
  return tflite::micro::RegisterOp(Init, PrepareQuantizeReference, Eval);
}

}  // namespace tflite
