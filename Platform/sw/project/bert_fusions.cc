#include "bert_fusions.h"

#ifdef TFLM_MODEL_ENABLED
#include <algorithm>
#include <cmath>
#include <new>

#include "flatbuffers/flexbuffers.h"
#include "npu_gemm.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/softmax.h"

namespace
{
    using namespace tflite;
    using namespace tflite::micro;
    using bert_fusion::kHeads;
    using bert_fusion::kTokens;
    using bert_fusion::kWidth;

    struct Quant
    {
        float scale;
        int32_t zero_point;
    };

    template <typename Data>
    void* Init(TfLiteContext* context, const char*, size_t)
    {
        void* block = context->AllocatePersistentBuffer(context, sizeof(Data));
        return block ? new (block) Data{} : nullptr;
    }

    bool ReadOptions(const TfLiteNode* node, flexbuffers::Map* map)
    {
        const auto* bytes = static_cast<const uint8_t*>(node->custom_initial_data);
        const size_t size = node->custom_initial_data_size;
        if (!bytes || !flexbuffers::VerifyBuffer(bytes, size)) return false;
        *map = flexbuffers::GetRoot(bytes, size).AsMap();
        return (*map)["version"].AsInt32() == bert_fusion::kVersion;
    }

    template <size_t N>
    bool ReadIntermediateQuant(const flexbuffers::Map& map, Quant (&quant)[N])
    {
        const auto values = map["quant"].AsVector();
        if (values.size() != 2 * N) return false;
        for (size_t i = 0; i < N; ++i)
        {
            quant[i] = {values[2 * i].AsFloat(), values[2 * i + 1].AsInt32()};
            if (!(quant[i].scale > 0) || quant[i].zero_point < -128 || quant[i].zero_point > 127)
                return false;
        }
        return true;
    }

    bool ReadQuant(TfLiteContext* context, const TfLiteNode* node, int index,
                   bool input, Quant* quant)
    {
        auto* micro = GetMicroContext(context);
        auto* tensor = input ? micro->AllocateTempInputTensor(node, index)
                             : micro->AllocateTempOutputTensor(node, index);
        if (!tensor) return false;
        *quant = {tensor->params.scale, tensor->params.zero_point};
        const bool valid = tensor->type == kTfLiteInt8 && quant->scale > 0 &&
                           quant->zero_point >= -128 && quant->zero_point <= 127;
        micro->DeallocateTempTfLiteTensor(tensor);
        return valid;
    }

    bool HasShape(const TfLiteEvalTensor* tensor, std::initializer_list<int> dims)
    {
        if (!tensor || tensor->dims->size != static_cast<int>(dims.size())) return false;
        return std::equal(dims.begin(), dims.end(), tensor->dims->data);
    }

    ArithmeticParams QuantArithmetic(Quant a, Quant b, Quant out)
    {
        ArithmeticParams p{};
        p.input1_offset = -a.zero_point;
        p.input2_offset = -b.zero_point;
        p.output_offset = out.zero_point;
        p.quantized_activation_min = -128;
        p.quantized_activation_max = 127;
        return p;
    }

    // The internal INT8 steps keep the same multipliers and shifts as the source ops.
    ArithmeticParams AddSubSquareParams(Quant a, Quant b, Quant out, bool square = false)
    {
        auto p = QuantArithmetic(a, b, out);
        p.left_shift = square ? 7 : 20;
        const double max_scale = 2.0 * std::max(a.scale, b.scale);
        QuantizeMultiplierSmallerThanOneExp(a.scale / max_scale,
                                            &p.input1_multiplier, &p.input1_shift);
        QuantizeMultiplierSmallerThanOneExp(b.scale / max_scale,
                                            &p.input2_multiplier, &p.input2_shift);
        const double output_multiplier = square
                                             ? (max_scale * max_scale) / static_cast<double>((1 << (2 * p.left_shift)) * out.scale)
                                             : max_scale / ((1 << p.left_shift) * static_cast<double>(out.scale));
        QuantizeMultiplierSmallerThanOneExp(output_multiplier, &p.output_multiplier, &p.output_shift);
        return p;
    }

    ArithmeticParams MulParams(Quant a, Quant b, Quant out)
    {
        auto p = QuantArithmetic(a, b, out);
        QuantizeMultiplier(static_cast<double>(a.scale) * b.scale / out.scale,
                           &p.output_multiplier, &p.output_shift);
        return p;
    }

    int8_t Clamp(int32_t x)
    {
        return static_cast<int8_t>(std::max<int32_t>(-128, std::min<int32_t>(127, x)));
    }

    int8_t ScaleOutput(int32_t x, const ArithmeticParams& p)
    {
        return Clamp(MultiplyByQuantizedMultiplierSmallerThanOneExp(
                         x, p.output_multiplier, p.output_shift) +
                     p.output_offset);
    }

    int8_t SquareDifference(int8_t a, int8_t b, const ArithmeticParams& p)
    {
        const int32_t sa = MultiplyByQuantizedMultiplierSmallerThanOneExp(
            (a + p.input1_offset) * (1 << p.left_shift), p.input1_multiplier, p.input1_shift);
        const int32_t sb = MultiplyByQuantizedMultiplierSmallerThanOneExp(
            (b + p.input2_offset) * (1 << p.left_shift), p.input2_multiplier, p.input2_shift);
        const int32_t diff = sa - sb;
        return ScaleOutput(diff * diff, p);
    }

    int8_t Mul(int8_t a, int8_t b, const ArithmeticParams& p)
    {
        reference_integer_ops::MulElementwise(1, p, &a, &b, &a);
        return a;
    }

    int8_t Sub(int8_t a, int8_t b, const ArithmeticParams& p)
    {
        reference_ops::SubElementwise(1, p, &a, &b, &a);
        return a;
    }

    int8_t Mean(int32_t sum, Quant in, Quant out)
    {
        if (in.scale == out.scale && in.zero_point == out.zero_point)
            return static_cast<int8_t>(sum / kWidth);
        const float scale = in.scale / out.scale;
        const float bias = -in.zero_point * scale;
        const float avg = static_cast<float>(sum) / static_cast<float>(kWidth);
        return Clamp(static_cast<int32_t>(TfLiteRound(avg * scale + bias)) + out.zero_point);
    }

    struct LayerNormData
    {
        ArithmeticParams square, epsilon, gamma, mul_x, mul_mean, subtract, add;
        Quant x, mean, squared, variance, with_epsilon, inverse;
        int32_t rsqrt_multiplier;
        int rsqrt_shift;
        int scratch;
    };

    TfLiteStatus LayerNormPrepare(TfLiteContext* ctx, TfLiteNode* node)
    {
        auto options = flexbuffers::Map::EmptyMap();
        Quant q[9], epsilon, gamma, beta, out;
        auto& d = *static_cast<LayerNormData*>(node->user_data);
        TF_LITE_ENSURE(ctx, NumInputs(node) == 5 && NumOutputs(node) == 1);
        TF_LITE_ENSURE(ctx, ReadOptions(node, &options) && ReadIntermediateQuant(options, q));
        const auto* axis = GetEvalInput(ctx, node, 1);
        TF_LITE_ENSURE(ctx, HasShape(GetEvalInput(ctx, node, 0), {1, kTokens, kWidth}) &&
                                HasShape(GetEvalOutput(ctx, node, 0), {1, kTokens, kWidth}) &&
                                HasShape(axis, {1}) && axis->type == kTfLiteInt32 &&
                                GetTensorData<int32_t>(axis) != nullptr);
        const int32_t last = GetTensorData<int32_t>(axis)[0];
        TF_LITE_ENSURE(ctx, last == -1 || last == 2);
        TF_LITE_ENSURE(ctx, HasShape(GetEvalInput(ctx, node, 2), {}) &&
                                HasShape(GetEvalInput(ctx, node, 3), {kWidth}) &&
                                HasShape(GetEvalInput(ctx, node, 4), {kWidth}));
        TF_LITE_ENSURE(ctx, ReadQuant(ctx, node, 0, true, &d.x) &&
                                ReadQuant(ctx, node, 2, true, &epsilon) &&
                                ReadQuant(ctx, node, 3, true, &gamma) &&
                                ReadQuant(ctx, node, 4, true, &beta) &&
                                ReadQuant(ctx, node, 0, false, &out));
        d.mean = q[0];
        d.squared = q[1];
        d.variance = q[2];
        d.with_epsilon = q[3];
        d.inverse = q[4];
        d.square = AddSubSquareParams(d.x, q[0], q[1], true);
        d.epsilon = AddSubSquareParams(q[2], epsilon, q[3]);
        d.gamma = MulParams(q[4], gamma, q[5]);
        d.mul_x = MulParams(d.x, q[5], q[6]);
        d.mul_mean = MulParams(q[0], q[5], q[7]);
        d.subtract = AddSubSquareParams(beta, q[7], q[8]);
        d.add = AddSubSquareParams(q[6], q[8], out);
        const double rsqrt_scale = 1.0 / static_cast<double>(sqrtf(q[3].scale) * q[4].scale);
        QuantizeMultiplier(rsqrt_scale, &d.rsqrt_multiplier, &d.rsqrt_shift);
        return ctx->RequestScratchBufferInArena(ctx, kWidth, &d.scratch);
    }

    TfLiteStatus LayerNormEval(TfLiteContext* ctx, TfLiteNode* node)
    {
        const auto& d = *static_cast<const LayerNormData*>(node->user_data);
        const auto* input = GetTensorData<int8_t>(GetEvalInput(ctx, node, 0));
        const int8_t epsilon = *GetTensorData<int8_t>(GetEvalInput(ctx, node, 2));
        const auto* gamma = GetTensorData<int8_t>(GetEvalInput(ctx, node, 3));
        const auto* beta = GetTensorData<int8_t>(GetEvalInput(ctx, node, 4));
        auto* output = GetTensorData<int8_t>(GetEvalOutput(ctx, node, 0));
        auto* squares = static_cast<int8_t*>(ctx->GetScratchBuffer(ctx, d.scratch));
        for (int row = 0; row < kTokens; ++row, input += kWidth, output += kWidth)
        {
            int32_t sum = 0;
            for (int i = 0; i < kWidth; ++i) sum += input[i];
            const int8_t mean = Mean(sum, d.x, d.mean);
            for (int i = 0; i < kWidth; ++i) squares[i] = SquareDifference(input[i], mean, d.square);
            int32_t square_sum = 0;
            for (int i = 0; i < kWidth; ++i) square_sum += squares[i];
            const int8_t variance = Mean(square_sum, d.squared, d.variance);
            const int32_t root_input = reference_integer_ops::AddFunc(variance, epsilon, d.epsilon) -
                                       d.with_epsilon.zero_point;
            TF_LITE_ENSURE(ctx, root_input >= 0);
            int8_t inverse = 127;
            if (root_input != 0)
            {
                constexpr int kShift = 20;
                int32_t multiplier;
                int shift;
                GetInvSqrtQuantizedMultiplierExp(root_input, kReverseShift, &multiplier, &shift);
                const int32_t scaled = MultiplyByQuantizedMultiplier(int32_t{1}, multiplier, shift + kShift);
                inverse = Clamp(MultiplyByQuantizedMultiplier(scaled, d.rsqrt_multiplier,
                                                              d.rsqrt_shift - kShift) +
                                d.inverse.zero_point);
            }
            for (int i = 0; i < kWidth; ++i)
            {
                const int8_t gain = Mul(inverse, gamma[i], d.gamma);
                const int8_t offset = Sub(beta[i], Mul(mean, gain, d.mul_mean), d.subtract);
                output[i] = reference_integer_ops::AddFunc(Mul(input[i], gain, d.mul_x), offset, d.add);
            }
        }
        return kTfLiteOk;
    }

    struct AttentionData
    {
        ArithmeticParams scale, mask, epsilon;
        SoftmaxParams softmax;
        int scratch;
    };

    TfLiteStatus AttentionPrepare(TfLiteContext* ctx, TfLiteNode* node)
    {
        auto options = flexbuffers::Map::EmptyMap();
        Quant q[3], scores, scale, mask, epsilon, out;
        auto& d = *static_cast<AttentionData*>(node->user_data);
        TF_LITE_ENSURE(ctx, NumInputs(node) == 4 && NumOutputs(node) == 1);
        TF_LITE_ENSURE(ctx, ReadOptions(node, &options) && ReadIntermediateQuant(options, q));
        TF_LITE_ENSURE(ctx, HasShape(GetEvalInput(ctx, node, 0), {1, kHeads, kTokens, kTokens}) &&
                                HasShape(GetEvalInput(ctx, node, 1), {}) &&
                                HasShape(GetEvalInput(ctx, node, 2), {1, 1, 1, kTokens}) &&
                                HasShape(GetEvalInput(ctx, node, 3), {}) &&
                                HasShape(GetEvalOutput(ctx, node, 0), {1, kHeads, kTokens, kTokens}));
        TF_LITE_ENSURE(ctx, ReadQuant(ctx, node, 0, true, &scores) &&
                                ReadQuant(ctx, node, 1, true, &scale) &&
                                ReadQuant(ctx, node, 2, true, &mask) &&
                                ReadQuant(ctx, node, 3, true, &epsilon) &&
                                ReadQuant(ctx, node, 0, false, &out));
        d.scale = MulParams(scores, scale, q[0]);
        d.mask = AddSubSquareParams(q[0], mask, q[1]);
        d.epsilon = AddSubSquareParams(q[1], epsilon, q[2]);
        TfLiteTensor softmax_in{}, softmax_out{};
        softmax_in.type = softmax_out.type = kTfLiteInt8;
        softmax_in.params = {q[2].scale, q[2].zero_point};
        softmax_out.params = {out.scale, out.zero_point};
        const TfLiteSoftmaxParams params{options["beta"].AsFloat()};
        TF_LITE_ENSURE_STATUS(CalculateSoftmaxParams(ctx, &softmax_in, &softmax_out,
                                                     &params, &d.softmax));
        return ctx->RequestScratchBufferInArena(ctx, kTokens, &d.scratch);
    }

    TfLiteStatus AttentionEval(TfLiteContext* ctx, TfLiteNode* node)
    {
        const auto& d = *static_cast<const AttentionData*>(node->user_data);
        const auto* scores = GetTensorData<int8_t>(GetEvalInput(ctx, node, 0));
        const int8_t scale = *GetTensorData<int8_t>(GetEvalInput(ctx, node, 1));
        const auto* mask = GetTensorData<int8_t>(GetEvalInput(ctx, node, 2));
        const int8_t epsilon = *GetTensorData<int8_t>(GetEvalInput(ctx, node, 3));
        auto* output = GetTensorData<int8_t>(GetEvalOutput(ctx, node, 0));
        auto* scratch = static_cast<int8_t*>(ctx->GetScratchBuffer(ctx, d.scratch));
        const RuntimeShape row_shape({1, kTokens});
        for (int row = 0; row < kHeads * kTokens; ++row, scores += kTokens, output += kTokens)
        {
            for (int i = 0; i < kTokens; ++i)
            {
                const int8_t scaled = Mul(scores[i], scale, d.scale);
                const int8_t masked = reference_integer_ops::AddFunc(scaled, mask[i], d.mask);
                scratch[i] = reference_integer_ops::AddFunc(masked, epsilon, d.epsilon);
            }
            reference_ops::Softmax(d.softmax, row_shape, scratch, row_shape, output);
        }
        return kTfLiteOk;
    }

    struct QkvData
    {
        FullyConnectedParams params[3];
        int scratch;
    };

    TfLiteStatus QkvPrepare(TfLiteContext* ctx, TfLiteNode* node)
    {
        auto options = flexbuffers::Map::EmptyMap();
        auto& d = *static_cast<QkvData*>(node->user_data);
        TF_LITE_ENSURE(ctx, NumInputs(node) == 7 && NumOutputs(node) == 3);
        TF_LITE_ENSURE(ctx, ReadOptions(node, &options));
        const auto activations = options["activation"].AsVector();
        TF_LITE_ENSURE(ctx, activations.size() == 3);
        TF_LITE_ENSURE(ctx, HasShape(GetEvalInput(ctx, node, 0), {1, kTokens, kWidth}));
        auto* micro = GetMicroContext(ctx);
        for (int i = 0; i < 3; ++i)
        {
            TF_LITE_ENSURE(ctx, HasShape(GetEvalInput(ctx, node, 1 + 2 * i), {kWidth, kWidth}) &&
                                    HasShape(GetEvalInput(ctx, node, 2 + 2 * i), {kWidth}) &&
                                    HasShape(GetEvalOutput(ctx, node, i), {1, kTokens, kWidth}));
            auto* input = micro->AllocateTempInputTensor(node, 0);
            auto* weights = micro->AllocateTempInputTensor(node, 1 + 2 * i);
            auto* bias = micro->AllocateTempInputTensor(node, 2 + 2 * i);
            auto* output = micro->AllocateTempOutputTensor(node, i);
            TF_LITE_ENSURE(ctx, input && weights && bias && output);
            TF_LITE_ENSURE(ctx, input->type == kTfLiteInt8 && weights->type == kTfLiteInt8 &&
                                    bias->type == kTfLiteInt32 && output->type == kTfLiteInt8 &&
                                    weights->params.zero_point == 0);
            OpDataFullyConnected op_data{};
            const auto activation = activations[i].AsInt32();
            TF_LITE_ENSURE(ctx, activation >= kTfLiteActNone && activation <= kTfLiteActRelu6);
            const auto status = CalculateOpDataFullyConnected(ctx,
                                                              static_cast<TfLiteFusedActivation>(activation), input->type,
                                                              input, weights, bias, output, &op_data);
            micro->DeallocateTempTfLiteTensor(output);
            micro->DeallocateTempTfLiteTensor(bias);
            micro->DeallocateTempTfLiteTensor(weights);
            micro->DeallocateTempTfLiteTensor(input);
            TF_LITE_ENSURE_STATUS(status);
            d.params[i] = FullyConnectedParamsQuantized(op_data);
        }
        return npu_gemm_enabled()
                   ? ctx->RequestScratchBufferInArena(ctx, kPackedQkvWords * sizeof(uint32_t) + 31, &d.scratch)
                   : kTfLiteOk;
    }

    TfLiteStatus QkvEval(TfLiteContext* ctx, TfLiteNode* node)
    {
        const auto& d = *static_cast<const QkvData*>(node->user_data);
        const auto* input = GetEvalInput(ctx, node, 0);
        const auto* activations = GetTensorData<int8_t>(input);
        uint32_t* packed = nullptr;
        if (npu_gemm_enabled())
        {
            const uintptr_t scratch = reinterpret_cast<uintptr_t>(ctx->GetScratchBuffer(ctx, d.scratch));
            packed = reinterpret_cast<uint32_t*>((scratch + 31) & ~uintptr_t{31});
            npu_pack_qkv_input(activations, packed);
        }
        for (int i = 0; i < 3; ++i)
        {
            const auto* weights = GetEvalInput(ctx, node, 1 + 2 * i);
            const auto* bias = GetEvalInput(ctx, node, 2 + 2 * i);
            auto* output = GetEvalOutput(ctx, node, i);
            if (packed)
            {
                TF_LITE_ENSURE(ctx, npu_qkv_projection_int8(d.params[i], GetTensorData<int8_t>(weights),
                                                            GetTensorData<int32_t>(bias), packed, GetTensorData<int8_t>(output)));
            }
            else
            {
                reference_integer_ops::FullyConnected(d.params[i], GetTensorShape(input),
                                                      activations, GetTensorShape(weights), GetTensorData<int8_t>(weights),
                                                      GetTensorShape(bias), GetTensorData<int32_t>(bias), GetTensorShape(output),
                                                      GetTensorData<int8_t>(output));
            }
        }
        return kTfLiteOk;
    }
} // namespace

namespace bert_fusion
{
    TfLiteRegistration RegisterLayerNorm()
    {
        return tflite::micro::RegisterOp(Init<LayerNormData>, LayerNormPrepare, LayerNormEval);
    }

    TfLiteRegistration RegisterAttention()
    {
        return tflite::micro::RegisterOp(Init<AttentionData>, AttentionPrepare, AttentionEval);
    }

    TfLiteRegistration RegisterQkv()
    {
        return tflite::micro::RegisterOp(Init<QkvData>, QkvPrepare, QkvEval);
    }
}
#endif
