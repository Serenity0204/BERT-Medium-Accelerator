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
        EwParams ew[6];
        int8_t* gamma_copy;   // word-aligned copies for the elementwise unit
        int8_t* beta_copy;
        bool use_ew;
    };

    // Elementwise-unit slots used by LayerNorm.
    enum LayerNormSlot
    {
        kLnSquare,
        kLnGain,
        kLnMulMean,
        kLnOffset,
        kLnMulX,
        kLnAdd,
    };

    // Sum of n INT8 values (n % 4 == 0, word-aligned), two 16-bit lanes at a time.
    int32_t SumInt8(const int8_t* data, int n)
    {
        const uint32_t* words = reinterpret_cast<const uint32_t*>(data);
        int32_t total = 0;
        for (int start = 0; start < n / 4; start += 128)
        {
            const int end = std::min(n / 4, start + 128);
            uint32_t lanes = 0;
            for (int i = start; i < end; ++i)
            {
                const uint32_t v = words[i] ^ 0x80808080u;
                lanes += (v & 0x00FF00FFu) + ((v >> 8) & 0x00FF00FFu);
            }
            total += static_cast<int32_t>((lanes & 0xFFFF) + (lanes >> 16)) - 128 * 4 * (end - start);
        }
        return total;
    }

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
        d.ew[kLnSquare] = ew_params_addsub(d.square, EwMode::SquaredDiff);
        d.ew[kLnGain] = ew_params_mul(d.gamma);
        d.ew[kLnMulMean] = ew_params_mul(d.mul_mean);
        d.ew[kLnOffset] = ew_params_addsub(d.subtract, EwMode::Sub);
        d.ew[kLnMulX] = ew_params_mul(d.mul_x);
        d.ew[kLnAdd] = ew_params_addsub(d.add, EwMode::Add);
        d.use_ew = true;
        for (const auto& e : d.ew) d.use_ew = d.use_ew && ew_supported(e);
        d.gamma_copy = static_cast<int8_t*>(ctx->AllocatePersistentBuffer(ctx, kWidth));
        d.beta_copy = static_cast<int8_t*>(ctx->AllocatePersistentBuffer(ctx, kWidth));
        TF_LITE_ENSURE(ctx, d.gamma_copy && d.beta_copy &&
                                (reinterpret_cast<uintptr_t>(d.gamma_copy) & 3) == 0 &&
                                (reinterpret_cast<uintptr_t>(d.beta_copy) & 3) == 0);
        std::copy_n(GetTensorData<int8_t>(GetEvalInput(ctx, node, 3)), kWidth, d.gamma_copy);
        std::copy_n(GetTensorData<int8_t>(GetEvalInput(ctx, node, 4)), kWidth, d.beta_copy);
        return ctx->RequestScratchBufferInArena(ctx, 5 * kWidth + 4, &d.scratch);
    }

    bool RowInverse(TfLiteContext* ctx, const LayerNormData& d, int8_t variance, int8_t epsilon,
                    int8_t* inverse)
    {
        const int32_t root_input = reference_integer_ops::AddFunc(variance, epsilon, d.epsilon) -
                                   d.with_epsilon.zero_point;
        if (root_input < 0) return false;
        *inverse = 127;
        if (root_input != 0)
        {
            constexpr int kShift = 20;
            int32_t multiplier;
            int shift;
            GetInvSqrtQuantizedMultiplierExp(root_input, kReverseShift, &multiplier, &shift);
            const int32_t scaled = MultiplyByQuantizedMultiplier(int32_t{1}, multiplier, shift + kShift);
            *inverse = Clamp(MultiplyByQuantizedMultiplier(scaled, d.rsqrt_multiplier,
                                                           d.rsqrt_shift - kShift) +
                             d.inverse.zero_point);
        }
        return true;
    }

    // LayerNorm with the per-element quantized steps on the elementwise unit.
    TfLiteStatus LayerNormEvalNpu(TfLiteContext* ctx, TfLiteNode* node)
    {
        const auto& d = *static_cast<const LayerNormData*>(node->user_data);
        const auto* input = GetTensorData<int8_t>(GetEvalInput(ctx, node, 0));
        const int8_t epsilon = *GetTensorData<int8_t>(GetEvalInput(ctx, node, 2));
        auto* output = GetTensorData<int8_t>(GetEvalOutput(ctx, node, 0));
        const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->GetScratchBuffer(ctx, d.scratch));
        auto* squares = reinterpret_cast<int8_t*>((base + 3) & ~uintptr_t{3});
        int8_t* gain = squares + kWidth;
        int8_t* mul_mean = gain + kWidth;
        int8_t* offset = mul_mean + kWidth;
        int8_t* mul_x = offset + kWidth;
        TF_LITE_ENSURE(ctx, ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 3) == 0);
        for (int i = 0; i < 6; ++i) ew_config(i, d.ew[i]);

        int gain_key = 1000, offset_key = -1;
        for (int row = 0; row < kTokens; ++row, input += kWidth, output += kWidth)
        {
            const int8_t mean = Mean(SumInt8(input, kWidth), d.x, d.mean);
            ew_run_scalar_b<kLnSquare>(input, mean, squares, kWidth);
            const int8_t variance = Mean(SumInt8(squares, kWidth), d.squared, d.variance);
            int8_t inverse;
            TF_LITE_ENSURE(ctx, RowInverse(ctx, d, variance, epsilon, &inverse));
            // gain depends on the row only through inverse, offset through (inverse, mean).
            if (inverse != gain_key)
            {
                ew_run_scalar_a<kLnGain>(inverse, d.gamma_copy, gain, kWidth);
                gain_key = inverse;
                offset_key = -1;
            }
            const int key = (static_cast<uint8_t>(inverse) << 8) | static_cast<uint8_t>(mean);
            if (key != offset_key)
            {
                ew_run_scalar_a<kLnMulMean>(mean, gain, mul_mean, kWidth);
                ew_run<kLnOffset>(d.beta_copy, mul_mean, offset, kWidth);
                offset_key = key;
            }
            ew_run<kLnMulX>(input, gain, mul_x, kWidth);
            ew_run<kLnAdd>(mul_x, offset, output, kWidth);
        }
        return kTfLiteOk;
    }

    TfLiteStatus LayerNormEval(TfLiteContext* ctx, TfLiteNode* node)
    {
        const auto& d = *static_cast<const LayerNormData*>(node->user_data);
        if (d.use_ew) return LayerNormEvalNpu(ctx, node);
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
        // Softmax tables indexed by max_in_row - x (0..255), built from the same
        // gemmlowp steps as reference_ops::Softmax. Entries past max_index are
        // below diff_min and contribute nothing.
        int32_t exp0[256];
        int32_t accum[256];
        int max_index;
    };

    void BuildSoftmaxTables(AttentionData& d)
    {
        using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, 5>;
        d.max_index = -1;
        for (int index = 0; index < 256; ++index)
        {
            const int32_t diff = -index;
            d.exp0[index] = 0;
            d.accum[index] = 0;
            if (diff < d.softmax.diff_min) continue;
            const int32_t rescaled = MultiplyByQuantizedMultiplierGreaterThanOne(
                diff, d.softmax.input_multiplier, d.softmax.input_left_shift);
            const auto e = exp_on_negative_values(FixedPointScaledDiff::FromRaw(rescaled));
            d.exp0[index] = e.raw();
            d.accum[index] = gemmlowp::Rescale<12>(e).raw();
            d.max_index = index;
        }
    }

    // SaturatingRoundingDoublingHighMul for non-negative operands.
    inline int32_t HighMulPositive(int32_t a, int32_t b)
    {
        const uint64_t ab = static_cast<uint64_t>(static_cast<uint32_t>(a)) * static_cast<uint32_t>(b);
        return static_cast<int32_t>((ab + (1u << 30)) >> 31);
    }

    inline int32_t RoundingShiftPositive(int32_t x, int e)
    {
        const int32_t mask = (int32_t{1} << e) - 1;
        return (x >> e) + ((x & mask) > (mask >> 1) ? 1 : 0);
    }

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
        BuildSoftmaxTables(d);
        return ctx->RequestScratchBufferInArena(ctx, kTokens, &d.scratch);
    }

    // Table-driven version of the fused scale, mask, epsilon and softmax steps.
    // Bit-exact with the reference: the pre-softmax value depends only on the
    // score and the column's mask value, and each softmax term only on the
    // distance from the row maximum.
    bool AttentionEvalTables(const AttentionData& d, const int8_t* scores, int8_t scale,
                             const int8_t* mask, int8_t epsilon, int8_t* output)
    {
        constexpr int kMaxClasses = 4;
        int8_t class_value[kMaxClasses];
        uint8_t column_class[kTokens];
        int classes = 0;
        for (int i = 0; i < kTokens; ++i)
        {
            int c = 0;
            while (c < classes && class_value[c] != mask[i]) ++c;
            if (c == classes)
            {
                if (classes == kMaxClasses) return false;
                class_value[classes++] = mask[i];
            }
            column_class[i] = c;
        }
        static int8_t pre[kMaxClasses][256];
        for (int c = 0; c < classes; ++c)
        {
            for (int v = -128; v < 128; ++v)
            {
                const int8_t scaled = Mul(static_cast<int8_t>(v), scale, d.scale);
                const int8_t masked = reference_integer_ops::AddFunc(scaled, class_value[c], d.mask);
                pre[c][v + 128] = reference_integer_ops::AddFunc(masked, epsilon, d.epsilon);
            }
        }

        // A class whose pre-softmax value does not depend on the score (padding
        // columns, typically) has one value for every column in it. Those columns
        // join max and sum as count * accum[max - value] and share one output, so
        // only the other columns are read per element. This is exact.
        bool class_const[kMaxClasses];
        int class_count[kMaxClasses] = {};
        for (int c = 0; c < classes; ++c)
        {
            class_const[c] = true;
            for (int v = 1; v < 256; ++v) class_const[c] = class_const[c] && pre[c][v] == pre[c][0];
        }
        uint8_t var_col[kTokens];
        int8_t var_pre_class[kTokens];
        int vars = 0;
        for (int i = 0; i < kTokens; ++i)
        {
            const int c = column_class[i];
            if (class_const[c])
                ++class_count[c];
            else
            {
                var_col[vars] = static_cast<uint8_t>(i);
                var_pre_class[vars++] = static_cast<int8_t>(c);
            }
        }

        static int8_t memo_value[256];
        static uint16_t memo_row[256];
        std::fill_n(memo_row, 256, 0xFFFF);
        auto softmax_out = [&](int k, int row, int32_t shifted_scale, int exponent) -> int8_t {
            if (memo_row[k] != row)
            {
                int8_t out = -128;
                if (k <= d.max_index)
                {
                    const int32_t v = RoundingShiftPositive(HighMulPositive(shifted_scale, d.exp0[k]),
                                                            exponent) - 128;
                    out = static_cast<int8_t>(std::min<int32_t>(127, std::max<int32_t>(-128, v)));
                }
                memo_value[k] = out;
                memo_row[k] = row;
            }
            return memo_value[k];
        };

        uint8_t index[kTokens];
        int8_t value[kTokens];
        for (int row = 0; row < kHeads * kTokens; ++row, scores += kTokens, output += kTokens)
        {
            int max_value = -128;
            for (int j = 0; j < vars; ++j)
            {
                value[j] = pre[var_pre_class[j]][scores[var_col[j]] + 128];
                max_value = std::max<int>(max_value, value[j]);
            }
            for (int c = 0; c < classes; ++c)
                if (class_const[c] && class_count[c]) max_value = std::max<int>(max_value, pre[c][0]);
            int32_t sum = 0;
            for (int j = 0; j < vars; ++j)
            {
                index[j] = static_cast<uint8_t>(max_value - value[j]);
                sum += d.accum[index[j]];
            }
            for (int c = 0; c < classes; ++c)
                if (class_const[c] && class_count[c]) sum += class_count[c] * d.accum[max_value - pre[c][0]];
            int num_bits_over_unit;
            const int32_t shifted_scale = GetReciprocal(sum, 12, &num_bits_over_unit);
            const int exponent = num_bits_over_unit + 31 - 8;
            for (int j = 0; j < vars; ++j)
                output[var_col[j]] = softmax_out(index[j], row, shifted_scale, exponent);
            for (int c = 0; c < classes; ++c)
            {
                if (!class_const[c] || !class_count[c]) continue;
                const int8_t out = softmax_out(max_value - pre[c][0], row, shifted_scale, exponent);
                for (int i = 0; i < kTokens; ++i)
                    if (column_class[i] == c) output[i] = out;
            }
        }
        return true;
    }

    TfLiteStatus AttentionEval(TfLiteContext* ctx, TfLiteNode* node)
    {
        const auto& d = *static_cast<const AttentionData*>(node->user_data);
        const auto* scores = GetTensorData<int8_t>(GetEvalInput(ctx, node, 0));
        const int8_t scale = *GetTensorData<int8_t>(GetEvalInput(ctx, node, 1));
        const auto* mask = GetTensorData<int8_t>(GetEvalInput(ctx, node, 2));
        const int8_t epsilon = *GetTensorData<int8_t>(GetEvalInput(ctx, node, 3));
        auto* output = GetTensorData<int8_t>(GetEvalOutput(ctx, node, 0));
        if (AttentionEvalTables(d, scores, scale, mask, epsilon, output)) return kTfLiteOk;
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
        return kTfLiteOk;
    }

    NpuGemm QkvGemm(const FullyConnectedParams& p, const int8_t* x, const int8_t* w,
                    const int32_t* bias, int8_t* out)
    {
        NpuGemm g{};
        g.x = x;
        g.x_stride = kWidth;
        g.w = w;
        g.w_stride = kWidth;
        g.bias = bias;
        g.out = out;
        g.out_stride = kWidth;
        g.T = kTokens;
        g.K = kWidth;
        g.N = kWidth;
        g.x_offset = p.input_offset;
        g.w_offset = p.weights_offset;
        g.multiplier = p.output_multiplier;
        g.shift = p.output_shift;
        g.out_offset = p.output_offset;
        g.act_min = p.quantized_activation_min;
        g.act_max = p.quantized_activation_max;
        return g;
    }

    TfLiteStatus QkvEval(TfLiteContext* ctx, TfLiteNode* node)
    {
        const auto& d = *static_cast<const QkvData*>(node->user_data);
        const auto* input = GetEvalInput(ctx, node, 0);
        const auto* activations = GetTensorData<int8_t>(input);
        if (npu_gemm_enabled())
        {
            NpuGemm g[3];
            bool supported = true;
            for (int i = 0; i < 3; ++i)
            {
                g[i] = QkvGemm(d.params[i], activations,
                               GetTensorData<int8_t>(GetEvalInput(ctx, node, 1 + 2 * i)),
                               GetTensorData<int32_t>(GetEvalInput(ctx, node, 2 + 2 * i)),
                               GetTensorData<int8_t>(GetEvalOutput(ctx, node, i)));
                supported = supported && npu_gemm_supported(g[i]);
            }
            if (supported)
            {
                // One X load serves all three projections.
                npu_cache_clean();
                for (int i = 0; i < 3; ++i) npu_gemm_issue(g[i], i > 0);
                const bool ok = npu_wait();
                for (int i = 0; i < 3; ++i) npu_cache_invalidate(g[i].out, kTokens * kWidth);
                TF_LITE_ENSURE(ctx, ok);
                return kTfLiteOk;
            }
        }
        for (int i = 0; i < 3; ++i)
        {
            const auto* weights = GetEvalInput(ctx, node, 1 + 2 * i);
            const auto* bias = GetEvalInput(ctx, node, 2 + 2 * i);
            auto* output = GetEvalOutput(ctx, node, i);
            reference_integer_ops::FullyConnected(d.params[i], GetTensorShape(input),
                                                  activations, GetTensorShape(weights), GetTensorData<int8_t>(weights),
                                                  GetTensorShape(bias), GetTensorData<int32_t>(bias), GetTensorShape(output),
                                                  GetTensorData<int8_t>(output));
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
