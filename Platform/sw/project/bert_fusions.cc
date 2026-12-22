#include "bert_fusions.h"

#ifdef TFLM_MODEL_ENABLED
#include <algorithm>
#include <cmath>
#include <new>
#ifdef NPU_HOST_EMU
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" unsigned long long npu_emu_cycles_ull(void);
#endif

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
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/softmax.h"

// Optional per-phase profile of the encoder layers (build with
// APP_DEFINES=-DBERT_PHASE_PROF=1). Each probe waits for the NPU, so the
// total runs a little slower than without it.
#ifdef BERT_PHASE_PROF
#include <cstdio>
#include "perf.h"
namespace {
    uint64_t g_phase[16];
    uint64_t g_phase_t;
    int g_phase_runs;
    void PhaseStart() { npu_wait_flags(); g_phase_t = perf_get_mcycle64(); }
    void Phase(int i)
    {
        npu_wait_flags();
        const uint64_t t = perf_get_mcycle64();
        g_phase[i] += t - g_phase_t;
        g_phase_t = t;
    }
    void PhaseReport()
    {
        static const char* const names[16] = {"prep", "deg V", "deg PV+O", "add1", "smx tables", "QKV",
                                               "scores", "softmax", "ctx+O", "LN1", "FFN1", "FFN2",
                                               "add2", "LN2", "", ""};
        ++g_phase_runs;
        printf("phase profile (cycles per inference, %d runs)\n", g_phase_runs);
        for (int i = 0; i < 14; ++i)
            printf("  %-11s %10lu\n", names[i], static_cast<unsigned long>(g_phase[i] / g_phase_runs));
    }
}
#define PHASE_START() PhaseStart()
#define PHASE(i) Phase(i)
#else
#define PHASE_START() do {} while (0)
#define PHASE(i) do {} while (0)
#endif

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

    // Constants of the row unit's fast LayerNorm path (npu_mq, tables 10 and 11).
    struct LnFast
    {
        bool on;            // every constant is proven equal to the TFLite arithmetic
        uint32_t reg[15];   // table 10, entries 0..14
        uint32_t sb[128];   // table 11
    };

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
        // Row-unit tables (see npu_row.v): thresholds of the two Mean steps and
        // the inverse root per variance, indexed by int8 value + 128.
        int32_t* mean_thr;
        int32_t* var_thr;
        uint16_t* inv_lut;
        bool use_row;
        int8_t epsilon_value;   // epsilon the inverse table was built for
        LnFast fast;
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

    void BuildRowTables(TfLiteContext* ctx, LayerNormData& d, int8_t epsilon);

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
        const auto* epsilon_data = GetTensorData<int8_t>(GetEvalInput(ctx, node, 2));
        d.use_row = d.use_ew && epsilon_data != nullptr;
        if (d.use_row)
        {
            d.mean_thr = static_cast<int32_t*>(ctx->AllocatePersistentBuffer(ctx, 256 * sizeof(int32_t)));
            d.var_thr = static_cast<int32_t*>(ctx->AllocatePersistentBuffer(ctx, 256 * sizeof(int32_t)));
            d.inv_lut = static_cast<uint16_t*>(ctx->AllocatePersistentBuffer(ctx, 256 * sizeof(uint16_t)));
            TF_LITE_ENSURE(ctx, d.mean_thr && d.var_thr && d.inv_lut);
            d.epsilon_value = *epsilon_data;
            BuildRowTables(ctx, d, d.epsilon_value);
        }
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

    // thr[v + 128] = smallest sum with Mean(sum) >= v. Mean is monotonic in the
    // sum, so the row unit's binary search over thr gives Mean exactly.
    void MeanThresholds(Quant in, Quant out, int32_t* thr)
    {
        constexpr int32_t kMinSum = -128 * kWidth, kMaxSum = 127 * kWidth;
        constexpr int32_t kNever = (1 << 17) - 1;
        thr[0] = -(1 << 17);
        int32_t floor_sum = kMinSum;
        const int top = Mean(kMaxSum, in, out);
        for (int idx = 1; idx < 256; ++idx)
        {
            const int v = idx - 128;
            if (top < v)
            {
                thr[idx] = kNever;
                continue;
            }
            int32_t lo = floor_sum, hi = kMaxSum;
            while (lo < hi)
            {
                const int32_t mid = lo + (hi - lo) / 2;
                if (Mean(mid, in, out) >= v)
                    hi = mid;
                else
                    lo = mid + 1;
            }
            thr[idx] = lo;
            floor_sum = lo;
        }
    }

    // The fast path replaces TFLite's two roundings by floor((z * m + C) / 2^s)
    // with a 24-bit m. TFLite's function and the hardware's are both monotonic
    // in z (the product for a MUL, |d| for the square), so they are equal on
    // [lo, hi] when, for each output v, the hardware reaches v exactly where the
    // reference first does. That bounds C; an empty interval means no proof.

    // first[v - v_min] = smallest z in [lo, hi] with f(z) >= v, else hi + 1.
    template <typename F>
    void FirstReaching(F f, int32_t lo, int32_t hi, int v_min, int v_max, int32_t* first)
    {
        for (int v = v_min; v <= v_max; ++v)
        {
            int32_t a = lo, b = hi + 1;
            while (a < b)
            {
                const int32_t mid = a + (b - a) / 2;
                if (f(mid) >= v)
                    b = mid;
                else
                    a = mid + 1;
            }
            first[v - v_min] = a;
        }
    }

    // Narrows [*cl, *ch] to the C with floor((g(z) + C) / 2^s) == f(z) on [lo, hi]
    // (g: the hardware's scaled operand, non-decreasing).
    template <typename G>
    bool BoundC(G g, int32_t lo, int32_t hi, int v_min, int v_max, const int32_t* first, int s,
                int64_t* cl, int64_t* ch)
    {
        for (int v = v_min; v <= v_max; ++v)
        {
            const int32_t z = first[v - v_min];
            const int64_t at = static_cast<int64_t>(v) * (int64_t{1} << s);
            if (z <= hi) *cl = std::max(*cl, at - g(z));
            if (z > lo) *ch = std::min(*ch, at - g(z - 1) - 1);
        }
        return *cl <= *ch;
    }

    constexpr int kMTries[] = {0, 1, -1, 2, -2, 3, -3};

    // Unit M for one MUL slot: m, C (negative products use C - 2^24) and s - 27.
    bool SolveMul(const EwParams& e, int32_t* first, uint32_t* m_out, int64_t* c_out, int* sel, int64_t* slack)
    {
        const int ro = -e.out_shift;
        if (e.mode != EwMode::Mul || ro < 3 || ro > 18 || e.out_multiplier < (1 << 30) || e.act_min != -128 ||
            e.act_max != 127 || e.a_offset < -127 || e.a_offset > 128 || e.b_offset < -127 || e.b_offset > 128)
            return false;
        const int32_t ends[4] = {(-128 + e.a_offset) * (-128 + e.b_offset), (-128 + e.a_offset) * (127 + e.b_offset),
                                 (127 + e.a_offset) * (-128 + e.b_offset), (127 + e.a_offset) * (127 + e.b_offset)};
        const int32_t lo = *std::min_element(ends, ends + 4), hi = *std::max_element(ends, ends + 4);
        auto f = [&](int32_t p) {
            return static_cast<int>(Clamp(MultiplyByQuantizedMultiplier(p, e.out_multiplier, e.out_shift) + e.out_offset));
        };
        FirstReaching(f, lo, hi, -127, 127, first);
        const int s = ro + 24;
        constexpr int64_t kHalf = int64_t{1} << 24;   // added for a product >= 0
        constexpr int64_t kNone = int64_t{1} << 62;
        for (int step : kMTries)
        {
            const int64_t m = ((static_cast<int64_t>(e.out_multiplier) + 64) >> 7) + step;
            if (m >= (1 << 24)) continue;
            auto g = [&](int32_t p) { return p * m + (p >= 0 ? kHalf : 0); };
            int64_t cl = -kNone, ch = kNone;
            if (!BoundC(g, lo, hi, -127, 127, first, s, &cl, &ch)) continue;
            const int64_t neg = cl == -kNone ? ch : ch == kNone ? cl : cl + (ch - cl) / 2;
            const int64_t pos = neg + kHalf;
            // the two differ in bits [39:24] only
            if ((neg >> 40) != (pos >> 40) || neg < -(int64_t{1} << 46) || pos > (int64_t{1} << 46)) continue;
            *m_out = static_cast<uint32_t>(m);
            *c_out = pos;
            *sel = s - 27;
            *slack = ch - cl;
            return true;
        }
        return false;
    }

    // The Q lanes for the squared-difference slot (sb[mean + 128] filled here).
    bool SolveSquare(const EwParams& e, int32_t* first, LnFast& fast, int64_t* slack)
    {
        const int ro = -e.out_shift;
        if (e.mode != EwMode::SquaredDiff || e.left_shift != 7 || e.a_multiplier != (1 << 30) || e.a_shift != 0 ||
            e.out_offset != -128 || e.act_min != -128 || e.act_max != 127 || ro < 16 || ro > 23 ||
            e.out_multiplier < (1 << 30) || e.a_offset < -127 || e.a_offset > 128 || e.b_offset < -127 ||
            e.b_offset > 128 || e.b_shift > 0)
            return false;
        int32_t sb_min = INT32_MAX, sb_max = INT32_MIN;
        for (int i = 0; i < 256; ++i)
        {
            const int32_t sb = MultiplyByQuantizedMultiplier((i - 128 + e.b_offset) * 128, e.b_multiplier, e.b_shift);
            if (sb < -16320 || sb > 16320) return false;   // |d| < 2^15
            sb_min = std::min(sb_min, sb);
            sb_max = std::max(sb_max, sb);
            const uint32_t half = static_cast<uint32_t>(sb) & 0xFFFF;
            if (i & 1)
                fast.sb[i >> 1] |= half << 16;
            else
                fast.sb[i >> 1] = half;
        }
        const int32_t dmax = std::max((127 + e.a_offset) * 64 - sb_min, sb_max - (-128 + e.a_offset) * 64);
        auto f = [&](int32_t d) {
            return static_cast<int>(std::min<int32_t>(
                255, MultiplyByQuantizedMultiplier(d * d, e.out_multiplier, e.out_shift)));
        };
        FirstReaching(f, 0, dmax, 1, 255, first);
        const int s = ro + 24;
        for (int step : kMTries)
        {
            const int64_t m = ((static_cast<int64_t>(e.out_multiplier) + 64) >> 7) + step;
            if (m >= (1 << 24)) continue;
            auto g = [&](int32_t d) { return static_cast<int64_t>(d) * d * m; };
            int64_t cl = 0, ch = (int64_t{1} << 47) - 1;
            if (!BoundC(g, 0, dmax, 1, 255, first, s, &cl, &ch)) continue;
            const int64_t c = cl + (ch - cl) / 2;
            fast.reg[11] = static_cast<uint32_t>(m);
            fast.reg[12] = static_cast<uint32_t>(c);
            fast.reg[13] = static_cast<uint32_t>(c >> 32);
            fast.reg[14] = (static_cast<uint32_t>(s - 40) << 16) | (static_cast<uint32_t>(e.a_offset) & 0x3FF);
            *slack = ch - cl;
            return true;
        }
        return false;
    }

    // Table 10 and 11 contents of one LayerNorm; on = false leaves it on the
    // plain pass sequence.
    void BuildLnFast(LayerNormData& d)
    {
        static int32_t first[256];
        LnFast& fast = d.fast;
        fast.on = false;
#ifdef NPU_HOST_EMU
        if (getenv("NPU_LN_NO_FAST")) return;
#endif
        uint32_t m[2];
        int64_t c[2], slack[3];
        int sel[2];
        const EwParams* mul[2] = {&d.ew[kLnMulMean], &d.ew[kLnMulX]};
        bool ok = SolveSquare(d.ew[kLnSquare], first, fast, &slack[2]);
        for (int k = 0; k < 2 && ok; ++k) ok = SolveMul(*mul[k], first, &m[k], &c[k], &sel[k], &slack[k]);
        if (ok)
        {
            for (int k = 0; k < 2; ++k)
            {
                fast.reg[k] = m[k];
                fast.reg[2 + 2 * k] = static_cast<uint32_t>(c[k]);
                fast.reg[3 + 2 * k] = static_cast<uint32_t>(c[k] >> 32);
                fast.reg[6 + k] = static_cast<uint32_t>((c[k] - (int64_t{1} << 24)) >> 24) & 0xFFFF;
                fast.reg[8 + k] = ((static_cast<uint32_t>(mul[k]->b_offset) & 0x3FF) << 16) |
                                  (static_cast<uint32_t>(mul[k]->a_offset) & 0x3FF);
            }
            fast.reg[10] = static_cast<uint32_t>(sel[0] | (sel[1] << 4));
        }
        fast.on = ok;
#ifdef NPU_HOST_EMU
        if (getenv("NPU_EMU_VERBOSE"))
        {
            if (ok)
                fprintf(stderr, "ln fast: on, C interval widths %lld %lld %lld\n", static_cast<long long>(slack[0]),
                        static_cast<long long>(slack[1]), static_cast<long long>(slack[2]));
            else
                fprintf(stderr, "ln fast: off\n");
        }
#endif
    }

    // Row-unit tables and EW slots 0..5 for one LayerNorm. The NPU must be idle
    // (table writes are not queued).
    void LoadLn(const LayerNormData& d)
    {
        for (int i = 0; i < 6; ++i) ew_config(i, d.ew[i]);
        for (int i = 0; i < 256; ++i)
        {
            npu_row_table(kRowMeanThr, i, static_cast<uint32_t>(d.mean_thr[i]) & 0x3FFFF);
            npu_row_table(kRowVarThr, i, static_cast<uint32_t>(d.var_thr[i]) & 0x3FFFF);
            npu_row_table(kRowInv, i, d.inv_lut[i]);
        }
        const auto* gamma = reinterpret_cast<const uint32_t*>(d.gamma_copy);
        const auto* beta = reinterpret_cast<const uint32_t*>(d.beta_copy);
        for (int i = 0; i < kWidth / 4; ++i)
        {
            npu_row_table(kRowGamma, i, gamma[i]);
            npu_row_table(kRowBeta, i, beta[i]);
        }
        if (d.fast.on)
        {
            for (int i = 0; i < 128; ++i) npu_row_table(kRowLnSb, i, d.fast.sb[i]);
            for (int i = 0; i < 15; ++i) npu_row_table(kRowLnFast, i, d.fast.reg[i]);
        }
        npu_row_table(kRowLnFast, 15, d.fast.on ? 1 : 0);
    }

    void BuildRowTables(TfLiteContext* ctx, LayerNormData& d, int8_t epsilon)
    {
        BuildLnFast(d);
        MeanThresholds(d.x, d.mean, d.mean_thr);
        MeanThresholds(d.squared, d.variance, d.var_thr);
        for (int v = -128; v < 128; ++v)
        {
            int8_t inverse;
            d.inv_lut[v + 128] = RowInverse(ctx, d, static_cast<int8_t>(v), epsilon, &inverse)
                                     ? static_cast<uint16_t>(0x100 | static_cast<uint8_t>(inverse))
                                     : 0;
        }
    }

    // Whole LayerNorm on the NPU row unit. False if the row unit flagged an
    // error (an invalid inverse entry); the caller then recomputes in software.
    bool LayerNormEvalRow(const LayerNormData& d, const int8_t* input, int8_t* output)
    {
        if (((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 3) != 0) return false;
        LoadLn(d);
        npu_cache_clean();
        if (!npu_row_ln_issue(input, kWidth, output, kWidth, kTokens, kWidth / 4)) return false;
        const uint32_t flags = npu_wait_flags();
        npu_cache_invalidate(output, kTokens * kWidth);
        return flags == 0;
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
        if (d.use_row && *GetTensorData<int8_t>(GetEvalInput(ctx, node, 2)) == d.epsilon_value &&
            LayerNormEvalRow(d, GetTensorData<int8_t>(GetEvalInput(ctx, node, 0)),
                             GetTensorData<int8_t>(GetEvalOutput(ctx, node, 0))))
            return kTfLiteOk;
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
    // Columns grouped by mask value (at most kMaxClasses groups); pre[c][score + 128]
    // is the softmax input after scale, mask and epsilon for a column of class c.
    constexpr int kMaxClasses = 4;
    struct AttentionPre
    {
        int classes;
        uint8_t column_class[kTokens];
        int8_t pre[kMaxClasses][256];
    };

    bool BuildAttentionPre(const AttentionData& d, int8_t scale, const int8_t* mask, int8_t epsilon,
                           AttentionPre& p)
    {
        int8_t class_value[kMaxClasses];
        p.classes = 0;
        for (int i = 0; i < kTokens; ++i)
        {
            int c = 0;
            while (c < p.classes && class_value[c] != mask[i]) ++c;
            if (c == p.classes)
            {
                if (p.classes == kMaxClasses) return false;
                class_value[p.classes++] = mask[i];
            }
            p.column_class[i] = c;
        }
        for (int c = 0; c < p.classes; ++c)
        {
            for (int v = -128; v < 128; ++v)
            {
                const int8_t scaled = Mul(static_cast<int8_t>(v), scale, d.scale);
                const int8_t masked = reference_integer_ops::AddFunc(scaled, class_value[c], d.mask);
                p.pre[c][v + 128] = reference_integer_ops::AddFunc(masked, epsilon, d.epsilon);
            }
        }
        return true;
    }

    // All heads on the NPU row unit (see npu_row.v, SMX job).
    bool AttentionEvalRow(const AttentionData& d, const AttentionPre& p, const int8_t* scores, int8_t* output)
    {
        if (!npu_gemm_enabled()) return false;
        for (int i = 0; i < kTokens; ++i) npu_row_table(kRowClass, i, p.column_class[i]);
        for (int c = 0; c < p.classes; ++c)
            for (int v = 0; v < 256; ++v)
                npu_row_table(kRowPre, c * 256 + v, static_cast<uint8_t>(p.pre[c][v]));
        for (int k = 0; k < 256; ++k)
        {
            npu_row_table(kRowExp0, k, static_cast<uint32_t>(d.exp0[k]));
            npu_row_table(kRowAccum, k, static_cast<uint32_t>(d.accum[k]));
        }
        npu_cache_clean();
        for (int h = 0; h < kHeads; ++h)
            npu_row_smx_issue(scores + h * kTokens * kTokens, kTokens, output + h * kTokens * kTokens, kTokens,
                              kTokens, kTokens);
        const uint32_t flags = npu_wait_flags();
        npu_cache_invalidate(output, kHeads * kTokens * kTokens);
        return flags == 0;
    }

    bool AttentionEvalTables(const AttentionData& d, const AttentionPre& p, const int8_t* scores,
                             int8_t* output)
    {
        const int classes = p.classes;
        const uint8_t* column_class = p.column_class;
        const auto& pre = p.pre;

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
        static AttentionPre pre;
        if (BuildAttentionPre(d, scale, mask, epsilon, pre))
        {
            if (AttentionEvalRow(d, pre, scores, output)) return kTfLiteOk;
            if (AttentionEvalTables(d, pre, scores, output)) return kTfLiteOk;
        }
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
    // =====================================================================
    // Whole encoder layer and embedding (BertLayerInt8, BertEmbedInt8).
    //
    // Exact shortcuts, valid for any input (see README):
    //  * Rows: a key column whose softmax term is exactly zero for every row
    //    contributes nothing and gets probability 0 (int8 -128). With the
    //    attention mask, all columns past the last unmasked one qualify, so
    //    only the first L tokens are computed. L is checked per layer from the
    //    pre-softmax tables and the actual mask values.
    //  * Degenerate attention: when the scale MUL maps every int8 score to one
    //    value, each softmax row depends only on the mask. Q, K and the scores
    //    are then unused, every row of P is the same, so P.V and the output
    //    projection are one row, added to every residual row.
    //  * The last layer feeds only row 0 to the STRIDED_SLICE ([CLS]); after its
    //    K and V, it computes row 0 only.
    // =====================================================================

    constexpr int kMaxLayers = 16;
    constexpr int kFfn = 4 * kWidth;
    int g_rows = kTokens;   // active rows of the current invoke (set by the embedding)

    struct LayerData
    {
        FullyConnectedParams fc[6];   // q k v o f1 f2
        FullyConnectedParams bmm1, bmm2;
        ArithmeticParams add1, add2;
        EwParams ew_add1, ew_add2;
        AttentionData attn;
        LayerNormData ln1, ln2;
        int8_t scale_const, eps_const;
        bool degenerate, cls_only;
        bool ffn_skip;   // FFN1's output zero point cancels FFN2's input offset
        bool f2_kmajor;  // FFN2's weights are stored [K][N]: the NPU fetches only the kept k
        const int8_t* w2b;   // FFN2's weights per 16-column block [N/16][K][16], or null
        int index;
        // Pre-softmax value per (mask value, score), both + 128, and its range per mask value.
        int8_t* pre;
        int8_t pmin[256], pmax[256];
        bool pmono[256];   // pre row of this mask value is non-decreasing in the score
    };
    LayerData* g_layers[kMaxLayers];

    // FFN2 weights re-laid out at prepare time from [K][N] to [N/16][K][16]:
    // one block's kept rows are then runs of contiguous 16-byte rows, which
    // the NPU fetches in single bursts. Filled once per source tensor.
    constexpr int kBlockedLayers = 8;
    alignas(4096) int8_t g_w2_blocked[kBlockedLayers][kFfn * kWidth];
    const int8_t* g_w2_source[kBlockedLayers];

    const int8_t* BlockedW2(const int8_t* w)
    {
        int slot = 0;
        while (slot < kBlockedLayers && g_w2_source[slot] && g_w2_source[slot] != w) ++slot;
        if (slot == kBlockedLayers) return nullptr;
        int8_t* dst = g_w2_blocked[slot];
        if (g_w2_source[slot] != w)
        {
            for (int j = 0; j < kWidth / 16; ++j)
                for (int k = 0; k < kFfn; ++k)
                    memcpy(dst + (j * kFfn + k) * 16, w + k * kWidth + 16 * j, 16);
            g_w2_source[slot] = w;
            npu_cache_clean();
        }
        return dst;
    }
    int g_layer_count;
    bool g_eval_since_prepare;   // an Eval ran after the last LayerPrepare

    struct EmbedData
    {
        ArithmeticParams add;
        EwParams ew_add;
        LayerNormData ln;
    };

    bool ReadQuantKey(const flexbuffers::Map& map, const char* key, Quant* quant, size_t n)
    {
        const auto values = map[key].AsVector();
        if (values.size() != 2 * n) return false;
        for (size_t i = 0; i < n; ++i)
        {
            quant[i] = {values[2 * i].AsFloat(), values[2 * i + 1].AsInt32()};
            if (!(quant[i].scale > 0) || quant[i].zero_point < -128 || quant[i].zero_point > 127) return false;
        }
        return true;
    }

    TfLiteTensor* Temp(TfLiteContext* ctx, TfLiteNode* node, int index, bool output)
    {
        auto* micro = GetMicroContext(ctx);
        return output ? micro->AllocateTempOutputTensor(node, index) : micro->AllocateTempInputTensor(node, index);
    }
    void Free(TfLiteContext* ctx, TfLiteTensor* t)
    {
        if (t) GetMicroContext(ctx)->DeallocateTempTfLiteTensor(t);
    }

    // FullyConnected parameters exactly as the TFLM kernel computes them.
    TfLiteStatus FcParams(TfLiteContext* ctx, TfLiteNode* node, int in, bool in_is_output, int w, int b, int out,
                          int activation, FullyConnectedParams* p)
    {
        TfLiteTensor* input = Temp(ctx, node, in, in_is_output);
        TfLiteTensor* weights = Temp(ctx, node, w, false);
        TfLiteTensor* bias = Temp(ctx, node, b, false);
        TfLiteTensor* output = Temp(ctx, node, out, true);
        TfLiteStatus status = kTfLiteError;
        if (input && weights && bias && output && input->type == kTfLiteInt8 && weights->type == kTfLiteInt8 &&
            bias->type == kTfLiteInt32 && output->type == kTfLiteInt8 && weights->params.zero_point == 0 &&
            activation >= kTfLiteActNone && activation <= kTfLiteActRelu6)
        {
            OpDataFullyConnected op{};
            status = CalculateOpDataFullyConnected(ctx, static_cast<TfLiteFusedActivation>(activation), kTfLiteInt8,
                                                   input, weights, bias, output, &op);
            if (status == kTfLiteOk) *p = FullyConnectedParamsQuantized(op);
        }
        Free(ctx, output);
        Free(ctx, bias);
        Free(ctx, weights);
        Free(ctx, input);
        return status;
    }

    // BATCH_MATMUL parameters as the TFLM kernel computes them (no activation).
    TfLiteStatus BmmParams(TfLiteContext* ctx, TfLiteNode* node, int lhs, int rhs, int out, FullyConnectedParams* p)
    {
        TfLiteTensor* a = Temp(ctx, node, lhs, true);
        TfLiteTensor* b = Temp(ctx, node, rhs, true);
        TfLiteTensor* o = Temp(ctx, node, out, true);
        TfLiteStatus status = kTfLiteError;
        if (a && b && o)
        {
            double real = 0;
            status = GetQuantizedConvolutionMultipler(ctx, a, b, o, &real);
            *p = FullyConnectedParams{};
            QuantizeMultiplier(real, &p->output_multiplier, &p->output_shift);
            p->input_offset = -a->params.zero_point;
            p->weights_offset = -b->params.zero_point;
            p->output_offset = o->params.zero_point;
            p->quantized_activation_min = -128;
            p->quantized_activation_max = 127;
        }
        Free(ctx, o);
        Free(ctx, b);
        Free(ctx, a);
        return status;
    }

    // ADD parameters as the TFLM kernel computes them. Indices: {index, is_output}.
    TfLiteStatus AddParams(TfLiteContext* ctx, TfLiteNode* node, int in1, bool in1_out, int in2, bool in2_out,
                           int out, int activation, ArithmeticParams* p)
    {
        TfLiteTensor* a = Temp(ctx, node, in1, in1_out);
        TfLiteTensor* b = Temp(ctx, node, in2, in2_out);
        TfLiteTensor* o = Temp(ctx, node, out, true);
        TfLiteStatus status = kTfLiteError;
        if (a && b && o && a->type == kTfLiteInt8 && b->type == kTfLiteInt8 && o->type == kTfLiteInt8)
        {
            TfLiteAddParams params{static_cast<TfLiteFusedActivation>(activation), false};
            OpDataAdd data{};
            status = CalculateOpDataAdd(ctx, &params, a, b, o, &data);
            *p = ArithmeticParams{};
            p->left_shift = data.left_shift;
            p->input1_offset = data.input1_offset;
            p->input1_multiplier = data.input1_multiplier;
            p->input1_shift = data.input1_shift;
            p->input2_offset = data.input2_offset;
            p->input2_multiplier = data.input2_multiplier;
            p->input2_shift = data.input2_shift;
            p->output_offset = data.output_offset;
            p->output_multiplier = data.output_multiplier;
            p->output_shift = data.output_shift;
            p->quantized_activation_min = data.output_activation_min;
            p->quantized_activation_max = data.output_activation_max;
        }
        Free(ctx, o);
        Free(ctx, b);
        Free(ctx, a);
        return status;
    }

    // LayerNorm over one row-unit job. x: {index, is_output} of the input tensor.
    TfLiteStatus PrepareLn(TfLiteContext* ctx, TfLiteNode* node, int x, bool x_out, int first_param, int out,
                           const flexbuffers::Map& options, const char* key, LayerNormData& d)
    {
        Quant q[9], epsilon, gamma, beta, o;
        TF_LITE_ENSURE(ctx, ReadQuantKey(options, key, q, 9));
        TfLiteTensor* xt = Temp(ctx, node, x, x_out);
        TF_LITE_ENSURE(ctx, xt != nullptr);
        d.x = {xt->params.scale, xt->params.zero_point};
        Free(ctx, xt);
        const auto* axis = GetEvalInput(ctx, node, first_param);
        TF_LITE_ENSURE(ctx, HasShape(axis, {1}) && axis->type == kTfLiteInt32 && GetTensorData<int32_t>(axis));
        const int32_t last = GetTensorData<int32_t>(axis)[0];
        TF_LITE_ENSURE(ctx, last == -1 || last == 2);
        TF_LITE_ENSURE(ctx, HasShape(GetEvalInput(ctx, node, first_param + 1), {}) &&
                                HasShape(GetEvalInput(ctx, node, first_param + 2), {kWidth}) &&
                                HasShape(GetEvalInput(ctx, node, first_param + 3), {kWidth}));
        TF_LITE_ENSURE(ctx, ReadQuant(ctx, node, first_param + 1, true, &epsilon) &&
                                ReadQuant(ctx, node, first_param + 2, true, &gamma) &&
                                ReadQuant(ctx, node, first_param + 3, true, &beta) &&
                                ReadQuant(ctx, node, out, false, &o));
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
        d.add = AddSubSquareParams(q[6], q[8], o);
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
        TF_LITE_ENSURE(ctx, d.use_ew);
        d.gamma_copy = static_cast<int8_t*>(ctx->AllocatePersistentBuffer(ctx, kWidth));
        d.beta_copy = static_cast<int8_t*>(ctx->AllocatePersistentBuffer(ctx, kWidth));
        d.mean_thr = static_cast<int32_t*>(ctx->AllocatePersistentBuffer(ctx, 256 * sizeof(int32_t)));
        d.var_thr = static_cast<int32_t*>(ctx->AllocatePersistentBuffer(ctx, 256 * sizeof(int32_t)));
        d.inv_lut = static_cast<uint16_t*>(ctx->AllocatePersistentBuffer(ctx, 256 * sizeof(uint16_t)));
        TF_LITE_ENSURE(ctx, d.gamma_copy && d.beta_copy && d.mean_thr && d.var_thr && d.inv_lut &&
                                (reinterpret_cast<uintptr_t>(d.gamma_copy) & 3) == 0 &&
                                (reinterpret_cast<uintptr_t>(d.beta_copy) & 3) == 0);
        std::copy_n(GetTensorData<int8_t>(GetEvalInput(ctx, node, first_param + 2)), kWidth, d.gamma_copy);
        std::copy_n(GetTensorData<int8_t>(GetEvalInput(ctx, node, first_param + 3)), kWidth, d.beta_copy);
        const auto* eps = GetTensorData<int8_t>(GetEvalInput(ctx, node, first_param + 1));
        TF_LITE_ENSURE(ctx, eps != nullptr);   // constant epsilon: the inverse table is built for it
        d.epsilon_value = *eps;
        d.use_row = true;
        BuildRowTables(ctx, d, d.epsilon_value);
        return kTfLiteOk;
    }

    // LayerNorm of `rows` rows on the CPU, step for step as the reference kernel.
    bool LayerNormRowsCpu(TfLiteContext* ctx, const LayerNormData& d, const int8_t* input, int8_t* output,
                          int rows)
    {
        static int8_t squares[kWidth];
        for (int row = 0; row < rows; ++row, input += kWidth, output += kWidth)
        {
            int32_t sum = 0;
            for (int i = 0; i < kWidth; ++i) sum += input[i];
            const int8_t mean = Mean(sum, d.x, d.mean);
            for (int i = 0; i < kWidth; ++i) squares[i] = SquareDifference(input[i], mean, d.square);
            int32_t square_sum = 0;
            for (int i = 0; i < kWidth; ++i) square_sum += squares[i];
            const int8_t variance = Mean(square_sum, d.squared, d.variance);
            int8_t inverse;
            if (!RowInverse(ctx, d, variance, d.epsilon_value, &inverse)) return false;
            for (int i = 0; i < kWidth; ++i)
            {
                const int8_t gain = Mul(inverse, d.gamma_copy[i], d.gamma);
                const int8_t offset = Sub(d.beta_copy[i], Mul(mean, gain, d.mul_mean), d.subtract);
                output[i] = reference_integer_ops::AddFunc(Mul(input[i], gain, d.mul_x), offset, d.add);
            }
        }
        return true;
    }

    // LayerNorm of ADD(a[r], b[r]) on the row unit (EW slot `slot` holds the ADD),
    // without writing the sum. Row r of a is a_rows[r] when a_rows is given,
    // else a + r * a_stride; b and out rows are kWidth apart. When the row unit
    // reports an inverse-root entry it cannot use, the CPU computes the ADD into
    // `sum` and the LayerNorm from it.
    TfLiteStatus RunAddLn(TfLiteContext* ctx, const LayerNormData& d, const ArithmeticParams& add, int slot,
                          const int8_t* const* a_rows, const int8_t* a, int a_stride, const int8_t* b,
                          int8_t* sum, int8_t* output, int rows, bool tables_loaded = false,
                          bool x_small = false)
    {
        if (!tables_loaded) LoadLn(d);
        // The output rows also go to the NPU's X buffer: the next GEMM on them
        // skips its X load (npu_x_resident). With x_small they go to the small
        // buffer, for an ffx GEMM (not with gathered A rows).
        if (a_rows)
        {
            // gathered A rows: offsets from the lowest row address
            const int8_t* base = a_rows[0];
            for (int r = 1; r < rows; ++r) base = std::min(base, a_rows[r]);
            TF_LITE_ENSURE(ctx, rows <= 128);
            for (int r = 0; r < rows; ++r)
            {
                const uint32_t off = static_cast<uint32_t>(a_rows[r] - base);
                TF_LITE_ENSURE(ctx, off < (1u << 24) && (off & 3) == 0);
                npu_row_table(kRowAOffset, r, off);
            }
            TF_LITE_ENSURE(ctx, npu_row_add_ln_gather_issue(base, b, kWidth, output, kWidth, rows, kWidth / 4, slot, true));
        }
        else
        {
            TF_LITE_ENSURE(ctx, npu_row_add_ln_issue(a, a_stride, b, kWidth, output, kWidth, rows, kWidth / 4, slot, true, x_small));
        }
        const uint32_t flags = npu_wait_flags();
        TF_LITE_ENSURE(ctx, (flags & ~kNpuErrLnInverse) == 0);
        if (flags & kNpuErrLnInverse)
        {
            npu_x_forget();   // the forwarded rows are wrong; the CPU redoes them
            npu_cache_invalidate(b, static_cast<size_t>(rows) * kWidth);
            for (int r = 0; r < rows; ++r)
            {
                const int8_t* ar = a_rows ? a_rows[r] : a + r * a_stride;
                npu_cache_invalidate(ar, kWidth);
                reference_integer_ops::AddElementwise(kWidth, add, ar, b + r * kWidth, sum + r * kWidth);
            }
            TF_LITE_ENSURE(ctx, LayerNormRowsCpu(ctx, d, sum, output, rows));
            npu_cache_clean();
        }
        return kTfLiteOk;
    }

    TfLiteStatus PrepareAttention(TfLiteContext* ctx, TfLiteNode* node, const flexbuffers::Map& options,
                                  LayerData& L)
    {
        AttentionData& d = L.attn;
        Quant q[3], scores, scale, mask, epsilon, out;
        TF_LITE_ENSURE(ctx, ReadQuantKey(options, "attn_quant", q, 3));
        TF_LITE_ENSURE(ctx, ReadQuant(ctx, node, 4, false, &scores) && ReadQuant(ctx, node, 7, true, &scale) &&
                                ReadQuant(ctx, node, 8, true, &mask) && ReadQuant(ctx, node, 9, true, &epsilon) &&
                                ReadQuant(ctx, node, 5, false, &out));
        TF_LITE_ENSURE(ctx, HasShape(GetEvalInput(ctx, node, 7), {}) && HasShape(GetEvalInput(ctx, node, 9), {}) &&
                                HasShape(GetEvalInput(ctx, node, 8), {1, 1, 1, kTokens}));
        d.scale = MulParams(scores, scale, q[0]);
        d.mask = AddSubSquareParams(q[0], mask, q[1]);
        d.epsilon = AddSubSquareParams(q[1], epsilon, q[2]);
        TfLiteTensor softmax_in{}, softmax_out{};
        softmax_in.type = softmax_out.type = kTfLiteInt8;
        softmax_in.params = {q[2].scale, q[2].zero_point};
        softmax_out.params = {out.scale, out.zero_point};
        TF_LITE_ENSURE(ctx, out.zero_point == -128);
        const TfLiteSoftmaxParams params{options["beta"].AsFloat()};
        TF_LITE_ENSURE_STATUS(CalculateSoftmaxParams(ctx, &softmax_in, &softmax_out, &params, &d.softmax));
        BuildSoftmaxTables(d);
        const auto* scale_data = GetTensorData<int8_t>(GetEvalInput(ctx, node, 7));
        const auto* eps_data = GetTensorData<int8_t>(GetEvalInput(ctx, node, 9));
        TF_LITE_ENSURE(ctx, scale_data && eps_data);   // constants in this model
        L.scale_const = *scale_data;
        L.eps_const = *eps_data;
        const int8_t first = Mul(-128, L.scale_const, d.scale);
        L.degenerate = true;
        for (int v = -127; v < 128; ++v)
            L.degenerate = L.degenerate && Mul(static_cast<int8_t>(v), L.scale_const, d.scale) == first;
        // Pre-softmax tables for every mask value (Prepare time, not per inference).
        L.pre = static_cast<int8_t*>(ctx->AllocatePersistentBuffer(ctx, 256 * 256));
        TF_LITE_ENSURE(ctx, L.pre != nullptr);
        for (int m = 0; m < 256; ++m)
        {
            int8_t* row = L.pre + m * 256;
            int8_t lo = 127, hi = -128;
            bool mono = true;
            for (int v = -128; v < 128; ++v)
            {
                const int8_t scaled = Mul(static_cast<int8_t>(v), L.scale_const, d.scale);
                const int8_t masked = reference_integer_ops::AddFunc(scaled, static_cast<int8_t>(m - 128), d.mask);
                const int8_t pre = reference_integer_ops::AddFunc(masked, L.eps_const, d.epsilon);
                row[v + 128] = pre;
                if (v > -128 && pre < row[v + 127]) mono = false;
                lo = std::min(lo, pre);
                hi = std::max(hi, pre);
            }
            L.pmin[m] = lo;
            L.pmax[m] = hi;
            L.pmono[m] = mono;
        }
        return kTfLiteOk;
    }

    inline int MaskIndex(int8_t m) { return static_cast<uint8_t>(m) ^ 0x80; }

    // Smallest L such that every column >= L has an exactly zero softmax term in
    // every row (so its probability is -128 and P.V never needs it).
    int ActiveRows(LayerData& L, const int8_t* mask)
    {
        const int max_index = L.attn.max_index;
        if (max_index < 0) return kTokens;
        // One mask value everywhere: a row's max is at most pmax - pmin <= 0 <=
        // max_index above any column, so no column drops out.
        int same = 1;
        while (same < kTokens && mask[same] == mask[0]) ++same;
        if (same == kTokens) return kTokens;
        int8_t pmin[kTokens], pmax[kTokens];
        for (int j = 0; j < kTokens; ++j)
        {
            pmin[j] = L.pmin[MaskIndex(mask[j])];
            pmax[j] = L.pmax[MaskIndex(mask[j])];
        }
        int suffix_max[kTokens + 1];
        suffix_max[kTokens] = -100000;
        for (int j = kTokens - 1; j >= 0; --j) suffix_max[j] = std::max<int>(suffix_max[j + 1], pmax[j]);
        int row_floor = -100000;   // lower bound of every row's max over kept columns
        for (int rows = 1; rows <= kTokens; ++rows)
        {
            row_floor = std::max<int>(row_floor, pmin[rows - 1]);
            if (rows == kTokens || row_floor - suffix_max[rows] > max_index) return rows;
        }
        return kTokens;
    }

    // One softmax row from pre-softmax values (TFLM int8 softmax via the tables).
    void SoftmaxRow(const AttentionData& d, const int* value, int n, int8_t* out)
    {
        int max_value = -128;
        for (int j = 0; j < n; ++j) max_value = std::max(max_value, value[j]);
        int32_t sum = 0;
        for (int j = 0; j < n; ++j) sum += d.accum[max_value - value[j]];
        int num_bits_over_unit;
        const int32_t shifted_scale = GetReciprocal(sum, 12, &num_bits_over_unit);
        const int exponent = num_bits_over_unit + 31 - 8;
        for (int j = 0; j < n; ++j)
        {
            const int k = max_value - value[j];
            int8_t o = -128;
            if (k <= d.max_index)
            {
                const int32_t v = RoundingShiftPositive(HighMulPositive(shifted_scale, d.exp0[k]), exponent) - 128;
                o = static_cast<int8_t>(std::min<int32_t>(127, std::max<int32_t>(-128, v)));
            }
            out[j] = o;
        }
    }

    NpuGemm Gemm(const FullyConnectedParams& p, const int8_t* x, int xs, const int8_t* w, int ws, bool kmajor,
                 const int32_t* bias, int8_t* out, int os, int T, int K, int N)
    {
        NpuGemm g{};
        g.x = x;
        g.x_stride = xs;
        g.w = w;
        g.w_stride = ws;
        g.w_kmajor = kmajor;
        g.bias = bias;
        g.out = out;
        g.out_stride = os;
        g.T = T;
        g.K = K;
        g.N = N;
        g.x_offset = p.input_offset;
        g.w_offset = p.weights_offset;
        g.multiplier = p.output_multiplier;
        g.shift = p.output_shift;
        g.out_offset = p.output_offset;
        g.act_min = p.quantized_activation_min;
        g.act_max = p.quantized_activation_max;
        return g;
    }

    bool Issue(const NpuGemm& g, bool x_loaded = false)
    {
        if (!npu_gemm_supported(g)) return false;
        npu_gemm_issue(g, x_loaded);
        return true;
    }

    alignas(32) int8_t g_prob_row[128];   // degenerate attention: the one softmax row (CPU-written)

    TfLiteStatus LayerPrepare(TfLiteContext* ctx, TfLiteNode* node)
    {
        auto options = flexbuffers::Map::EmptyMap();
        auto& L = *static_cast<LayerData*>(node->user_data);
        TF_LITE_ENSURE(ctx, NumInputs(node) == 24 && NumOutputs(node) == 13);
        TF_LITE_ENSURE(ctx, ReadOptions(node, &options));
        TF_LITE_ENSURE(ctx, npu_gemm_enabled());
        TF_LITE_ENSURE(ctx, HasShape(GetEvalInput(ctx, node, 0), {1, kTokens, kWidth}) &&
                                HasShape(GetEvalOutput(ctx, node, 0), {1, kTokens, kWidth}) &&
                                HasShape(GetEvalOutput(ctx, node, 4), {1, kHeads, kTokens, kTokens}) &&
                                HasShape(GetEvalOutput(ctx, node, 5), {1, kHeads, kTokens, kTokens}) &&
                                HasShape(GetEvalOutput(ctx, node, 10), {1, kTokens, kFfn}));
        for (int i : {1, 2, 3, 6, 7, 8, 9, 11, 12})
            TF_LITE_ENSURE(ctx, GetEvalOutput(ctx, node, i)->dims->data[GetEvalOutput(ctx, node, i)->dims->size - 1] == kWidth);
        const auto qkv_act = options["qkv_act"].AsVector();
        TF_LITE_ENSURE(ctx, qkv_act.size() == 3);
        for (int i = 0; i < 3; ++i)
            TF_LITE_ENSURE_STATUS(FcParams(ctx, node, 0, false, 1 + 2 * i, 2 + 2 * i, 1 + i, qkv_act[i].AsInt32(), &L.fc[i]));
        TF_LITE_ENSURE_STATUS(FcParams(ctx, node, 6, true, 10, 11, 7, options["fo_act"].AsInt32(), &L.fc[3]));
        TF_LITE_ENSURE_STATUS(FcParams(ctx, node, 9, true, 16, 17, 10, options["f1_act"].AsInt32(), &L.fc[4]));
        TF_LITE_ENSURE_STATUS(FcParams(ctx, node, 10, true, 18, 19, 11, options["f2_act"].AsInt32(), &L.fc[5]));
        TF_LITE_ENSURE_STATUS(BmmParams(ctx, node, 1, 2, 4, &L.bmm1));
        TF_LITE_ENSURE_STATUS(BmmParams(ctx, node, 5, 3, 6, &L.bmm2));
        TF_LITE_ENSURE_STATUS(AddParams(ctx, node, 7, true, 0, false, 8, options["add1_act"].AsInt32(), &L.add1));
        TF_LITE_ENSURE_STATUS(AddParams(ctx, node, 11, true, 9, true, 12, options["add2_act"].AsInt32(), &L.add2));
        L.ew_add1 = ew_params_addsub(L.add1, EwMode::Add);
        L.ew_add2 = ew_params_addsub(L.add2, EwMode::Add);
        TF_LITE_ENSURE(ctx, ew_supported(L.ew_add1) && ew_supported(L.ew_add2));
        TF_LITE_ENSURE_STATUS(PrepareAttention(ctx, node, options, L));
        TF_LITE_ENSURE_STATUS(PrepareLn(ctx, node, 8, true, 12, 9, options, "ln1_quant", L.ln1));
        TF_LITE_ENSURE_STATUS(PrepareLn(ctx, node, 12, true, 20, 0, options, "ln2_quant", L.ln2));
        L.cls_only = options["cls_only"].AsInt32() != 0;
        L.ffn_skip = L.fc[4].output_offset == -L.fc[5].input_offset;
        L.f2_kmajor = options["f2_kmajor"].AsInt32() != 0;
        L.w2b = L.f2_kmajor ? BlockedW2(GetTensorData<int8_t>(GetEvalInput(ctx, node, 18))) : nullptr;
        {
            const TfLiteEvalTensor* w2 = GetEvalInput(ctx, node, 18);
            TF_LITE_ENSURE(ctx, w2->dims->size == 2 &&
                                    w2->dims->data[0] == (L.f2_kmajor ? kFfn : kWidth) &&
                                    w2->dims->data[1] == (L.f2_kmajor ? kWidth : kFfn));
        }
        // A new interpreter (the menu may build one per run) starts a new list.
        if (g_eval_since_prepare) g_layer_count = 0;
        g_eval_since_prepare = false;
        TF_LITE_ENSURE(ctx, g_layer_count < kMaxLayers);
        L.index = g_layer_count;
        g_layers[g_layer_count++] = &L;
        return kTfLiteOk;
    }

    TfLiteStatus LayerEval(TfLiteContext* ctx, TfLiteNode* node)
    {
        auto& L = *static_cast<LayerData*>(node->user_data);
        g_eval_since_prepare = true;
        const int rows = g_rows;
        const int R = L.cls_only ? 1 : rows;
        const auto* x = GetTensorData<int8_t>(GetEvalInput(ctx, node, 0));
        auto W = [&](int i) { return GetTensorData<int8_t>(GetEvalInput(ctx, node, i)); };
        auto B = [&](int i) { return GetTensorData<int32_t>(GetEvalInput(ctx, node, i)); };
        auto O = [&](int i) { return GetTensorData<int8_t>(GetEvalOutput(ctx, node, i)); };
        const auto* mask = GetTensorData<int8_t>(GetEvalInput(ctx, node, 8));
        int8_t *out = O(0), *q = O(1), *k = O(2), *v = O(3), *scores = O(4), *probs = O(5), *ctxv = O(6),
               *attn = O(7), *add1 = O(8), *ln1 = O(9), *ffn1 = O(10), *ffn2 = O(11), *add2 = O(12);
        constexpr int TT = kTokens * kTokens;

        PHASE_START();
        // Pre-softmax classes of the kept columns.
        int column_class[kTokens];
        for (int j = 0; j < rows; ++j) column_class[j] = MaskIndex(mask[j]);
        if (L.degenerate)
        {
            int value[kTokens];
            for (int j = 0; j < rows; ++j) value[j] = L.pre[column_class[j] * 256];
            SoftmaxRow(L.attn, value, rows, g_prob_row);
        }
        // The first layer writes back the whole D-cache: the CPU operators before
        // it may have left dirty lines over memory the NPU writes. Between layers
        // the CPU writes no NPU-visible memory except the softmax row (and the
        // LayerNorm fallback, which cleans after itself), so a whole-cache walk
        // there would only cost time (it also invalidates the I-cache).
        if (L.index == 0) npu_cache_clean();
        else if (L.degenerate) npu_cache_clean_range(g_prob_row, sizeof(g_prob_row));
        ew_config(6, L.ew_add1);
        ew_config(7, L.ew_add2);
        const FullyConnectedParams* fc = L.fc;
        // V is stored per 16-column block, [N/16][rows][16], so that P.V reads it
        // k-major in merged bursts. An unaligned tensor keeps the [rows][N] layout.
        const bool v_blocked = (reinterpret_cast<uintptr_t>(v) & 15) == 0;
        auto v_gemm = [&]() {
            NpuGemm g = Gemm(fc[2], x, kWidth, W(5), kWidth, false, B(6), v, v_blocked ? 16 : kWidth, rows, kWidth,
                             kWidth);
            if (v_blocked) g.out_block = rows * 16;
            return g;
        };
        // P.V over the N columns of V that start at column n0 (a multiple of 16).
        auto pv_gemm = [&](const int8_t* p, int ps, int n0, int8_t* dst, int T, int N) {
            NpuGemm g = Gemm(L.bmm2, p, ps, v + (v_blocked ? n0 * rows : n0), v_blocked ? 16 : kWidth, true, nullptr,
                             dst, kWidth, T, rows, N);
            if (v_blocked) g.w_block = rows * 16;
            return g;
        };
        PHASE(0);
        if (L.degenerate)
        {
            // V for the kept rows, one P.V row for all heads, one output projection row.
            TF_LITE_ENSURE(ctx, Issue(v_gemm(), npu_x_resident(x, kWidth, kWidth, rows)));
            // The issue returns with the last 16 commands of the V GEMM still
            // queued. Only GEMMs are queued, so the row unit is idle: load the
            // LayerNorm tables while they run.
            LoadLn(L.ln1);
            PHASE(1);
            TF_LITE_ENSURE(ctx, Issue(pv_gemm(g_prob_row, 128, 0, ctxv, 1, kWidth)));
            TF_LITE_ENSURE(ctx, Issue(Gemm(fc[3], ctxv, kWidth, W(10), kWidth, false, B(11), attn, kWidth, 1, kWidth, kWidth)));
            PHASE(2);
        }
        else
        {
            // Softmax table classes of the kept columns.
            int classes = 0;
            int used[kMaxClasses];
            int local[kTokens];
            for (int j = 0; j < rows; ++j)
            {
                int c = 0;
                while (c < classes && used[c] != column_class[j]) ++c;
                if (c == classes)
                {
                    TF_LITE_ENSURE(ctx, classes < kMaxClasses);   // the row unit holds 4 mask values
                    used[classes++] = column_class[j];
                }
                local[j] = c;
            }
            PHASE(4);
            // K and V for the kept rows, Q for the rows this layer outputs. Each
            // issue returns with the GEMM's last 16 commands still queued; the
            // softmax and LayerNorm tables are written meanwhile (no row job is
            // queued, so the row unit is idle).
            TF_LITE_ENSURE(ctx, Issue(Gemm(fc[1], x, kWidth, W(3), kWidth, false, B(4), k, kWidth, rows, kWidth, kWidth),
                                      npu_x_resident(x, kWidth, kWidth, rows)));
            for (int j = 0; j < rows; ++j) npu_row_table(kRowClass, j, local[j]);
            for (int c = 0; c < classes; ++c)
                for (int s = 0; s < 256; ++s)
                    npu_row_table(kRowPre, c * 256 + s, static_cast<uint8_t>(L.pre[used[c] * 256 + s]));
            for (int i = 0; i < 256; ++i)
            {
                npu_row_table(kRowExp0, i, static_cast<uint32_t>(L.attn.exp0[i]));
                npu_row_table(kRowAccum, i, static_cast<uint32_t>(L.attn.accum[i]));
            }
            TF_LITE_ENSURE(ctx, Issue(v_gemm(), true));
            LoadLn(L.ln1);
            TF_LITE_ENSURE(ctx, Issue(Gemm(fc[0], x, kWidth, W(1), kWidth, false, B(2), q, kWidth, R, kWidth, kWidth), R == rows));
            PHASE(5);
            for (int h = 0; h < kHeads; ++h)
                TF_LITE_ENSURE(ctx, Issue(Gemm(L.bmm1, q + 64 * h, kWidth, k + 64 * h, kWidth, false, nullptr,
                                               scores + h * TT, kTokens, R, 64, rows)));
            PHASE(6);
            // With every used pre row non-decreasing, the row unit takes the row max
            // from the largest score of each class while loading.
            bool mono = true;
            for (int c = 0; c < classes; ++c) mono = mono && L.pmono[used[c]];
            for (int h = 0; h < kHeads; ++h)
                TF_LITE_ENSURE(ctx, npu_row_smx_issue(scores + h * TT, kTokens, probs + h * TT, kTokens, R, rows, mono));
            PHASE(7);
            for (int h = 0; h < kHeads; ++h)
                TF_LITE_ENSURE(ctx, Issue(pv_gemm(probs + h * TT, kTokens, 64 * h, ctxv + 64 * h, R, 64)));
            TF_LITE_ENSURE(ctx, Issue(Gemm(fc[3], ctxv, kWidth, W(10), kWidth, false, B(11), attn, kWidth, R, kWidth, kWidth)));
            PHASE(8);
        }
        // The FFN pair can stay on chip (ffx): FFN1 reads LayerNorm 1's rows from
        // the small X buffer and leaves ffn1 in the big one, so ffn1 is neither
        // written to DDR nor loaded back (FFN2 is its only reader).
        static_assert(kFfn == 2048 && kWidth <= 512, "ffx buffer layout");
        const bool ffx = npu_ffx_supported() && L.ffn_skip && L.w2b && R <= 128;
        // Residual ADD + LayerNorm 1 in one row-unit job (tables loaded above).
        TF_LITE_ENSURE(ctx, npu_wait_flags() == 0);
        PHASE(3);
        TF_LITE_ENSURE_STATUS(RunAddLn(ctx, L.ln1, L.add1, 6, nullptr, attn, L.degenerate ? 0 : kWidth, x, add1,
                                       ln1, R, true, ffx));
        PHASE(9);
        const int w2s = L.f2_kmajor ? kWidth : kFfn;
        auto ffn2_gemm = [&](int K) {
            NpuGemm g = Gemm(fc[5], ffn1, kFfn, W(18), w2s, L.f2_kmajor, B(19), ffn2, kWidth, R, K, kWidth);
            if (L.w2b)
            {
                g.w = L.w2b;
                g.w_stride = 16;
                g.w_block = kFfn * 16;
            }
            return g;
        };
        // FFN. FFN1 records which of its columns are nonzero in some row; FFN2
        // then reads only those (the others contribute (zp + offset) * w = 0).
        const NpuGemm ffn1_gemm =
            Gemm(fc[4], ln1, kWidth, W(16), kWidth, false, B(17), ffn1, kFfn, R, kWidth, kFfn);
        // Not after the CPU redid LayerNorm 1: its rows are then only in DDR.
        if (ffx && npu_x_resident_small(ln1, kWidth, kWidth, R))
        {
            npu_ffx_record();
            TF_LITE_ENSURE(ctx, Issue(ffn1_gemm, true));
            PHASE(10);
            npu_ffx_apply(kFfn);
            TF_LITE_ENSURE(ctx, Issue(ffn2_gemm(kFfn), true));
        }
        else
        {
            if (L.ffn_skip) npu_kskip_record(true);
            TF_LITE_ENSURE(ctx, Issue(ffn1_gemm, npu_x_resident(ln1, kWidth, kWidth, R)));
            int kept = kFfn;
            if (L.ffn_skip)
            {
                npu_kskip_off();
                TF_LITE_ENSURE(ctx, npu_wait_flags() == 0);
                kept = npu_kskip_count();
            }
            PHASE(10);
            // FFN2 also skips, per group of 16 rows, the k where x + x_offset is
            // zero in all 16 rows (exact for any X; its X rows come from a LOAD_X).
            if (kept > 0 && kept < kFfn)
            {
                npu_kskip_apply(kFfn, true);
                TF_LITE_ENSURE(ctx, Issue(ffn2_gemm(kept)));
            }
            else
            {
                npu_group_skip_on();
                TF_LITE_ENSURE(ctx, Issue(ffn2_gemm(kFfn)));
            }
        }
        npu_kskip_off();
        // LayerNorm 2 tables, while FFN2 runs (no row job is queued).
        LoadLn(L.ln2);
        PHASE(11);
        // Residual ADD + LayerNorm 2.
        TF_LITE_ENSURE(ctx, npu_wait_flags() == 0);
        PHASE(12);
        TF_LITE_ENSURE_STATUS(RunAddLn(ctx, L.ln2, L.add2, 7, nullptr, ffn2, kWidth, ln1, add2, out, R, true));
        PHASE(13);
#ifdef BERT_PHASE_PROF
        if (L.index == g_layer_count - 1) PhaseReport();
        static bool benched = false;
        if (!benched)
        {
            // AXI microbenchmarks with this layer's tensors (results unused).
            benched = true;
            struct Case { const char* name; int T, K, N; bool km; int ws; };
            const Case cases[] = {
                {"T125 K512 N512 rowW", 125, 512, 512, false, kWidth},
                {"T16  K512 N512 rowW", 16, 512, 512, false, kWidth},
                {"T1   K512 N512 rowW", 1, 512, 512, false, kWidth},
                {"T1   K512 N512 kmW ", 1, 512, 512, true, kWidth},
                {"T125 K16  N512 rowW", 125, 16, 512, false, kWidth},
                {"T125 K512 N2048    ", 125, 512, 2048, false, kWidth},
            };
            for (const Case& c : cases)
            {
                NpuGemm g = Gemm(fc[2], ln1, kWidth, W(c.N == 2048 ? 16 : 5), c.ws, c.km, nullptr, ffn1, kFfn, c.T, c.K, c.N);
                npu_wait_flags();
                const uint64_t t0 = perf_get_mcycle64();
                Issue(g);
                npu_wait_flags();
                const uint64_t t1 = perf_get_mcycle64();
                printf("bench %s %lu cycles\n", c.name, static_cast<unsigned long>(t1 - t0));
            }
            for (int words : {128, 32, 8})
            {
                npu_wait_flags();
                const uint64_t t0 = perf_get_mcycle64();
                npu_row_ew_issue(ln1, words * 4, ln1, words * 4, ffn1, words * 4, 125, words, 7);
                npu_wait_flags();
                const uint64_t t1 = perf_get_mcycle64();
                printf("bench ew 125 rows x %d words %lu cycles\n", words, static_cast<unsigned long>(t1 - t0));
            }
        }
#endif
        // The CPU reads the last output next.
        if (L.cls_only || L.index == g_layer_count - 1) npu_cache_invalidate(out, R * kWidth);
        return kTfLiteOk;
    }

    TfLiteStatus EmbedPrepare(TfLiteContext* ctx, TfLiteNode* node)
    {
        auto options = flexbuffers::Map::EmptyMap();
        auto& d = *static_cast<EmbedData*>(node->user_data);
        // The embedding comes before the layers: the layers prepared next are
        // this graph's (an earlier interpreter's list is dropped).
        g_layer_count = 0;
        g_eval_since_prepare = false;
        TF_LITE_ENSURE(ctx, NumInputs(node) == 8 && NumOutputs(node) == 3);
        TF_LITE_ENSURE(ctx, ReadOptions(node, &options));
        TF_LITE_ENSURE(ctx, npu_gemm_enabled());
        const auto* table = GetEvalInput(ctx, node, 0);
        TF_LITE_ENSURE(ctx, table->type == kTfLiteInt8 && table->dims->size == 2 && table->dims->data[1] == kWidth);
        TF_LITE_ENSURE(ctx, HasShape(GetEvalInput(ctx, node, 1), {1, kTokens}) &&
                                GetEvalInput(ctx, node, 1)->type == kTfLiteInt32 &&
                                HasShape(GetEvalInput(ctx, node, 2), {1, kTokens, kWidth}) &&
                                HasShape(GetEvalInput(ctx, node, 7), {1, 1, 1, kTokens}));
        Quant gq, tq;
        TF_LITE_ENSURE(ctx, ReadQuant(ctx, node, 0, true, &tq) && ReadQuant(ctx, node, 1, false, &gq));
        TF_LITE_ENSURE(ctx, tq.scale == gq.scale && tq.zero_point == gq.zero_point);   // GATHER copies bytes
        TF_LITE_ENSURE(ctx, (reinterpret_cast<uintptr_t>(GetTensorData<int8_t>(table)) & 3) == 0 &&
                                (reinterpret_cast<uintptr_t>(GetTensorData<int8_t>(GetEvalInput(ctx, node, 2))) & 3) == 0);
        TF_LITE_ENSURE_STATUS(AddParams(ctx, node, 1, true, 2, false, 2, options["add_act"].AsInt32(), &d.add));
        d.ew_add = ew_params_addsub(d.add, EwMode::Add);
        TF_LITE_ENSURE(ctx, ew_supported(d.ew_add));
        return PrepareLn(ctx, node, 2, true, 3, 0, options, "ln_quant", d.ln);
    }

    TfLiteStatus EmbedEval(TfLiteContext* ctx, TfLiteNode* node)
    {
        const auto& d = *static_cast<const EmbedData*>(node->user_data);
        const auto* table_t = GetEvalInput(ctx, node, 0);
        const auto* table = GetTensorData<int8_t>(table_t);
        const int vocab = table_t->dims->data[0];
        const auto* ids = GetTensorData<int32_t>(GetEvalInput(ctx, node, 1));
        const auto* pos = GetTensorData<int8_t>(GetEvalInput(ctx, node, 2));
        const auto* mask = GetTensorData<int8_t>(GetEvalInput(ctx, node, 7));
        auto* out = GetTensorData<int8_t>(GetEvalOutput(ctx, node, 0));
        auto* gathered = GetTensorData<int8_t>(GetEvalOutput(ctx, node, 1));
        auto* added = GetTensorData<int8_t>(GetEvalOutput(ctx, node, 2));

        int rows = 1;
        for (int i = 0; i < g_layer_count && rows < kTokens; ++i) rows = std::max(rows, ActiveRows(*g_layers[i], mask));
        g_rows = rows;
#ifdef NPU_HOST_EMU
        if (getenv("NPU_EMU_VERBOSE"))
        {
            static uint64_t last;
            const uint64_t now = npu_emu_cycles_ull();
            fprintf(stderr, "embed: rows=%d (prev inference NPU est %llu)\n", rows,
                    static_cast<unsigned long long>(now - last));
            last = now;
        }
#endif

        for (int i = 0; i < kTokens; ++i) TF_LITE_ENSURE(ctx, ids[i] >= 0 && ids[i] < vocab);
        // GATHER + ADD + LayerNorm on the row unit: one job per token reads its
        // table row directly.
        (void)gathered;
        const int8_t* rows_a[kTokens];
        for (int i = 0; i < rows; ++i) rows_a[i] = table + ids[i] * kWidth;
        npu_cache_clean();
        TF_LITE_ENSURE(ctx, npu_wait_flags() == 0);
        ew_config(6, d.ew_add);
        return RunAddLn(ctx, d.ln, d.add, 6, rows_a, nullptr, 0, pos, added, out, rows);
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

    TfLiteRegistration RegisterLayer()
    {
        return tflite::micro::RegisterOp(Init<LayerData>, LayerPrepare, LayerEval);
    }

    TfLiteRegistration RegisterEmbed()
    {
        return tflite::micro::RegisterOp(Init<EmbedData>, EmbedPrepare, EmbedEval);
    }
}
#endif
