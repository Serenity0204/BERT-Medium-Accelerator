#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "bert_fusions.h"
#include "flatbuffers/flexbuffers.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace
{
    using namespace tflite;

    int add_custom_code(ModelT& model, const char* name)
    {
        int index = model.operator_codes.size();
        auto code = std::make_unique<OperatorCodeT>();
        code->builtin_code = BuiltinOperator_CUSTOM;
        code->deprecated_builtin_code = BuiltinOperator_CUSTOM;
        code->custom_code = name;
        model.operator_codes.push_back(std::move(code));
        return index;
    }

    void replace_op(SubGraphT& graph, int index, int code, const std::vector<int>& inputs, const std::vector<int>& outputs, flexbuffers::Builder& options)
    {
        options.Finish();
        auto op = std::make_unique<OperatorT>();
        op->opcode_index = code;
        op->inputs = inputs;
        op->outputs = outputs;
        op->custom_options = options.GetBuffer();
        graph.operators[index] = std::move(op);
    }

    void remove_intermediate_tensors(SubGraphT& graph, int first, int count, flexbuffers::Builder& options)
    {
        size_t quant = options.StartVector("quant");
        for (int i = first; i < first + count; ++i)
        {
            int tensor = graph.operators[i]->outputs[0];
            const QuantizationParametersT& params = *graph.tensors[tensor]->quantization;
            options.Float(params.scale[0]);
            options.Int(params.zero_point[0]);
            graph.tensors[tensor].reset();
        }
        options.EndVector(quant, false, false);
    }

    bool is_op(const ModelT& model, size_t index, BuiltinOperator type)
    {
        const auto& op = model.subgraphs[0]->operators[index];
        return op && model.operator_codes[op->opcode_index]->builtin_code == type;
    }

    bool is_qkv_projection(const ModelT& model, size_t index)
    {
        if (!is_op(model, index, BuiltinOperator_FULLY_CONNECTED)) return false;
        const SubGraphT& graph = *model.subgraphs[0];
        const OperatorT& op = *graph.operators[index];
        if (op.inputs.size() != 3 || op.inputs[2] < 0) return false;

        const TensorT& weights = *graph.tensors[op.inputs[1]];
        const TensorT& bias = *graph.tensors[op.inputs[2]];
        const auto* options = op.builtin_options.AsFullyConnectedOptions();
        static const std::vector<int> activation_shape{1, bert_fusion::kTokens, bert_fusion::kWidth};
        static const std::vector<int> weight_shape{bert_fusion::kWidth, bert_fusion::kWidth};
        return graph.tensors[op.inputs[0]]->shape == activation_shape &&
               graph.tensors[op.outputs[0]]->shape == activation_shape &&
               weights.shape == weight_shape && !model.buffers[weights.buffer]->data.empty() &&
               !model.buffers[bias.buffer]->data.empty() &&
               options && options->weights_format == FullyConnectedOptionsWeightsFormat_DEFAULT;
    }

    bool matches_sequence(const ModelT& model, size_t first, const std::vector<BuiltinOperator>& pattern)
    {
        const SubGraphT& graph = *model.subgraphs[0];
        size_t end = first + pattern.size();
        if (end > graph.operators.size()) return false;
        for (size_t i = first; i < end; ++i)
            if (!is_op(model, i, pattern[i - first])) return false;

        for (size_t i = first; i + 1 < end; ++i)
        {
            int tensor = graph.operators[i]->outputs[0];
            if (std::find(graph.outputs.begin(), graph.outputs.end(), tensor) != graph.outputs.end()) return false;
            for (size_t j = 0; j < graph.operators.size(); ++j)
            {
                if ((j >= first && j < end) || !graph.operators[j]) continue;
                const auto& inputs = graph.operators[j]->inputs;
                if (std::find(inputs.begin(), inputs.end(), tensor) != inputs.end()) return false;
            }
        }
        return true;
    }

    bool connects(const SubGraphT& graph, size_t from, size_t to, size_t input)
    {
        return graph.operators[from]->outputs[0] == graph.operators[to]->inputs[input];
    }

    enum LayerNormStep
    {
        kMean,
        kSquaredDiff,
        kVariance,
        kWithEpsilon,
        kInverseStdDev,
        kGain,
        kScaledInput,
        kScaledMean,
        kOffset,
        kNormalized
    };

    bool matches_layer_norm(const ModelT& model, size_t first)
    {
        static const std::vector<BuiltinOperator> pattern{
            BuiltinOperator_MEAN, BuiltinOperator_SQUARED_DIFFERENCE, BuiltinOperator_MEAN,
            BuiltinOperator_ADD, BuiltinOperator_RSQRT, BuiltinOperator_MUL, BuiltinOperator_MUL,
            BuiltinOperator_MUL, BuiltinOperator_SUB, BuiltinOperator_ADD};
        if (!matches_sequence(model, first, pattern)) return false;

        const SubGraphT& graph = *model.subgraphs[0];
        const auto& ops = graph.operators;
        int input = ops[first + kMean]->inputs[0];
        return ops[first + kSquaredDiff]->inputs[0] == input &&
               ops[first + kScaledInput]->inputs[0] == input &&
               ops[first + kMean]->inputs[1] == ops[first + kVariance]->inputs[1] &&
               connects(graph, first + kMean, first + kSquaredDiff, 1) &&
               connects(graph, first + kSquaredDiff, first + kVariance, 0) &&
               connects(graph, first + kVariance, first + kWithEpsilon, 0) &&
               connects(graph, first + kWithEpsilon, first + kInverseStdDev, 0) &&
               connects(graph, first + kInverseStdDev, first + kGain, 0) &&
               connects(graph, first + kGain, first + kScaledInput, 1) &&
               connects(graph, first + kMean, first + kScaledMean, 0) &&
               connects(graph, first + kGain, first + kScaledMean, 1) &&
               connects(graph, first + kScaledMean, first + kOffset, 1) &&
               connects(graph, first + kScaledInput, first + kNormalized, 0) &&
               connects(graph, first + kOffset, first + kNormalized, 1);
    }

    bool matches_attention_softmax(const ModelT& model, size_t first)
    {
        static const std::vector<BuiltinOperator> pattern{
            BuiltinOperator_MUL, BuiltinOperator_ADD, BuiltinOperator_ADD, BuiltinOperator_SOFTMAX};
        if (first == 0 || !is_op(model, first - 1, BuiltinOperator_BATCH_MATMUL) ||
            !matches_sequence(model, first, pattern)) return false;

        const SubGraphT& graph = *model.subgraphs[0];
        for (size_t i = first; i < first + pattern.size(); ++i)
            if (!connects(graph, i - 1, i, 0)) return false;
        return true;
    }

    void fuse_layer_norm(SubGraphT& graph, int first, int code)
    {
        auto& ops = graph.operators;
        std::vector<int> inputs{ops[first]->inputs[0], ops[first]->inputs[1],
                                ops[first + kWithEpsilon]->inputs[1], ops[first + kGain]->inputs[1],
                                ops[first + kOffset]->inputs[0]};

        flexbuffers::Builder options;
        size_t map = options.StartMap();
        options.Int("version", bert_fusion::kVersion);
        remove_intermediate_tensors(graph, first, kNormalized, options);
        options.EndMap(map);

        replace_op(graph, first, code, inputs, ops[first + kNormalized]->outputs, options);
        for (int i = first + 1; i <= first + kNormalized; ++i) ops[i].reset();
    }

    void fuse_qkv(SubGraphT& graph, const std::vector<int>& projections, int code)
    {
        auto& ops = graph.operators;
        int first = projections[0];
        std::vector<int> inputs{ops[first]->inputs[0]};
        std::vector<int> outputs;

        flexbuffers::Builder options;
        size_t map = options.StartMap();
        options.Int("version", bert_fusion::kVersion);
        size_t activations = options.StartVector("activation");
        for (int index : projections)
        {
            const OperatorT& op = *ops[index];
            inputs.push_back(op.inputs[1]);
            inputs.push_back(op.inputs[2]);
            outputs.push_back(op.outputs[0]);
            options.Int(op.builtin_options.AsFullyConnectedOptions()->fused_activation_function);
        }
        options.EndVector(activations, false, false);
        options.EndMap(map);

        replace_op(graph, first, code, inputs, outputs, options);
        ops[projections[1]].reset();
        ops[projections[2]].reset();
    }

    void fuse_attention_softmax(SubGraphT& graph, int first, int code)
    {
        auto& ops = graph.operators;
        const OperatorT& softmax = *ops[first + 3];
        std::vector<int> inputs{ops[first]->inputs[0], ops[first]->inputs[1], ops[first + 1]->inputs[1], ops[first + 2]->inputs[1]};

        flexbuffers::Builder options;
        size_t map = options.StartMap();
        options.Int("version", bert_fusion::kVersion);
        remove_intermediate_tensors(graph, first, 3, options);
        options.Float("beta", softmax.builtin_options.AsSoftmaxOptions()->beta);
        options.EndMap(map);

        replace_op(graph, first, code, inputs, softmax.outputs, options);
        for (int i = first + 1; i < first + 4; ++i) ops[i].reset();
    }

    void remap_indices(std::vector<int>& indices, const std::vector<int>& remap)
    {
        for (int& index : indices)
            if (index >= 0) index = remap[index];
    }

    void compact_graph(ModelT& model)
    {
        SubGraphT& graph = *model.subgraphs[0];
        graph.operators.erase(std::remove(graph.operators.begin(), graph.operators.end(), nullptr), graph.operators.end());

        std::vector<int> remap(graph.tensors.size(), -1);
        int next_tensor = 0;
        for (size_t i = 0; i < graph.tensors.size(); ++i)
        {
            if (graph.tensors[i]) remap[i] = next_tensor++;
        }
        graph.tensors.erase(std::remove(graph.tensors.begin(), graph.tensors.end(), nullptr),
                            graph.tensors.end());
        remap_indices(graph.inputs, remap);
        remap_indices(graph.outputs, remap);
        for (auto& op : graph.operators)
        {
            remap_indices(op->inputs, remap);
            remap_indices(op->outputs, remap);
            remap_indices(op->intermediates, remap);
        }
        for (auto& signature : model.signature_defs)
        {
            for (auto& input : signature->inputs) input->tensor_index = remap[input->tensor_index];
            for (auto& output : signature->outputs) output->tensor_index = remap[output->tensor_index];
        }
    }

    void fuse_bert(ModelT& model)
    {
        int layer_norm = add_custom_code(model, bert_fusion::kLayerNorm);
        int qkv = add_custom_code(model, bert_fusion::kQkv);
        int attention = add_custom_code(model, bert_fusion::kAttention);
        SubGraphT& graph = *model.subgraphs[0];

        std::vector<std::vector<int>> projections(graph.tensors.size());
        for (size_t i = 0; i < graph.operators.size(); ++i)
        {
            if (is_qkv_projection(model, i))
                projections[graph.operators[i]->inputs[0]].push_back(i);
            else if (matches_layer_norm(model, i))
                fuse_layer_norm(graph, i, layer_norm);
            else if (matches_attention_softmax(model, i))
                fuse_attention_softmax(graph, i, attention);
        }

        for (const auto& group : projections)
        {
            if (group.size() == 3) fuse_qkv(graph, group, qkv);
        }
        compact_graph(model);
    }


    // ---------------- second stage: whole layers and the embedding ----------------

    bool is_custom(const ModelT& model, int index, const char* name)
    {
        if (index < 0) return false;
        const auto& op = model.subgraphs[0]->operators[index];
        if (!op) return false;
        const auto& code = *model.operator_codes[op->opcode_index];
        return code.builtin_code == BuiltinOperator_CUSTOM && code.custom_code == name;
    }

    bool is_builtin(const ModelT& model, int index, BuiltinOperator type)
    {
        return index >= 0 && is_op(model, index, type);
    }

    int producer_of(const SubGraphT& graph, int tensor)
    {
        for (size_t i = 0; i < graph.operators.size(); ++i)
        {
            const auto& op = graph.operators[i];
            if (op && std::find(op->outputs.begin(), op->outputs.end(), tensor) != op->outputs.end()) return i;
        }
        return -1;
    }

    std::vector<int> consumers_of(const SubGraphT& graph, int tensor)
    {
        std::vector<int> users;
        for (size_t i = 0; i < graph.operators.size(); ++i)
        {
            const auto& op = graph.operators[i];
            if (op && std::find(op->inputs.begin(), op->inputs.end(), tensor) != op->inputs.end()) users.push_back(i);
        }
        return users;
    }

    int sole_consumer(const SubGraphT& graph, int tensor)
    {
        const auto users = consumers_of(graph, tensor);
        if (users.size() != 1) return -1;
        if (std::find(graph.outputs.begin(), graph.outputs.end(), tensor) != graph.outputs.end()) return -1;
        return users[0];
    }

    bool perm_0213(const ModelT& model, int transpose)
    {
        const SubGraphT& graph = *model.subgraphs[0];
        const TensorT& perm = *graph.tensors[graph.operators[transpose]->inputs[1]];
        const auto& data = model.buffers[perm.buffer]->data;
        if (data.size() != 16) return false;
        const int32_t* p = reinterpret_cast<const int32_t*>(data.data());
        return p[0] == 0 && p[1] == 2 && p[2] == 1 && p[3] == 3;
    }

    // tensor <- TRANSPOSE(0,2,1,3) <- RESHAPE <- source; returns source, and the
    // two ops in *ops.
    int through_head_split(const ModelT& model, int tensor, std::vector<int>* ops)
    {
        const SubGraphT& graph = *model.subgraphs[0];
        const int transpose = producer_of(graph, tensor);
        if (!is_builtin(model, transpose, BuiltinOperator_TRANSPOSE) || !perm_0213(model, transpose)) return -1;
        const int reshape = producer_of(graph, graph.operators[transpose]->inputs[0]);
        if (!is_builtin(model, reshape, BuiltinOperator_RESHAPE)) return -1;
        if (sole_consumer(graph, graph.operators[transpose]->inputs[0]) != transpose) return -1;
        if (sole_consumer(graph, tensor) < 0) return -1;
        ops->push_back(reshape);
        ops->push_back(transpose);
        return graph.operators[reshape]->inputs[0];
    }

    bool bmm_adj(const ModelT& model, int op, bool adj_x, bool adj_y)
    {
        const auto* o = model.subgraphs[0]->operators[op]->builtin_options.AsBatchMatMulOptions();
        return o && o->adj_x == adj_x && o->adj_y == adj_y;
    }

    int fc_activation(const ModelT& model, int op)
    {
        const auto* o = model.subgraphs[0]->operators[op]->builtin_options.AsFullyConnectedOptions();
        return o ? o->fused_activation_function : -1;
    }

    int add_activation(const ModelT& model, int op)
    {
        const auto* o = model.subgraphs[0]->operators[op]->builtin_options.AsAddOptions();
        return o ? o->fused_activation_function : 0;
    }

    void copy_quant(flexbuffers::Builder& options, const char* key, const OperatorT& op)
    {
        const auto map = flexbuffers::GetRoot(op.custom_options.data(), op.custom_options.size()).AsMap();
        const auto values = map["quant"].AsVector();
        size_t vec = options.StartVector(key);
        for (size_t i = 0; i < values.size(); ++i)
        {
            if (i % 2 == 0)
                options.Float(values[i].AsFloat());
            else
                options.Int(values[i].AsInt32());
        }
        options.EndVector(vec, false, false);
    }

    // True when `tensor` is read only by a STRIDED_SLICE that keeps row 0 of axis 1.
    bool only_row0_used(const ModelT& model, int tensor)
    {
        const SubGraphT& graph = *model.subgraphs[0];
        const int slice = sole_consumer(graph, tensor);
        if (!is_builtin(model, slice, BuiltinOperator_STRIDED_SLICE)) return false;
        const OperatorT& op = *graph.operators[slice];
        const auto* o = op.builtin_options.AsStridedSliceOptions();
        if (!o || o->ellipsis_mask || o->new_axis_mask || op.inputs.size() != 4) return false;
        const int32_t* v[3];
        for (int i = 0; i < 3; ++i)
        {
            const auto& data = model.buffers[graph.tensors[op.inputs[1 + i]]->buffer]->data;
            if (data.size() != 12) return false;
            v[i] = reinterpret_cast<const int32_t*>(data.data());
        }
        // axis 1: begin 0 (not masked), end 1 or shrink, stride 1.
        const bool begin0 = !(o->begin_mask & 2) && v[0][1] == 0;
        const bool one = (o->shrink_axis_mask & 2) || (!(o->end_mask & 2) && v[1][1] == 1);
        return begin0 && one && v[2][1] == 1;
    }

    // FFN neuron order per encoder layer: new index -> original index (empty:
    // keep the original order).
    std::vector<std::vector<int>> g_ffn_order;

    bool read_ffn_order(const char* path)
    {
        std::ifstream in(path);
        std::string line;
        while (std::getline(in, line))
        {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream fields(line);
            std::vector<int> order;
            for (int v; fields >> v;) order.push_back(v);
            std::vector<int> sorted = order;
            std::sort(sorted.begin(), sorted.end());
            for (size_t i = 0; i < sorted.size(); ++i)
                if (sorted[i] != static_cast<int>(i)) return false;   // not a permutation
            g_ffn_order.push_back(order);
        }
        return !g_ffn_order.empty();
    }

    // Reorder the hidden neurons of one FFN: rows of W1 [N][K], entries of
    // bias1 [N] and columns of W2 [M][N] move together. FFN2 sums over the
    // neurons in exact INT32 arithmetic, so its result does not change. The
    // model stores one scale per row of W1, but TFLite Micro applies the first
    // one to all rows. Neuron 0 therefore keeps its place, and the other scales
    // move with their rows. False (nothing changed) when that does not hold or a
    // buffer is shared.
    bool reorder_ffn(ModelT& model, int w1, int b1, int w2, const std::vector<int>& order)
    {
        SubGraphT& graph = *model.subgraphs[0];
        const size_t n = order.size();
        if (n == 0 || order[0] != 0) return false;
        for (int tensor : {w1, b1, w2})
        {
            if (tensor < 0) return false;
            const TensorT& t = *graph.tensors[tensor];
            if (t.buffer <= 0 || !t.quantization) return false;
            for (size_t i = 0; i < graph.tensors.size(); ++i)
                if (graph.tensors[i] && static_cast<int>(i) != tensor && graph.tensors[i]->buffer == t.buffer) return false;
        }
        TensorT &t1 = *graph.tensors[w1], &tb = *graph.tensors[b1];
        const TensorT& t2 = *graph.tensors[w2];
        if (t1.type != TensorType_INT8 || tb.type != TensorType_INT32 || t2.type != TensorType_INT8 ||
            t1.shape.size() != 2 || t2.shape.size() != 2 || t1.shape[0] != static_cast<int>(n) ||
            t2.shape[1] != static_cast<int>(n) || t2.quantization->quantized_dimension != 0)
            return false;
        for (const TensorT* t : {&t1, &tb})
            if (t->quantization->quantized_dimension != 0 ||
                (t->quantization->scale.size() != 1 && t->quantization->scale.size() != n) ||
                t->quantization->zero_point.size() != t->quantization->scale.size())
                return false;
        // each buffer as [outer][n][size] bytes
        auto permute = [&](int buffer, size_t outer, size_t size) {
            auto& data = model.buffers[buffer]->data;
            std::vector<uint8_t> out(data.size());
            for (size_t o = 0; o < outer; ++o)
                for (size_t i = 0; i < n; ++i)
                    std::copy_n(&data[(o * n + order[i]) * size], size, &out[(o * n + i) * size]);
            data.swap(out);
        };
        const size_t k = t1.shape[1], m = t2.shape[0];
        if (model.buffers[t1.buffer]->data.size() != n * k || model.buffers[tb.buffer]->data.size() != n * 4 ||
            model.buffers[t2.buffer]->data.size() != m * n)
            return false;
        permute(t1.buffer, 1, k);
        permute(tb.buffer, 1, 4);
        permute(t2.buffer, m, 1);
        for (TensorT* t : {&t1, &tb})
        {
            QuantizationParametersT& q = *t->quantization;
            if (q.scale.size() != n) continue;
            const auto scale = q.scale;
            const auto zero_point = q.zero_point;
            for (size_t i = 0; i < n; ++i)
            {
                q.scale[i] = scale[order[i]];
                q.zero_point[i] = zero_point[order[i]];
            }
        }
        return true;
    }

    // Store a 2-D int8 constant [N][K] as [K][N] (k-major), so that the NPU can
    // fetch the rows of the k it needs. False when its buffer is shared.
    bool transpose_weights(ModelT& model, int tensor)
    {
        SubGraphT& graph = *model.subgraphs[0];
        TensorT& t = *graph.tensors[tensor];
        if (t.type != TensorType_INT8 || t.shape.size() != 2 || t.buffer <= 0) return false;
        for (size_t i = 0; i < graph.tensors.size(); ++i)
            if (graph.tensors[i] && static_cast<int>(i) != tensor && graph.tensors[i]->buffer == t.buffer) return false;
        auto& data = model.buffers[t.buffer]->data;
        const int n = t.shape[0], k = t.shape[1];
        if (data.size() != static_cast<size_t>(n) * k) return false;
        std::vector<uint8_t> out(data.size());
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < k; ++j) out[static_cast<size_t>(j) * n + i] = data[static_cast<size_t>(i) * k + j];
        data.swap(out);
        t.shape = {k, n};
        if (!t.shape_signature.empty()) t.shape_signature = {k, n};
        return true;
    }

    bool fuse_layer(ModelT& model, int qkv, int code, int layer)
    {
        SubGraphT& graph = *model.subgraphs[0];
        auto& ops = graph.operators;
        const int x = ops[qkv]->inputs[0];
        std::vector<int> group{qkv};
        // Attention softmax fed by Q.K^T.
        int attention = -1;
        for (size_t i = qkv + 1; i < ops.size() && attention < 0; ++i)
            if (is_custom(model, i, bert_fusion::kAttention)) attention = i;
        if (attention < 0) return false;
        const int bmm1 = producer_of(graph, ops[attention]->inputs[0]);
        if (!is_builtin(model, bmm1, BuiltinOperator_BATCH_MATMUL) || !bmm_adj(model, bmm1, false, true) ||
            sole_consumer(graph, ops[bmm1]->outputs[0]) != attention)
            return false;
        const int q = through_head_split(model, ops[bmm1]->inputs[0], &group);
        const int k = through_head_split(model, ops[bmm1]->inputs[1], &group);
        const int bmm2 = sole_consumer(graph, ops[attention]->outputs[0]);
        if (!is_builtin(model, bmm2, BuiltinOperator_BATCH_MATMUL) || !bmm_adj(model, bmm2, false, false) ||
            ops[bmm2]->inputs[0] != ops[attention]->outputs[0])
            return false;
        const int v = through_head_split(model, ops[bmm2]->inputs[1], &group);
        const auto& qkv_out = ops[qkv]->outputs;
        int slot[3];
        const int srcs[3] = {q, k, v};
        for (int i = 0; i < 3; ++i)
        {
            const auto it = std::find(qkv_out.begin(), qkv_out.end(), srcs[i]);
            if (it == qkv_out.end() || sole_consumer(graph, srcs[i]) < 0) return false;
            slot[i] = it - qkv_out.begin();
        }
        if (slot[0] == slot[1] || slot[1] == slot[2] || slot[0] == slot[2]) return false;
        // Heads merged back, output projection, residual, LayerNorm, FFN, residual, LayerNorm.
        const int merge_t = sole_consumer(graph, ops[bmm2]->outputs[0]);
        if (!is_builtin(model, merge_t, BuiltinOperator_TRANSPOSE) || !perm_0213(model, merge_t)) return false;
        const int merge_r = sole_consumer(graph, ops[merge_t]->outputs[0]);
        if (!is_builtin(model, merge_r, BuiltinOperator_RESHAPE)) return false;
        const int fco = sole_consumer(graph, ops[merge_r]->outputs[0]);
        if (!is_builtin(model, fco, BuiltinOperator_FULLY_CONNECTED) || ops[fco]->inputs.size() != 3) return false;
        const int add1 = sole_consumer(graph, ops[fco]->outputs[0]);
        if (!is_builtin(model, add1, BuiltinOperator_ADD) || ops[add1]->inputs[0] != ops[fco]->outputs[0] ||
            ops[add1]->inputs[1] != x)
            return false;
        const int ln1 = sole_consumer(graph, ops[add1]->outputs[0]);
        if (!is_custom(model, ln1, bert_fusion::kLayerNorm)) return false;
        const int ln1_out = ops[ln1]->outputs[0];
        const auto ln1_users = consumers_of(graph, ln1_out);
        if (ln1_users.size() != 2) return false;
        const int fc1 = ln1_users[0], add2 = ln1_users[1];
        if (!is_builtin(model, fc1, BuiltinOperator_FULLY_CONNECTED) || ops[fc1]->inputs[0] != ln1_out) return false;
        const int fc2 = sole_consumer(graph, ops[fc1]->outputs[0]);
        if (!is_builtin(model, fc2, BuiltinOperator_FULLY_CONNECTED) ||
            sole_consumer(graph, ops[fc2]->outputs[0]) != add2)
            return false;
        if (!is_builtin(model, add2, BuiltinOperator_ADD) || ops[add2]->inputs[0] != ops[fc2]->outputs[0] ||
            ops[add2]->inputs[1] != ln1_out)
            return false;
        const int ln2 = sole_consumer(graph, ops[add2]->outputs[0]);
        if (!is_custom(model, ln2, bert_fusion::kLayerNorm)) return false;
        if (ops[fc1]->inputs.size() != 3 || ops[fc2]->inputs.size() != 3) return false;
        for (int op : {fco, fc1, fc2})
            if (ops[op]->builtin_options.AsFullyConnectedOptions()->weights_format !=
                FullyConnectedOptionsWeightsFormat_DEFAULT)
                return false;
        group.insert(group.end(), {bmm1, attention, bmm2, merge_t, merge_r, fco, add1, ln1, fc1, fc2, add2, ln2});

        const OperatorT& qkv_op = *ops[qkv];
        const OperatorT& att = *ops[attention];
        std::vector<int> inputs{x};
        for (int i = 0; i < 3; ++i)
        {
            inputs.push_back(qkv_op.inputs[1 + 2 * slot[i]]);
            inputs.push_back(qkv_op.inputs[2 + 2 * slot[i]]);
        }
        inputs.insert(inputs.end(), {att.inputs[1], att.inputs[2], att.inputs[3], ops[fco]->inputs[1], ops[fco]->inputs[2]});
        for (int i = 1; i < 5; ++i) inputs.push_back(ops[ln1]->inputs[i]);
        inputs.insert(inputs.end(), {ops[fc1]->inputs[1], ops[fc1]->inputs[2], ops[fc2]->inputs[1], ops[fc2]->inputs[2]});
        for (int i = 1; i < 5; ++i) inputs.push_back(ops[ln2]->inputs[i]);
        const std::vector<int> outputs{ops[ln2]->outputs[0], q, k, v, ops[bmm1]->outputs[0], att.outputs[0],
                                       ops[merge_r]->outputs[0], ops[fco]->outputs[0], ops[add1]->outputs[0],
                                       ln1_out, ops[fc1]->outputs[0], ops[fc2]->outputs[0], ops[add2]->outputs[0]};

        flexbuffers::Builder options;
        size_t map = options.StartMap();
        options.Int("version", bert_fusion::kVersion);
        const auto qkv_map = flexbuffers::GetRoot(qkv_op.custom_options.data(), qkv_op.custom_options.size()).AsMap();
        const auto acts = qkv_map["activation"].AsVector();
        size_t vec = options.StartVector("qkv_act");
        for (int i = 0; i < 3; ++i) options.Int(acts[slot[i]].AsInt32());
        options.EndVector(vec, false, false);
        copy_quant(options, "attn_quant", att);
        options.Float("beta", flexbuffers::GetRoot(att.custom_options.data(), att.custom_options.size()).AsMap()["beta"].AsFloat());
        copy_quant(options, "ln1_quant", *ops[ln1]);
        copy_quant(options, "ln2_quant", *ops[ln2]);
        options.Int("fo_act", fc_activation(model, fco));
        options.Int("f1_act", fc_activation(model, fc1));
        options.Int("f2_act", fc_activation(model, fc2));
        options.Int("add1_act", add_activation(model, add1));
        options.Int("add2_act", add_activation(model, add2));
        options.Int("cls_only", only_row0_used(model, ops[ln2]->outputs[0]) ? 1 : 0);
        if (layer < static_cast<int>(g_ffn_order.size()) &&
            !reorder_ffn(model, ops[fc1]->inputs[1], ops[fc1]->inputs[2], ops[fc2]->inputs[1], g_ffn_order[layer]))
            std::cerr << "encoder layer " << layer << ": FFN order not applied\n";
        options.Int("f2_kmajor", transpose_weights(model, ops[fc2]->inputs[1]) ? 1 : 0);
        options.EndMap(map);

        // Tensors that only lived between the removed ops.
        for (int op : group)
        {
            if (op == qkv) continue;
            for (int t : ops[op]->outputs)
                if (std::find(outputs.begin(), outputs.end(), t) == outputs.end()) graph.tensors[t].reset();
        }
        replace_op(graph, qkv, code, inputs, outputs, options);
        for (int op : group)
            if (op != qkv) ops[op].reset();
        return true;
    }

    bool fuse_embed(ModelT& model, int gather, int code, int mask)
    {
        SubGraphT& graph = *model.subgraphs[0];
        auto& ops = graph.operators;
        const auto* g = ops[gather]->builtin_options.AsGatherOptions();
        if (!g || g->axis != 0 || g->batch_dims != 0) return false;
        const int add = sole_consumer(graph, ops[gather]->outputs[0]);
        if (!is_builtin(model, add, BuiltinOperator_ADD) || ops[add]->inputs[0] != ops[gather]->outputs[0]) return false;
        const int ln = sole_consumer(graph, ops[add]->outputs[0]);
        if (!is_custom(model, ln, bert_fusion::kLayerNorm)) return false;
        std::vector<int> inputs{ops[gather]->inputs[0], ops[gather]->inputs[1], ops[add]->inputs[1]};
        for (int i = 1; i < 5; ++i) inputs.push_back(ops[ln]->inputs[i]);
        inputs.push_back(mask);
        const std::vector<int> outputs{ops[ln]->outputs[0], ops[gather]->outputs[0], ops[add]->outputs[0]};
        flexbuffers::Builder options;
        size_t map = options.StartMap();
        options.Int("version", bert_fusion::kVersion);
        copy_quant(options, "ln_quant", *ops[ln]);
        options.Int("add_act", add_activation(model, add));
        options.EndMap(map);
        replace_op(graph, gather, code, inputs, outputs, options);
        ops[add].reset();
        ops[ln].reset();
        return true;
    }

    void fuse_whole_layers(ModelT& model)
    {
        int layer = add_custom_code(model, bert_fusion::kLayer);
        int embed = add_custom_code(model, bert_fusion::kEmbed);
        SubGraphT& graph = *model.subgraphs[0];
        int layers = 0, mask = -1;
        for (size_t i = 0; i < graph.operators.size(); ++i)
        {
            if (is_custom(model, i, bert_fusion::kQkv) && fuse_layer(model, i, layer, layers))
            {
                ++layers;
                if (mask < 0) mask = graph.operators[i]->inputs[8];
            }
        }
        compact_graph(model);
        bool embedded = false;
        if (mask >= 0)
        {
            for (size_t i = 0; i < graph.operators.size() && !embedded; ++i)
                if (is_builtin(model, i, BuiltinOperator_GATHER) && producer_of(graph, mask) < static_cast<int>(i))
                    embedded = fuse_embed(model, i, embed, mask);
        }
        compact_graph(model);
        std::cout << "fused " << layers << " encoder layers, embedding " << (embedded ? "fused" : "kept") << '\n';
    }

    bool write_header(const char* path, const uint8_t* data, size_t size)
    {
        std::ofstream out(path);
        out << "#ifndef BERT_FUSED_MODEL_DATA_H_\n"
               "#define BERT_FUSED_MODEL_DATA_H_\n\n"
               "#include <stdint.h>\n\n"
               "static const uint8_t g_model[] __attribute__((aligned(16))) = {";
        const char hex[] = "0123456789abcdef";
        for (size_t i = 0; i < size; ++i)
        {
            if (i % 16 == 0) out << "\n  ";
            const char byte[] = {'0', 'x', hex[data[i] >> 4], hex[data[i] & 15], ',', ' '};
            out.write(byte, sizeof(byte));
        }
        out << "\n};\nstatic const int g_model_len = " << size << ";\n\n#endif\n";
        out.close();
        return out.good();
    }

    bool same_file(const char* a, const char* b)
    {
        namespace fs = std::filesystem;
        std::error_code error;
        return fs::weakly_canonical(a) == fs::weakly_canonical(b) ||
               fs::equivalent(a, b, error);
    }
} // namespace

int main(int argc, char** argv)
{
    const char* header = nullptr;
    const char* ffn_order = nullptr;
    bool usage = argc < 3 || argc % 2 == 0;
    for (int i = 3; i + 1 < argc; i += 2)
    {
        const std::string option = argv[i];
        if (option == "--header") header = argv[i + 1];
        else if (option == "--ffn-order") ffn_order = argv[i + 1];
        else usage = true;
    }
    if (usage)
    {
        std::cerr << "usage: rewrite_bert_graph INPUT OUTPUT [--header PATH] [--ffn-order PATH]\n";
        return 1;
    }
    if (ffn_order && !read_ffn_order(ffn_order))
    {
        std::cerr << "could not read a neuron order from " << ffn_order << '\n';
        return 1;
    }
    if (same_file(argv[1], argv[2]) ||
        (header && (same_file(header, argv[1]) || same_file(header, argv[2]))))
    {
        std::cerr << "input model, output model and header need distinct paths\n";
        return 1;
    }

    std::ifstream input(argv[1], std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(input)), {});
    flatbuffers::Verifier verifier(bytes.data(), bytes.size());
    if (!VerifyModelBuffer(verifier))
    {
        std::cerr << "could not read a TFLite model from " << argv[1] << '\n';
        return 1;
    }

    auto model = UnPackModel(bytes.data());
    if (model->subgraphs.size() != 1)
    {
        std::cerr << "expected one BERT subgraph\n";
        return 1;
    }
    size_t original_ops = model->subgraphs[0]->operators.size();
    fuse_bert(*model);
    if (argc >= 3 && std::getenv("BERT_NO_LAYER_FUSION") == nullptr) fuse_whole_layers(*model);

    flatbuffers::DefaultAllocator allocator;
    flatbuffers::FlatBufferBuilder builder(1024, &allocator);
    FinishModelBuffer(builder, Model::Pack(builder, model.get()));

    std::ofstream output(argv[2], std::ios::binary);
    output.write(reinterpret_cast<const char*>(builder.GetBufferPointer()), builder.GetSize());
    output.close();
    if (!output || (header && !write_header(header, builder.GetBufferPointer(), builder.GetSize())))
    {
        std::cerr << "could not write the fused model or header\n";
        return 1;
    }

    std::cout << argv[2] << ": " << original_ops << " -> " << model->subgraphs[0]->operators.size() << " operators\n";
}
