#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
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
    if (argc != 3 && (argc != 5 || std::string(argv[3]) != "--header"))
    {
        std::cerr << "usage: rewrite_bert_graph INPUT OUTPUT [--header PATH]\n";
        return 1;
    }

    const char* header = argc == 5 ? argv[4] : nullptr;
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
