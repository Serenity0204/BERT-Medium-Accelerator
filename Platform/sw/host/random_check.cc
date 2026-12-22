// Random-input equivalence check (x86). Runs the linked model on random token
// ids and prints the output bits per sample, so that two builds (the fused NPU
// model and the original one on reference kernels) can be diffed.
// Usage: random_check SEED COUNT. Run: make -f host/Makefile.host random_check
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <random>

#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

extern "C" unsigned long long npu_emu_cycles_ull(void);

namespace
{
    constexpr int kSeqLen = 125;
    constexpr int kVocab = 30522;
    alignas(16) uint8_t arena[TENSOR_ARENA_SIZE];

    double Now()
    {
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        return t.tv_sec + 1e-9 * t.tv_nsec;
    }
}

int main(int argc, char** argv)
{
    if (argc != 3)
    {
        fprintf(stderr, "usage: %s SEED COUNT\n", argv[0]);
        return 2;
    }
    const unsigned seed = strtoul(argv[1], nullptr, 0);
    const int count = atoi(argv[2]);

    const tflite::Model* model = tflite::GetModel(g_model);
    ProjectOpResolver resolver;
    tflm_register_project_ops(&resolver);
    tflite::MicroInterpreter interpreter(model, resolver, arena, sizeof(arena));
    if (interpreter.AllocateTensors() != kTfLiteOk) return 1;

    // Match the two inputs by their tensor names in the model file.
    const auto* graph = model->subgraphs()->Get(0);
    TfLiteTensor* ids = nullptr;
    TfLiteTensor* mask = nullptr;
    for (unsigned i = 0; i < graph->inputs()->size(); ++i)
    {
        const char* name = graph->tensors()->Get(graph->inputs()->Get(i))->name()->c_str();
        if (strstr(name, "input_ids")) ids = interpreter.input(i);
        if (strstr(name, "attention_mask")) mask = interpreter.input(i);
    }
    TfLiteTensor* output = interpreter.output(0);
    if (!ids || !mask || ids->type != kTfLiteInt32 || mask->type != kTfLiteInt32 ||
        ids->bytes != kSeqLen * sizeof(int32_t) || mask->bytes != kSeqLen * sizeof(int32_t) ||
        output->type != kTfLiteFloat32)
    {
        fprintf(stderr, "random_check: unexpected model inputs or output\n");
        return 1;
    }

    std::mt19937 rng(seed);
    for (int s = 0; s < count; ++s)
    {
        const int len = 1 + static_cast<int>(rng() % kSeqLen);
        for (int i = 0; i < kSeqLen; ++i)
        {
            const bool real = i < len;
            ids->data.i32[i] = real ? static_cast<int32_t>(rng() % kVocab) : 0;
            mask->data.i32[i] = real;
        }
        ids->data.i32[len - 1] = 102;
        ids->data.i32[0] = 101;

        const double t0 = Now();
        const unsigned long long c0 = npu_emu_cycles_ull();
        if (interpreter.Invoke() != kTfLiteOk) return 1;
        fprintf(stderr, "seed %u sample %d len %d: %.2f s, NPU est %llu cycles\n", seed, s, len, Now() - t0,
                npu_emu_cycles_ull() - c0);

        printf("seed %u sample %d len %d:", seed, s, len);
        for (size_t i = 0; i < output->bytes / sizeof(float); ++i)
        {
            uint32_t bits;
            memcpy(&bits, output->data.raw + i * sizeof(bits), sizeof(bits));
            printf(" %08x", static_cast<unsigned>(bits));
        }
        printf("\n");
        fflush(stdout);
    }
    return 0;
}

#include "runtime.h"
char uart_getc(void) { return static_cast<char>(getchar()); }
void uart_putc(char c) { putchar(c); }
