#include "tflm_runner.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "model_data.h"
#include "model_io.h"
#include "perf.h"
#include "platform_config.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

extern void reset_profile_state();
extern void print_profile_summary();

#ifndef TENSOR_ARENA_SIZE
#define TENSOR_ARENA_SIZE PLATFORM_DEFAULT_TENSOR_ARENA_SIZE
#endif

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif

namespace {

alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];

constexpr uint32_t kMaxOpTimings = 1024;

struct OpTiming {
  const char* tag;
  uint64_t cycles;
};

OpTiming op_timings[kMaxOpTimings];

class OpCycleProfiler final : public tflite::MicroProfilerInterface {
 public:
  void Reset() { count_ = 0; }

  uint32_t BeginEvent(const char* tag) override {
    const uint32_t index = count_++;
    if (index < kMaxOpTimings) {
      op_timings[index].tag = tag;
      op_timings[index].cycles = perf_get_mcycle64();
    }
    return index;
  }

  void EndEvent(uint32_t index) override {
    if (index < kMaxOpTimings) {
      op_timings[index].cycles = perf_get_mcycle64() - op_timings[index].cycles;
    }
  }

  void Print() const {
    if (count_ == 0) {
      puts("No operator timings recorded.");
      return;
    }

    const uint32_t recorded = count_ < kMaxOpTimings ? count_ : kMaxOpTimings;
#ifdef PRINT_OP_DETAILS
    puts("\nOp invocation,Op,Cycles");
    for (uint32_t i = 0; i < recorded; ++i) {
      printf("%u,%s,", (unsigned)i, op_timings[i].tag);
      perf_print_cycles(op_timings[i].cycles);
      putchar('\n');
    }
#endif

    printf("\n%-22s %7s %20s\n", "Operator", "Calls", "Total cycles");
    puts("---------------------- ------- --------------------");
    for (uint32_t i = 0; i < recorded; ++i) {
      const char* tag = op_timings[i].tag;
      uint32_t first = 0;
      while (strcmp(op_timings[first].tag, tag) != 0) ++first;
      if (first != i) continue;

      uint32_t calls = 0;
      uint64_t cycles = 0;
      for (uint32_t j = i; j < recorded; ++j) {
        if (strcmp(op_timings[j].tag, tag) == 0) {
          ++calls;
          cycles += op_timings[j].cycles;
        }
      }
      printf("%-22s %7u ", tag, (unsigned)calls);
      perf_print_cycles(cycles, 20);
      putchar('\n');
    }
    if (recorded != count_) {
      printf("Timing buffer full. %u op invocations omitted.\n",
             (unsigned)(count_ - recorded));
    }
  }

 private:
  uint32_t count_ = 0;
};

void print_duration(uint64_t cycles) {
  printf("Cycles: ");
  perf_print_cycles(cycles);
  putchar('\n');
  perf_print_time_ms(cycles);
}

}  // namespace

void tflm_run_inference(void) {
  reset_profile_state();

  printf("\n=== TFLM Functional Verification ===\n");
  printf("Model: %s (%d bytes)\n", MODEL_NAME, g_model_len);
  printf("Tensor arena: %u bytes\n", (unsigned)sizeof(tensor_arena));
  model_io_print_profile();

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("Model schema mismatch: got %d, expected %d\n", model->version(),
           TFLITE_SCHEMA_VERSION);
    return;
  }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);

  OpCycleProfiler profiler;
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena), nullptr, &profiler);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }

  TfLiteTensor* input_0 = interpreter.input(0);
  TfLiteTensor* input_1 = interpreter.input(1);
  TfLiteTensor* output = interpreter.output(0);

  if (input_0 == nullptr || input_1 == nullptr || output == nullptr) {
    printf("Model tensors are not available.\n");
    return;
  }

  const size_t sample_count = model_io_sample_count();
  uint64_t total_cycles = 0;

  for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
    printf("\n========== Running Test Case %u ==========\n", (unsigned)sample_index);
    
    model_io_prepare_input(input_0, sample_index);
    model_io_prepare_input(input_1, sample_index);

    printf("Running inference...\n");
    profiler.Reset();
    uint64_t start_cycles = perf_get_mcycle64();
    TfLiteStatus status = interpreter.Invoke();
    uint64_t cycles = perf_get_mcycle64() - start_cycles;
    
    total_cycles += cycles;

    if (status != kTfLiteOk) {
      printf("Invoke failed.\n");
      print_duration(cycles);
      profiler.Print();
      return;
    }

    printf("Inference complete.\n");
    printf("Output type: %d\n", (int)output->type);
    printf("Output bytes: %u\n", (unsigned)output->bytes);
        
    model_io_verify_output(output, sample_index);
    puts("End-to-end inference");
    print_duration(cycles);
    profiler.Print();
  }

  print_profile_summary();
  if (sample_count > 1) {
    printf("\nTotal for %u samples:\n", (unsigned)sample_count);
    print_duration(total_cycles);
  }
}