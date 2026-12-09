# BERT-Medium Accelerator

## Run

From the repository root, program the FPGA and upload the firmware.

```bash
make -C Platform prog
make -C Platform run
```

Press `t` in the UART menu to run inference and print cycle counts. The default model is `Platform/sw/models/bert_all_fusions.tflite`.

## Accelerator

The NPU (`Platform/hw/srcs/NPU.v`) sits on the CFU port and reads and writes DDR through its own AXI master.
The CPU queues commands (CUSTOM-0, funct3 = 4, op in funct7[6:4]); the NPU runs them in order.

| Unit | File | Role |
|---|---|---|
| Loader | `npu_loader.v` | Burst DMA from DDR into the X and W buffers, plus an optional bias row |
| Core | `npu_core.v` | 8×16 INT8 MAC array, double-buffered W, TFLM-exact requantization |
| Writer | `npu_writer.v` | Writes INT8 output rows of any length and alignment back to DDR |
| EW unit | `npu_ew.v` | 4-lane elementwise MUL / ADD / SUB / squared-difference with TFLM rounding |

Software:

- `fully_connected.h`, `batch_matmul.h` and the QKV custom op send their GEMMs to the NPU (`project/npu_gemm.cc`).
- The INT8 ADD and the LayerNorm custom op use the EW unit.
- Attention softmax uses lookup tables built at Prepare.

The NPU has no hardware cache coherence. Before a job, software cleans the data cache (`fence.i`); afterwards it invalidates the output lines (`cbo.inval`).

## Result

All 5 public cases pass at 65 MHz (WNS +0.289 ns): **about 2.35 s per sample** (11.75 s for all 5), down from 89 s.

| Op | Cycles per sample |
|---|---|
| FusedLayerNormInt8 | 9.9M |
| FusedAttentionSoftmaxInt8 | 6.4M |
| FULLY_CONNECTED | 4.2M |
| TRANSPOSE | 3.0M |
| ADD | 2.6M |
| RESHAPE | 2.4M |
| FusedQkvInt8 | 1.4M |
| BATCH_MATMUL | 0.6M |

## Verification

- `Platform/hw/sim/run.sh [seed stall% latency]`: RTL regression against a bit-exact Python model, using an AXI memory model with random stalls.
- `Platform/hw/sim/netlist.sh`: the same testbench on Vivado's synthesized netlist. It catches Verilog that simulates and synthesizes differently.
- Lab menu `l` → `n` on the board: NPU self-test of GEMM and EW against a C reference, plus cycle costs.

## Custom memory layout

The model file is unchanged: `Platform/sw/models/bert_all_fusions.tflite`.

- Tensors stay in their normal TFLM layout in DDR.
  - The loader reads X rows (tokens) and W rows (output channels) directly from there.
  - A BATCH_MATMUL right-hand side without `adj_y` is read k-major, so no transpose is needed.
- The X buffer holds up to 4096/⌈K/4⌉ × 8 tokens, at most 128. Longer inputs are split into token chunks.
  - Each W buffer holds a block of 16 output channels, K ≤ 2048, plus 16 INT32 biases.
- LayerNorm keeps 16-byte aligned copies of gamma and beta, and uses a 5 × 512-byte scratch area.
- Q, K and V share one packed activation buffer aligned to 32 bytes.

For submission, include the modified `.tflite` and its converted `.h` under `Platform/sw/models/`. [SPEC](SPEC.md#submission)
