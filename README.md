# BERT-Medium Accelerator

## Run

From `Platform/`, program the FPGA and upload the firmware:

```bash
make prog
make run
```

Press `t` in the UART menu to run the test inputs and print cycle counts.

- The firmware runs the custom model `Platform/sw/models/bert_npu.tflite` (see [Custom model](#custom-model-and-memory-layout)).
- The clock is 70 MHz (`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`).
- Reprogram the FPGA before every firmware upload. A second upload onto a board that has already run firmware can corrupt memory.

## Result

All 5 public cases pass. Timing is met at 70 MHz (WNS +0.039 ns, WHS +0.010 ns).

| Version | Time per sample |
|---|---|
| Software only | about 89 s |
| This design | **about 191 ms** (957 ms for all 5; 172 to 210 ms per sample, 13.4M cycles on average at 70 MHz) |

Cycles per inference, measured on the board with the phase profiler (`APP_DEFINES=-DBERT_PHASE_PROF=1`):

The time per sample depends on the input, because the number of FFN2 columns that the k-skip drops differs.

| Phase (8 layers together) | Cycles | Notes |
|---|---|---|
| FFN1 | 4.14M | At the MAC limit: 8 × 125 × 512 × 2048 MAC / 256 per cycle |
| FFN2 | 2.69M | k-skip; would be 4.1M without it |
| LN2 (ADD+LayerNorm) | 1.12M | |
| LN1 (ADD+LayerNorm) | 1.05M | |
| V projection, degenerate layers | 0.93M | 6 layers |
| QKV, real-attention layers | 0.85M | 2 layers |
| P·V and output FC, degenerate layers | 0.62M | |
| softmax | 0.60M | 2 layers × 8 heads × 125 rows |
| context and output FC, real-attention layers | 0.52M | |
| attention scores | 0.30M | |
| Prepare tables and other per-layer work | 0.17M | |
| Embedding (`BertEmbedInt8`) | 0.23M | |
| Remaining builtins (pooler, classifier, mask) | 0.15M | |

The profiler waits for the NPU at each phase boundary, so its total is a little higher than a normal run.

DDR runs on the memory controller's own clock, so a DDR access takes more CPU cycles at a higher CPU clock. The cycle counts are about 1% higher than at 65 MHz, and the time is about 6% lower.

## Custom model and memory layout

**This submission uses a custom model and a custom memory layout.**

- Model: `Platform/sw/models/bert_npu.tflite`.
- Converted C header: `Platform/sw/models/bert_npu.h`.
- Both are produced from the original `bert_medium_int8.tflite` by `analysis/rewrite_bert_graph.sh`:

  ```bash
  bash analysis/rewrite_bert_graph.sh Platform/sw/models/bert_medium_int8.tflite \
      Platform/sw/models/bert_npu.tflite --header Platform/sw/models/bert_npu.h
  ```

- The build converts the `.tflite` itself (`Platform/sw/Makefile`), so `bert_npu.h` is provided only for the submission rule.

### Graph changes

The rewrite turns 358 operators into 19. All weights and quantization parameters are copied unchanged, except for the W2 layout described below.

| Operator | Count | Replaces |
|---|---|---|
| `BertEmbedInt8` | 1 | Token GATHER, position ADD, LayerNorm |
| `BertLayerInt8` | 8 | One whole encoder layer: QKV, scores, mask, softmax, P·V, output FC, ADD, LayerNorm, FFN1 (fused activation), FFN2, ADD, LayerNorm |
| Unchanged builtins | 10 | Mask preprocessing (RESHAPE, CAST, QUANTIZE, SUB, MUL), pooler (STRIDED_SLICE, FULLY_CONNECTED, TANH), classifier FULLY_CONNECTED, DEQUANTIZE |

The fused kernels are in `Platform/sw/project/bert_fusions.cc`. Each step uses the same integer arithmetic as the TFLM reference kernel it replaces, so the outputs are bit-exact.

### Custom memory layout

- **FFN2 weights (W2) are stored k-major.** In the `.tflite`, each layer's [512][2048] W2 tensor is stored transposed, as [2048][512]. This lets the NPU skip a whole input channel by not reading its weight row (see k-skip below). The `f2_kmajor` option on `BertLayerInt8` records the layout.
- All other tensors keep the normal TFLM layout in DDR. The NPU reads X rows (tokens) and W rows (output channels) directly from there.
- The NPU's X buffer holds up to 128 tokens. Each W buffer holds 16 output channels (K ≤ 2048) plus 16 INT32 biases, and the two W buffers are double-buffered.
- Row-unit jobs (ADD, LayerNorm, softmax) take rows of up to 512 bytes. ADD and LayerNorm rows are 4-byte aligned; softmax rows (125 bytes) may be unaligned.
- An NPU copy uses a constant 64 × 64 INT8 identity (4 KB, `.rodata`).

### Prepare-time preprocessing

These tables are built once, in each operator's Prepare. None of them depends on the input.

- **LayerNorm:**
  - mean thresholds and variance thresholds (for each INT8 result, the smallest sum that produces it), plus a table of inverse square roots;
  - 16-byte aligned copies of gamma and beta.
- **Softmax:**
  - per mask value, a table that folds the score rescale and the mask ADD (`pre[class][score]`);
  - the `exp` and accumulation tables of `reference_ops::Softmax`;
  - a flag that is set when every `pre` table is non-decreasing (monotone softmax, below).
- **Degenerate attention:** a layer is marked degenerate when the score rescale maps every INT8 score to the same value. Every softmax row of such a layer is then the same constant row. This is decided from the quantization parameters alone.
- **TANH, and SUB or MUL with a constant 1-element operand:** a 256-entry lookup table per operator (`tflm_patches/.../sub.cc`, `mul.cc`, `tanh.cc`).

## Hardware

The NPU (`Platform/hw/srcs/NPU.v`) sits on the CFU port. It reads and writes DDR through the existing AXI master, with no change to the AXI interface or the memory map.

- The CPU queues commands with CUSTOM-0 (funct3 = 4) into a 16-entry queue, so it only stalls on WAIT.
- The NPU uses the CPU clock; it has no clock domain of its own.

| Unit | File | Role |
|---|---|---|
| Loader | `npu_loader.v` | Burst DMA from DDR into the X and W buffers, with an optional bias row and k-mask gather |
| Core | `npu_core.v` | 16 × 16 INT8 MAC array (256 MAC/cycle) with TFLM-exact requantization |
| K-mask | `npu_kmask.v` | Records which FFN1 outputs are non-zero, for the FFN2 k-skip |
| Writer | `npu_writer.v` | Writes INT8 output rows of any length and alignment back to DDR |
| EW unit | `npu_ew.v` | 4-lane elementwise MUL / ADD / SUB / squared-difference with TFLM rounding |
| Row unit | `npu_row.v` | Whole-row jobs: ADD, LayerNorm, ADD+LayerNorm and softmax |

### Optimizations

| Optimization | What it does |
|---|---|
| DSP packing | Two tokens share each DSP48 multiplier (two INT8 products per DSP), so the 16 × 16 array uses 184 of the 240 DSPs. |
| Double-buffered W | The loader fills one W buffer while the array reads the other. |
| Exact FFN2 k-skip | An FFN1 output channel that is at the zero point for every token (clamped by the fused activation) adds nothing to FFN2. The k-mask records these channels while FFN1 runs, for each input. FFN2 then drops those columns of X and fetches only the kept rows of the k-major W2. The result is exact for any input. |
| ADD+LayerNorm fusion | The residual ADD runs inside the LayerNorm job. The sum stays in the row buffer and is never written to DDR. |
| LayerNorm reuse | When a row has the same variance (and mean) as the previous row, the gain (and offset) step is skipped. |
| Monotone softmax | When the `pre` tables are monotone, the row maximum is collected while the row loads, so the separate max pass is not needed. The output row is written back while the next row is computed. |
| Embedding gather | The embedding's token rows are read through an offset table (one entry per token), so GATHER, ADD and LayerNorm become one NPU job. |
| Degenerate attention | In layers whose softmax is constant, only the V projection, one P·V row and one output-FC row are computed, then copied to all 125 tokens. |

### NPU pipeline changes for 70 MHz

Each change adds a register stage to a path that was too long at 70 MHz. None changes a result.

- `npu_core.v`: the k-mask update (`rec_we`, `rec_blk`, `rec_col`) is registered one stage after the requantize clamp. The mask is only read by a later job.
- `npu_loader.v`, read requests: the burst length, address and last-burst flag (four adders deep) are registered and used one cycle later. The next copy is computed while the current request waits for its handshake, so requests are not issued less often. In gather mode, dropped rows are skipped during that wait as well.
- `npu_loader.v`, read data: each beat is registered with its descriptor before the scatter (mask lookup, kept-byte ranks, lane select). `busy` stays high until that stage is empty.
- `npu_ew.v`: the square and the output pre-shift are separate stages (13 stages instead of 12). The unit is used through its `can_push`/`has_result` handshake, so the extra stage needs no other change.

## Software

- `fully_connected.h` and `batch_matmul.h` (in `Platform/sw/tflm_patches`) send their GEMMs to the NPU through `project/npu_gemm.cc`. The fused layer uses the same driver.
- TRANSPOSE and large RESHAPE copies are identity GEMMs on the NPU (multiplier 2^30, shift 1, which is exact).
- QUANTIZE (float → INT8) reuses the previous element's result when the input repeats. The attention mask is runs of 1.0 and 0.0, and each conversion is a software float division.

### Cache coherence

The NPU has no hardware cache coherence.

- Before a job, the driver writes back the data cache (`fence.i`).
- After a job, it invalidates the output lines (`cbo.inval`).

### CPU changes for 65 and 70 MHz

The CPU's critical paths ran from the branch and D-cache decisions into the frontend's enables and into the D-cache RAMs. These changes in `Platform/hw/srcs/sources_1/imports/` fix this:

- `Backend_top.v`, `RAS.v`, `PipelineCtrl.v`: the frontend redirect is `redirect_flush | RAS prediction`. The RAS prediction no longer passes through its own `redirect_flush` gate first, which the OR makes redundant. The logic is unchanged.
- `lB_queue.v`: the instruction queue has one spare storage slot, so a write needs only `push`. It no longer depends on pop (the backend's admission decision) or on flush. The queue behaves exactly as before.
- `PipelineCtrl.v`: a load or store directly behind another one now waits for the first to finish, instead of being admitted on the same-cycle D-cache hit. This removes the D-cache tag compare from the admission path. It costs about 1% more cycles, which the higher clock more than repays.
- `MEM.v`: the D-cache's address, data and mask now come from a registered select. Before, the select was computed in the same cycle from the request pulse and the fast-path checks. The slow path (LSU and MMU) never sends a request before the cycle after dispatch, so the register makes the same choice whenever the cache is in use.
- `dcache_pro.v`: the choice between the live request and the held miss fields uses a registered `idle` flag instead of decoding the state. The flag always equals `state == IDLE`.
- `dcache_pro.v`, `way_32Bx512.v`, `data_block32B.v`: on a store hit, the data RAM is written one cycle later, from registers. The dirty bit is still set in the same cycle. A read of the same set in the cycle of the late write gets the new bytes through the RAM's existing same-address bypass. A line refill can never coincide with a late write.
- `BTB.sv`: a branch's entry is written one cycle after the branch resolves. An entry only ever holds the fixed target of a direct branch at its PC, so a lookup that misses the not-yet-written entry just predicts not-taken, and EX checks that.
- `RAS.v`: the return-address slot above the top of the stack is written whenever ID holds a call, without waiting for the redirect decision. The stack pointer still moves only when the call is accepted. A write that is not accepted only changes a slot that holds no entry.
- `Backend_top.v`: the early return-target check uses the register value directly, so it applies only to `jalr` with offset 0 (every `ret`). Any other `jalr` takes the always-flush fallback, which is always correct.

### Linker script

`Platform/sw/runtime/linker.ld` now places `.sdata`, `.srodata` and `.sbss` inside the normal sections. Before this fix, `.sbss` was placed after `__bss_end`, so crt0 never zeroed small globals.

## Verification

- **RTL regression:** `Platform/hw/sim/run.sh [seed stall% latency]` runs every unit against a bit-exact Python model (`gen.py`), on an AXI memory model with random stalls and latency.
- **Netlist simulation:** `Platform/hw/sim/netlist.sh` runs the same testbench on Vivado's synthesized netlist. It catches Verilog that simulates and synthesizes differently.
- **D-cache test:** `Platform/hw/sim/run_dcache.sh [seed]` runs random loads and stores (all byte masks), dirty evictions, `fence.i` write-back walks and invalidates against a reference memory, with random memory latency. By default it also sends a request in the same cycle the previous one completes, which is tighter than the CPU ever does. That exercises the late store write.
- **Host emulator:** `Platform/sw/host/` runs the firmware's model code on a PC with a C++ model of the NPU.
  - It runs the 5 public cases through both the NPU path and the CPU fallback path.
  - It aborts if a monotone softmax row's maximum differs from the true maximum.
- **Board self-test:** lab menu `l` → `n` tests GEMM, EW and copies against a C reference.
