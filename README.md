# BERT-Medium Accelerator

## Run

From `Platform/`, program the FPGA and upload the firmware:

```bash
make prog
make run
```

Press `t` in the UART menu to run the test inputs and print cycle counts.

- The firmware runs the custom model `Platform/sw/models/bert_npu.tflite` (see [Custom model](#custom-model-and-memory-layout)).
- The clock is 90 MHz (`PLATFORM_CLOCK_HZ` in `Platform/sw/app/platform_config.h`).
- Reprogram the FPGA before every firmware upload. A second upload onto a board that has already run firmware can corrupt memory.

## Result

All 5 public cases pass. Timing is met at 90 MHz (WNS +0.309 ns, WHS +0.009 ns) with the template's build script. The whole SoC uses 52,578 LUTs (83%), 238 DSPs (99%) and 132 block RAMs (98%).

| Version | Time per sample |
|---|---|
| Software only | about 89 s |
| This design | **about 86 ms** (432 ms for all 5; 83 to 90 ms per sample, 7.8M cycles on average at 90 MHz) |

The time per sample depends on the input, because the number of FFN2 columns and per-group k that the k-skip drops differs.

Cycles per inference, measured on the board at 90 MHz with the phase profiler (`APP_DEFINES=-DBERT_PHASE_PROF=1`, average of the 5 cases):

| Phase (8 layers together) | Cycles | Notes |
|---|---|---|
| FFN1 | 2.83M | Limited by the MAC array: 125 × 512 × 2048 MACs per layer at 384 per cycle |
| FFN2 | 0.88M | k-skip, per-group k-skip, merged W bursts, X straight from FFN1 |
| QKV, real-attention layers | 0.65M | 2 layers |
| V projection, degenerate layers | 0.62M | 6 layers |
| P·V and output FC, degenerate layers | 0.54M | One row each, limited by the AXI port |
| LN1 (ADD+LayerNorm) | 0.48M | Limited by the DDR reads and writes of the rows |
| LN2 (ADD+LayerNorm) | 0.48M | |
| softmax | 0.45M | 2 layers × 8 heads × 125 rows |
| context and output FC, real-attention layers | 0.38M | |
| attention scores | 0.19M | |
| Embedding (GATHER, ADD, LayerNorm) | 0.12M | |
| Other per-layer work | 0.01M | |
| Remaining builtins (pooler, classifier, mask) | 0.16M | From the total of a normal run |

The profiler build prints over the UART inside the inference, so the total it reports is much higher than a normal run's. The printing is not part of the phases above.

DDR runs on the memory controller's own clock, so a DDR access takes more CPU cycles at a higher CPU clock.

## Custom model and memory layout

**This submission uses a custom model and a custom memory layout.**

- Model: `Platform/sw/models/bert_npu.tflite`.
- It is produced from the original `bert_medium_int8.tflite` by `analysis/rewrite_bert_graph.sh`:

  ```bash
  bash analysis/rewrite_bert_graph.sh Platform/sw/models/bert_medium_int8.tflite \
      Platform/sw/models/bert_npu.tflite
  ```

- The build converts the `.tflite` into a C array itself (`Platform/sw/Makefile`), so no converted `.h` file is committed.
- `Platform/sw/project.mk` selects the model. It is tracked in git (the template's `.gitignore` skips it).

### Graph changes

The rewrite turns 358 operators into 19. All weights and quantization parameters keep their values. Only their order changes, as described below (W2 layout and FFN neuron order).

| Operator | Count | Replaces |
|---|---|---|
| `BertEmbedInt8` | 1 | Token GATHER, position ADD, LayerNorm |
| `BertLayerInt8` | 8 | One whole encoder layer: QKV, scores, mask, softmax, P·V, output FC, ADD, LayerNorm, FFN1 (fused activation), FFN2, ADD, LayerNorm |
| Unchanged builtins | 10 | Mask preprocessing (RESHAPE, CAST, QUANTIZE, SUB, MUL), pooler (STRIDED_SLICE, FULLY_CONNECTED, TANH), classifier FULLY_CONNECTED, DEQUANTIZE |

The fused kernels are in `Platform/sw/project/bert_fusions.cc`. Each step uses the same integer arithmetic as the TFLM reference kernel it replaces, so the outputs are bit-exact.

### Custom memory layout

- **FFN2 weights (W2) are stored k-major.** In the `.tflite`, each layer's [512][2048] W2 tensor is stored transposed, as [2048][512]. This lets the NPU skip a whole input channel by not reading its weight row (see k-skip below). The `f2_kmajor` option on `BertLayerInt8` records the layout.
- **The hidden neurons of each FFN are reordered.** The rows of W1, the entries of its bias and the rows of the k-major W2 move together, by one fixed permutation per layer (`analysis/ffn_order.txt`). FFN2 sums over the neurons in exact INT32 arithmetic, so the outputs are the same for every input. The original model stores one scale per W1 row, but TFLM applies the first one to all rows, so neuron 0 keeps its place and the other scales move with their rows. The order puts neurons that are active together next to each other, so the rows the k-skip keeps form fewer and longer bursts. It was computed offline from the neurons that are active on the 5 public cases and on 24 random inputs. It is a constant of the model and does not depend on the input at run time.
- **At run time, W2 is re-laid out per 24-column block** (24 is the number of columns of the MAC array). Prepare copies each layer's k-major W2 into a static buffer as [22][2048][24] (`g_w2_blocked` in `bert_fusions.cc`, 1.03 MB per layer, 8.3 MB in all). The last block holds 8 columns and is padded with zeros. One block's rows are then contiguous 24-byte rows, so the NPU reads a run of kept rows in one burst instead of one burst per row.
- **The V projection's output is stored per 24-column block too**, as [22][T][24] (T tokens), or as three blocks per 64-column head in the layers with real attention. It goes to a static buffer (`g_v_blocked`, 72 KB) instead of the V tensor, because the padded blocks are larger. P·V reads V as a k-major operand, so its rows of one block are contiguous and load in merged bursts.
- All other tensors keep the normal TFLM layout in DDR. The NPU reads X rows (tokens) and W rows (output channels) directly from there.
- **FFN1's output normally never reaches DDR.** The array writes it straight into the NPU's X buffer, where FFN2 reads it.
- The NPU's X buffer holds up to 128 tokens of up to 2048 bytes (4 banks × 4096 words). A second, small X buffer (64 KB, 128 tokens of up to 512 bytes) holds LayerNorm 1's output for FFN1. Each W buffer holds 24 output channels (K ≤ 2048) plus 24 INT32 biases, and the two W buffers are double-buffered.
- Row-unit jobs (ADD, LayerNorm, softmax) take rows of up to 512 bytes. ADD and LayerNorm rows are 4-byte aligned; softmax rows (125 bytes) may be unaligned.
- An NPU copy uses a constant 64 × 64 INT8 identity (4 KB, `.rodata`).

### Prepare-time preprocessing

These tables are built once, in each operator's Prepare. None of them depends on the input.

- **LayerNorm:**
  - mean thresholds and variance thresholds (for each INT8 result, the smallest sum that produces it), plus a table of inverse square roots;
  - 16-byte aligned copies of gamma and beta;
  - the constants of the LayerNorm's fixed-function units (`npu_ew.v`): a 24-bit multiplier and a rounding constant for each of the three MULs, two 25-bit multipliers and a constant for the SUB, the ADD and the residual ADD, and a table for the squared difference. Prepare proves every set equal to TFLite's arithmetic over the whole operand range. Both sides are monotonic, so it finds, for every output value, the operands where the reference first reaches it (for the ADDs and SUBs over all 65,536 operand pairs) and picks a constant that makes the hardware switch at exactly the same operands. The squared-difference table is checked entry by entry. A LayerNorm whose constants cannot be proven runs on the CPU. All 17 LayerNorms of this model are proven.
- **Softmax:**
  - per mask value, a table that folds the score rescale and the mask ADD (`pre[class][score]`);
  - the `exp` and accumulation tables of `reference_ops::Softmax`;
  - a flag that is set when every `pre` table is non-decreasing (monotone softmax, below).
- **Degenerate attention:** a layer is marked degenerate when the score rescale maps every INT8 score to the same value. Every softmax row of such a layer is then the same constant row. This is decided from the quantization parameters alone.
- **FFN2 weights:** the per-block copy of W2 described above (done once per weight tensor; a later Prepare of the same model reuses it).
- **TANH, and SUB or MUL with a constant 1-element operand:** a 256-entry lookup table per operator (`tflm_patches/.../sub.cc`, `mul.cc`, `tanh.cc`).

## Hardware

The NPU (`Platform/hw/srcs/NPU.v`) sits on the CFU port. It reads and writes DDR through the existing AXI master, with no change to the AXI interface or the memory map.

- The CPU queues commands with CUSTOM-0 (funct3 = 4) into a 16-entry queue, so it only stalls on WAIT.
- The NPU uses the CPU clock; it has no clock domain of its own.

| Unit | File | Role |
|---|---|---|
| Loader | `npu_loader.v` | Burst DMA from DDR into the X and W buffers, with an optional bias row, k-mask gather, merged bursts for contiguous W rows, and the per-group skip bits of each X load |
| Core | `npu_core.v` | 16 × 24 INT8 MAC array (16 tokens × 24 output channels, 384 MAC/cycle) with TFLM-exact requantization. The number of columns is the parameter `COLS` (16, 20 or 24) in `NPU.v` and `kNpuCols` in `npu_gemm.h` |
| X, W buffers | `npu_ram.v` | Block RAM with byte write enables |
| K-mask | `npu_kmask.v` | Records which FFN1 outputs are non-zero, for the FFN2 k-skip |
| Writer | `npu_writer.v` | Writes INT8 output rows of any length and alignment back to DDR |
| Elementwise units | `npu_ew.v` | Four small fixed-function units for ADD and LayerNorm: M (three MULs), A (SUB, ADD), L (the residual ADD, while the row loads) and Q (squared differences, 8 lanes) |
| Row unit | `npu_row.v` | Whole-row jobs: ADD, LayerNorm, ADD+LayerNorm and softmax |

### Optimizations

| Optimization | What it does |
|---|---|
| DSP packing | Two tokens share each DSP48 multiplier (two INT8 products per DSP), so the 16 × 24 array needs 192 DSPs instead of 384. The whole NPU uses 234 of the 240 DSPs. |
| Double-buffered W | The loader fills one W buffer while the array reads the other. |
| Exact FFN2 k-skip | An FFN1 output channel that is at the zero point for every token (clamped by the fused activation) adds nothing to FFN2. The k-mask records these channels while FFN1 runs, for each input. FFN2 then drops those columns of X and fetches only the kept rows of the k-major W2. The result is exact for any input. |
| Per-group k-skip (FFN2) | While X loads, the loader marks for each group of 16 tokens which k have a nonzero x + x_offset in some token of the group. FFN2's RUN then runs each group only over its marked k. The offset correction uses the number of k actually run, so the result stays exact. About half of FFN2's MACs are skipped. |
| Merged W bursts | A k-major W block stored with 24-byte rows (the per-block W2 copy) is fetched in bursts of up to 256 beats. With k-skip, a dropped row ends the burst. A run of rows that crosses a 4 KB boundary is sent as two bursts. The board's AXI path costs about 5 cycles per burst plus 1 per beat, so this roughly halves FFN2's W load time. |
| FFN1 → X buffer | FFN1 reads LayerNorm 1's rows from the small X buffer, and its requantized output goes into the big X buffer together with FFN2's per-group skip bits. This saves the DDR write of FFN1's output and the X load of FFN2. FFN2's kept W2 rows are stored at their own k. A row that was not fetched only ever meets x + x_offset = 0, so the result stays exact. |
| Blocked V | The V projection writes its output per 24-column block, so P·V loads it in merged bursts instead of one burst per row. |
| ADD+LayerNorm fusion | The residual ADD is computed while the second operand's row arrives from DDR, in place in the row buffer. It takes no pass of its own, and the sum is never written to DDR. |
| LayerNorm reuse | When a row has the same variance (and mean) as the previous row, the gain (and offset) step is skipped. |
| Monotone softmax | When the `pre` tables are monotone, the row maximum is collected while the row loads, so the separate max pass is not needed. The output row is written back while the next row is computed. |
| Embedding gather | The embedding's token rows are read through an offset table (one entry per token), so GATHER, ADD and LayerNorm become one NPU job. |
| Degenerate attention | In layers whose softmax is constant, only the V projection, one P·V row and one output-FC row are computed, then copied to all 125 tokens. |
| Two-wide drain | The array's results are requantized two columns per cycle, so the drain of one 16 × 24 tile overlaps less with the next tile's MACs. |
| LayerNorm → X forwarding | A LayerNorm job can write its output rows straight into the X buffer as well as to DDR, so the next GEMM (QKV or FFN1) does not reload them. |
| Two-wide softmax | The exp and accumulate passes handle two columns per cycle. Their tables are in block RAM with two read ports. |
| Writer queue | The writer takes the next row while it is still sending the current one (2-entry queue), so row-unit jobs do not stall on DDR writes. |
| LayerNorm pass overlap | A LayerNorm pass starts while the previous pass is still draining its pipeline. The front end of the next row (mean, squared differences, variance) runs while the current row's passes run. |
| LayerNorm offset cache | The row unit keeps the last 16 offset rows (beta − mean × gain) with their (mean, inverse std) key. A row with a cached key copies the offset instead of computing it (two passes). |
| LayerNorm in fewer passes | Each quantized step of TFLite's LayerNorm (two or three rounding multiplies) is one multiply-add with proven constants, so the gain, the offset and the output each take one pass. The squared differences come from a table, two words per cycle. In simulation, a row takes about 350 cycles. |

### NPU pipeline changes for a higher clock

Each change shortens a path that was too long. None changes a result. Timing is closed with RTL changes only; the build script and the constraints are the template's.

- `npu_core.v`: the k-mask update (`rec_we`, `rec_blk`, `rec_col`) is registered one stage after the requantize clamp. The mask is only read by a later job.
- `npu_loader.v`, read requests: the burst length, address and last-burst flag (four adders deep) are registered and used one cycle later. The next copy is computed while the current request waits for its handshake, so requests are not issued less often. In gather mode, dropped rows are skipped during that wait as well.
- `npu_loader.v`, read data: each beat is registered with its descriptor before the scatter (mask lookup, kept-byte ranks, lane select). `busy` stays high until that stage is empty.
- `npu_core.v`: bias words from the loader are registered before they are written into the bias memory, one two-word distributed RAM per column.
- `npu_row.v`: the reciprocal steps of softmax read the rounded product from the pass-3 pipeline register (`q4r`) instead of recomputing it. The value is the same and is ready in the same cycle.
- `npu_loader.v`: in gather mode, the end-of-rows compares for a step of 1 and of 4 run in parallel with the k-mask lookup, which then picks one.
- `npu_core.v`: the drain pipeline has 10 stages instead of 8. The tile read and the bias add are separate stages, and the zero-point clamp result is registered before row assembly and the k-mask update.
- `NPU.v`, `npu_row.v`: the command-queue read pointer and the row unit's X-buffer write enable carry a `max_fanout` attribute, so synthesis replicates their drivers.
- `npu_core.v`: the requantize shift amounts and rounding mask are registered from the configuration, which changes only while the core is idle.
- `npu_row.v`, softmax maximum: each class's candidate bytes are selected before the pipeline register, and each word's per-class maximum is registered once more before it updates the running maxima. The last update lands before the row can read them: the row reads them no earlier than three cycles after its last word.
- `npu_loader.v`, read data: the scatter has a second stage. The first looks up the beat's k-mask bits, the second packs the kept bytes and selects lanes. `busy` waits for both stages.
- `npu_loader.v`, read requests: the next row address for a step of 1 and of 4 is added in parallel with the k-mask lookup, which then picks one. The last-burst flag is `remaining <= 256 && remaining <= to_page`, which equals `ar_word + burst == row_words` because the burst is the smallest of the three.
- `npu_core.v`: the multiplier-input valid and accumulator clear are replicated (`max_fanout`); each drove the whole array. Each row's X operand register has one copy per 12 columns.
- `npu_row.v`, LayerNorm: each binary-search step for the mean and variance index takes two cycles (the threshold is registered, then compared). This adds 16 cycles per row, about 0.3% of an inference.
- `npu_core.v`: the buffer-select mux ends in one operand register set per array row and column, and each DSP uses its input, multiplier and output registers. So no logic sits between a register and a DSP, and the accumulators read a DSP register. The select signals are replicated (`max_fanout`).
- `npu_core.v`: the drain pipeline has 11 stages. The zero-point add and the clamp are separate stages, and the clamp's two compares run in parallel.
- `npu_loader.v`, read requests: the gather walk decides from registers only. The k-mask bits from the current row on are held in a shift register with the next mask word read ahead, and a down counter gives the remaining rows.
- `npu_core.v`: the group-skip scan reads two bitmap words (8 k) per cycle, so it keeps ahead of the array when few k are set.
- `npu_core.v`: every X and W buffer bank has its own copy of the read address register. One register driving block RAMs all over the chip was a critical path made of routing alone. The GEMM offsets are registered once more before their product.
- `npu_row.v`: the read addresses of the row buffers come from registers. The softmax's byte address and the second half-row's index have their own registers, so no adder sits in front of a buffer.
- `NPU.v`: the command queue is distributed RAM instead of 16 entries of flip-flops, and the row unit's table write port is registered. Tables are only read by jobs that start later.
- `npu_row.v`, LayerNorm: the offset-cache lookup has its own state, which adds one cycle per row.
- `npu_row.v`, softmax: the row sum's leading-zero count and the output rounding mask are registered before they are used.
- `npu_loader.v`: the data lane select no longer waits for the row-length test, which only gates the write.

## Software

- `fully_connected.h` and `batch_matmul.h` (in `Platform/sw/tflm_patches`) send their GEMMs to the NPU through `project/npu_gemm.cc`. The fused layer uses the same driver.
- TRANSPOSE and large RESHAPE copies are identity GEMMs on the NPU (multiplier 2^30, shift 1, which is exact).
- QUANTIZE (float → INT8) reuses the previous element's result when the input repeats. The attention mask is runs of 1.0 and 0.0, and each conversion is a software float division.
- The row unit's LayerNorm tables (about 1,700 writes per LayerNorm, read from DDR while the NPU keeps it busy) are written in 16 parts, one after each column block of a GEMM that is being issued: LayerNorm 1's during the V projection, LayerNorm 2's during FFN1. The softmax row of a degenerate layer is computed while the last commands of its V projection run. So this CPU work runs while the NPU computes.

### Cache coherence

The NPU has no hardware cache coherence.

- Before a job, the driver writes back the data cache (`fence.i`).
- After a job, it invalidates the output lines (`cbo.inval`).
- Inside the fused encoder layers, the full write-back runs only before the first layer. Later layers read and write only NPU-written buffers, so they clean just the one CPU-written softmax row of a degenerate layer (`cbo.clean` per line). A `fence.i` costs about 3000 cycles and also empties the I-cache.

### CPU changes for a higher clock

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
- `IterDivider.v`, `MUL_DIV_top.v`: the 21-stage pipelined SRT divider (about 3.9k LUTs) is replaced by a radix-2 divider (about 300 LUTs, 35 cycles instead of 21). The inference runs only a few divides, in setup code. This freed the fabric: LUT use went from 95% to 87%, and routing is no longer congested. `SRTDivider.v` is no longer used.
- `ALU_top.v`: the ALU uses one carry chain for ADD and SUB (inverted operand and carry-in) and takes the shift amount straight from the operand. Before, SUB negated the operand in a separate carry chain, and the shifter's amount came after that negation.
- `Exec.v`, `Backend_top.v`: branch and jump targets come from their own adder (pc or rs1, plus the immediate) instead of the ALU output, so the shifter is not on the path to the fetch PC. The target adder and the branch compare read the forwarded operands directly: a branch always finishes in its first EX cycle, when the held-operand mux selects them anyway.
- `dcache_pro.v`: the cache-input select uses registered flags for the held-miss states, the `fence.i` walk states and RECOMP, like `idle_r`. Each flag always equals its decode of the state.
- `Frontend_top.v`, `PipelineCtrl.v`, `Backend_top.v`: a branch or jump redirect reaches the fetch unit one cycle later, from registers. In that extra cycle, ID is cleared again, so a wrong-path instruction fetched in the meantime is dropped. This takes the branch compare off the paths into the fetch PC, the instruction queues and the I-cache. A taken branch costs one more cycle.
- `dcache_pro.v`, `MEM.v`: a load's byte or halfword is extracted from each way's data in parallel, and the way-hit signal picks the result last. Before, the way was chosen first and the extraction came after it.
- `Exec.v`, `ForwardUnit.v`, `Backend_top.v`: the forwarding compares (EX rs against MEM and WB rd) are registered. Each match bit is computed a cycle early from the values the registers will hold next: an EX rs register loads the ID field when EX is enabled, the MEM rd register loads its input when MEM is enabled, and WB is enabled every cycle. Clears are left out: a cleared EX is a bubble, and a cleared MEM or WB register has its write enable at 0, which the select still checks.
- `Register.v`: the register file is distributed RAM (two copies, one per read port) instead of flip-flops. One valid flip-flop per register makes a register read as its reset value until its first write after a reset. The register file has its own copy of the reset.
- `BTB.sv`: the entries are distributed RAM. Only the valid bits are flip-flops with a reset, and an entry whose valid bit is clear is never used.
- `MEM.v`, `SDPBRAMD.v`, `way_32Bx512.v`, `data_block32B.v`: the data RAM word and the write-bypass bytes go to the load extraction separately and are merged in its last gates, together with the way hit. The write-back result is selected in the same step.
- `dcache_pro.v`: both ways share one write-data bus, the victim way of a miss is registered when the miss leaves IDLE (nothing changes the LRU bit until the miss ends), and the next state is written so that the tag compare enters the last gate.
- `BranchUnit.v`, `Backend_top.v`: the branch flush is built with the three raw compares (equal, signed less, unsigned less) as the last inputs. The prediction, compare type, jump and `fence.i` terms are combined first, so only two logic levels follow the compare carry chains.
- `dcache_pro.v`, `MEM.v`: the cache RAM index is selected in one step from the two registered addresses (the EX/MEM register and the MMU) and MEM's registered select, instead of through MEM's mux and then the cache's own. The held-miss and `fence.i` walk index is chosen in parallel.
- `dcache_pro.v`: the registered state flags and the dirty, valid and LRU RAM writes come from forms in which the two way-match signals are the last inputs: in IDLE, explicit expressions; in the other states, a copy of the state machine without its IDLE branch, so it has no path from the tag compare. The original blocks still drive the state register and the other outputs, and a simulation-only check compares both forms every cycle.
- `dcache_pro.v`: a miss write-back takes its victim way from the LRU bit registered a cycle earlier. WM is entered only from IDLE on the same set, and nothing writes that set's LRU bit in between.
- `dcache_pro.v`: the held-miss and `fence.i` walk index is one register (`alt_r`), loaded with the next walk index when the next state is a walk state and with the next hold index otherwise, so the state flags no longer select it in front of the tag RAM address. A simulation-only check compares it with the old select. The IDLE dirty, valid and LRU write enables are the tag-equal and valid bits ANDed with terms that do not depend on the tag compare.
- `Exec.v`, `Backend_top.v`: the registered MEM forwarding match also includes the MEM register's write enable (its next value), so each forwarding mux is one 6-input function. The flush and EX clear nets are replicated (`max_fanout`), as is MEM's address select.
- `Exec.v`, `Backend_top.v`: the registered WB forwarding match includes the WB register's write enable in the same way.
- `dcache_pro.v`, `way_32Bx512.v`, `lru_1b.v`: the valid, dirty and LRU bits are written one cycle later, from registers, and forwarded to a read of the same set. Every read sees what it saw with an immediate write.
- `Backend_top.v`: the "ID holds a memory operation" flag that admission checks is decoded before the ID register, not after it. A simulation-only check compares it with the old decode every cycle.
- `Register.v`: the register file has its own two-stage copy of the reset. The file writes on the falling edge, so the shared reset had only half a cycle to reach it.
- `lB_queue.v`: the queue is full when the top bit of its count is set (the depth is a power of two), instead of a full compare.
- `Exec.v`: the forwarding selects are registered (not just the matches), and the operand held after an instruction's first EX cycle is a fourth input of the same mux.
- `ALU_top.v`, `Backend_top.v`: SLT and SLTU come from the adder's borrow. The sum and the borrow join the EX result in one last gate; all other results are collected before it. SRL and SRA share one shifter.
- `Backend_top.v`: the register-number compares of the load-use check are made a cycle ahead, like the forwarding matches.
- `icache_plus.v`, `I_bus.v`, `Fetch_ctrl.v`: the I-cache's tag compare is the last input of the PC and fetch enables. The valid bits are read with the request's index, without the state mux in front.
- `dcache_pro.v`: the next-state flags and the data-valid flag are built from two tag results (any match, a match on a dirty way), with everything else collected first.
- `mmu_cache_ctrl.v`, `mmu.v`: the MMU's response register holds both ways' words and the way select, and the way is chosen after it. Before, the D-cache tag compare selected the word in front of the 32-bit register. The value is the same in every cycle.
- `MEM.v`, `dcache_pro.v`, `way_32Bx512.v`, `data_block32B.v`: the fast load's word offset comes straight from the EX/MEM address, through its own word select. In the cycles that use it, the address select always picks that address. This takes the MMU's address off the path to the write-back result. A simulation-only check compares the two selects.

### Build settings

`Platform/sw/project.mk` adds `-msmall-data-limit=0`. The platform's linker script does not place `.sbss` between `__bss_start` and `__bss_end`, so crt0 would not zero small globals. With this flag the compiler puts them in `.bss`.

### Platform files

The platform's own files are the course template's versions, byte for byte: `build_SoC.tcl`, the constraints, the block design and its IP settings, the AXI bridges, the cycle counter (`CSR.v`), the makefiles, the uploader, the menu, the inference runner and the linker script. Only `PLATFORM_CLOCK_HZ` differs in `platform_config.h`.

## Verification

- **RTL regression:** `Platform/hw/sim/run.sh [seed stall% latency [group]]` runs every unit against a bit-exact Python model (`gen.py`), on an AXI memory model with random stalls and latency. The `gs` group (run separately, as the testbench memory is full) covers the per-group k-skip and merged W bursts: X with whole, per-group and single dead columns, partial last groups, T over 128, K not a multiple of 4, an x_offset with no INT8 zero, and an FFN-like record → gather → group-skip chain. The `ffx` group covers the chain LayerNorm → small X buffer → FFN1 → X buffer → FFN2. The `lnf` and `lnfx` groups cover the LayerNorm with the constants of this model's 17 LayerNorms and of random ones, and all cache cases. The regression was also run with random values in every register and memory at power-up, so that a result cannot depend on state left over from before a reset.
- **Netlist simulation:** `Platform/hw/sim/netlist.sh` runs the same testbench on Vivado's synthesized netlist. It catches Verilog that simulates and synthesizes differently.
- **Divider and ALU:** random tests against the RISC-V rules (divider, 40 000 cases with all corner operands) and against the previous ALU (2 million cases).
- **CPU pipeline:** during development, the whole CPU (with its AXI bridges, a memory model with random latency and a UART model) runs a test program of branches, calls, loads and stores of every width, multiplies and divides. Its register-writeback trace is compared with the trace of the CPU before the timing changes, and its UART output with the same program compiled for the host. Simulation-only checks also compare the registered forwarding selects, the branch flush and the cache index against their direct forms every cycle.
- **CPU and D-cache lockstep:** `run_cpu_eq.sh` and `run_dcache_eq.sh` run the current CPU (on random programs from `gen_cpu.py`) and the current D-cache (on random requests) next to the version of a given git revision and compare their outputs every cycle. `run_cpu_units.sh` does the same for the instruction queue and checks the predecode. `netlist_dcache.sh` repeats the D-cache check with the synthesized netlist.
- **D-cache test:** `Platform/hw/sim/run_dcache.sh [seed]` runs random loads and stores (all byte masks), dirty evictions, `fence.i` write-back walks and invalidates against a reference memory, with random memory latency. By default it also sends a request in the same cycle the previous one completes, which is tighter than the CPU ever does. That exercises the late store write.
- **Host emulator:** `Platform/sw/host/` runs the firmware's model code on a PC with a C++ model of the NPU.
  - It runs the 5 public cases through both the NPU path and the CPU fallback path.
  - It aborts if a monotone softmax row's maximum differs from the true maximum.
- **Board self-test:** lab menu `l` → `n` tests GEMM, ADD, ADD+LayerNorm and copies against a C reference.
