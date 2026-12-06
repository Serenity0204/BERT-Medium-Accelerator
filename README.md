# BERT-Medium Accelerator

## Run

From the repository root, program the FPGA and upload the firmware.

```bash
make -C Platform prog
make -C Platform run
```

Press `t` in the UART menu to run inference and print cycle counts. The default model is `Platform/sw/models/bert_all_fusions.tflite`.

## Custom memory layout

- LayerNorm uses a 512-byte INT8 scratch row. Attention Softmax uses a 125-byte INT8 scratch row.
- Q, K, and V share one packed activation buffer aligned to 32 bytes.
- NPU A/B BRAMs hold INT8 input tiles. C BRAM holds INT32 GEMM results.

For submission, include the modified `.tflite` and its converted `.h` under `Platform/sw/models/`. [SPEC](SPEC.md#submission)
