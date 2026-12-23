# BERT operator cycles

Set up the Python environment from the repository root.

```bash
bash analysis/setup_env.sh
```

The plotter reads a UART log that contains the per-operator cycle table. The platform's inference runner does not print that table, so it works only with logs in `analysis/logs/` from firmware built with an operator profiler. To capture the UART output of the current firmware, use `tools/run_board.py <main.bin> --log <file>`.

```bash
analysis/.venv/bin/python analysis/plot_op_cycles.py
```

The script uses the newest UART log and totals the grouped operator cycles across all samples in the latest BERT run once its summary has printed. It saves the pie chart in `analysis/plots/`. The percentages use the sum of the profiled operator cycles as their denominator.

To select an older log or also display the chart in a desktop window, run the plotter with a path or with `--show`.

```bash
analysis/.venv/bin/python analysis/plot_op_cycles.py path/to/uart.log
analysis/.venv/bin/python analysis/plot_op_cycles.py --show
```

## Offline graph fusion

From the repository root, regenerate the fully fused model. The rewriter finds fusion groups by operator type and tensor connections.

```bash
analysis/rewrite_bert_graph.sh Platform/sw/models/bert_medium_int8.tflite Platform/sw/models/bert_all_fusions.tflite
```

Pass `--header PATH.h` to also export the model as a C header. The firmware build does not need it.

See the matching and rewrite steps in [Graph rewriter implementation](graph_rewrite.md).
