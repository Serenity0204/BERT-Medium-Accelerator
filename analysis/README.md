# BERT operator cycles

Set up the Python environment from the repository root.

```bash
bash analysis/setup_env.sh
```

Run the firmware from the repository root. Select `t` and wait for the inference summary. Use Ctrl+C to leave the UART terminal.

```bash
make -C Platform run
```

The uploader mirrors the FPGA's UART output to a timestamped file in `analysis/logs/` while showing it in the terminal. After inference, run the plotter.

```bash
analysis/.venv/bin/python analysis/plot_op_cycles.py
```

The script uses the newest UART log and totals the grouped operator cycles across all samples in the latest BERT run once its summary has printed. It saves the pie chart in `analysis/plots/`. The percentages use the sum of the profiled operator cycles as their denominator.

To select an older log or also display the chart in a desktop window, run the plotter with a path or with `--show`.

```bash
analysis/.venv/bin/python analysis/plot_op_cycles.py path/to/uart.log
analysis/.venv/bin/python analysis/plot_op_cycles.py --show
```
