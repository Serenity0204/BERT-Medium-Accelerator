# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

- Run make run with the flag to see the per-operator launch cycles
```bash
make run PRINT_OP_DETAILS=1
```

## Operator cycle analysis

Set up the Python environment once from the repository root. The setup script creates `analysis/.venv` and installs the dependencies listed in [analysis/requirements.txt](analysis/requirements.txt).

```bash
bash analysis/setup_env.sh
```

Launch the firmware and select `t` in the terminal. Once the inference summary appears, press Ctrl+C to return to the shell. Each launch saves the FPGA's UART output to a timestamped log in `analysis/logs/` while displaying it in the terminal.

```bash
make -C Platform run
```

Generate a pie chart from the newest UART log.

```bash
analysis/.venv/bin/python analysis/plot_op_cycles.py
```

The script adds the cycles for each operator type across the samples in the latest inference run. Each slice shows that operator's share of the total profiled operator cycles. The PNG is saved in `analysis/plots/`.

Pass a log path to plot an older run, or add `--show` to also display the chart in a desktop window.

```bash
analysis/.venv/bin/python analysis/plot_op_cycles.py path/to/uart.log
analysis/.venv/bin/python analysis/plot_op_cycles.py --show
```
