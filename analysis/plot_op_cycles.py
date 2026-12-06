#!/usr/bin/env python3

import argparse
from collections import Counter
from pathlib import Path
import re

ANALYSIS_DIR = Path(__file__).resolve().parent
INFERENCE_HEADER = "=== TFLM Functional Verification ==="
TABLE_HEADERS = {"Operator Calls Total cycles", "Op,Calls,Total op cycles"}
ROW = re.compile(r"([A-Za-z][A-Za-z0-9_]*)[\s,]+(\d+)[\s,]+(\d+)")


def latest_log(log_dir):
    log_path = max(log_dir.glob("*.log"), default=None)
    if log_path is None:
        raise ValueError(f"No UART log in {log_dir}. Run inference first or pass a log path.")
    return log_path


def operator_cycles(text):
    _, header, latest = text.rpartition(INFERENCE_HEADER)
    if not header:
        latest = text
    elif "========== Summary ==========" not in latest:
        raise ValueError("The latest inference has not reached its summary.")

    cycles = Counter()
    samples = 0
    in_table = False
    first_row = False
    for line in latest.splitlines():
        columns = " ".join(line.split())
        if columns in TABLE_HEADERS:
            in_table = True
            first_row = True
        elif in_table:
            if first_row and columns and all(char in "- " for char in columns):
                continue
            match = ROW.fullmatch(columns)
            if not match:
                in_table = False
                continue
            operator, _, count = match.groups()
            cycles[operator] += int(count)
            if first_row:
                samples += 1
                first_row = False

    if not cycles:
        raise ValueError("No grouped operator cycle table found.")
    if not sum(cycles.values()):
        raise ValueError("All recorded operator cycle counts are zero.")
    return cycles, samples


def plot_cycles(cycles, samples, output, show):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    operators, values = zip(*cycles.most_common())
    total = sum(values)
    labels = [
        f"{op:<19}  {value:>15,}  {value / total:>7.2%}"
        for op, value in zip(operators, values)
    ]

    fig, ax = plt.subplots(figsize=(11, 5.6))
    wedges, _ = ax.pie(
        values, startangle=90, counterclock=False, colors=plt.get_cmap("tab20").colors,
        wedgeprops={"edgecolor": "white", "linewidth": 0.6},
    )
    ax.legend(
        wedges, labels, loc="center left", bbox_to_anchor=(1.02, 0.5),
        frameon=False, prop={"family": "monospace", "size": 10},
    )
    fig.suptitle("BERT cycles by operator type", fontsize=17)
    sample_label = "sample" if samples == 1 else "samples"
    fig.text(0.5, 0.9, f"{samples} {sample_label}  |  {total:,} profiled op cycles", ha="center")
    fig.subplots_adjust(left=0.03, right=0.57, top=0.85, bottom=0.05)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    print(f"Saved {output.resolve()} ({samples} samples, {len(operators)} op types)")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot grouped BERT operator cycles from a UART log.")
    parser.add_argument("log", nargs="?", type=Path, help="UART log. Defaults to the newest log.")
    parser.add_argument("--output", type=Path, help="PNG path. Defaults to analysis/plots/<log name>.png.")
    parser.add_argument("--show", action="store_true", help="Also display the chart on a desktop.")
    args = parser.parse_args()

    try:
        log = args.log or latest_log(ANALYSIS_DIR / "logs")
        cycles, samples = operator_cycles(log.read_text(encoding="utf-8", errors="replace"))
        output = args.output or ANALYSIS_DIR / "plots" / f"{log.stem}.png"
        plot_cycles(cycles, samples, output, args.show)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
