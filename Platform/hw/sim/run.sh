#!/bin/bash
# NPU RTL regression: bash run.sh [seed] [stall%] [latency]
set -e
cd "$(dirname "$0")"
SEED=${1:-1}; STALL=${2:-30}; LAT=${3:-10}
python3 gen.py "$SEED" all
iverilog -g2005 -o tb.vvp tb_npu.v ../srcs/NPU.v ../srcs/npu_core.v ../srcs/npu_loader.v \
    ../srcs/npu_writer.v ../srcs/npu_ram.v ../srcs/npu_ew.v ../srcs/npu_row.v ../srcs/npu_kmask.v
vvp -n tb.vvp +stall="$STALL" +latency="$LAT" | grep -E "DONE|ERROR"
python3 check.py
