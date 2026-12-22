#!/bin/bash
# See tb_cpu_units.v. Usage: bash run_cpu_units.sh [ref-rev]
set -e
cd "$(dirname "$0")"
SIM=$(pwd)
S=$SIM/../srcs/sources_1/imports
W=${WORK:-$SIM/eq_work}
rm -rf "$W"; mkdir -p "$W"
git show "${1:-7abe90b}:./../srcs/sources_1/imports/lB_queue.v" | sed 's/\bIB_queue\b/IB_queue_ref/' > "$W/lB_queue_ref.v"
# the predecode lines as they are in Backend_top.v
sed -n '/^wire if_is_load /,/^wire if_is_fencei /p' $S/Backend_top.v > "$W/predecode.vh"
verilator --binary --timing -Wno-fatal -O3 --top-module tb -Mdir "$W/obj" -j 4 +incdir+"$W" \
    +incdir+"$S" +incdir+"$SIM/../srcs/sources_1" tb_cpu_units.v "$W/lB_queue_ref.v" $S/lB_queue.v \
    $S/Control.v > "$W/build.log" 2>&1 || { grep -m10 -A5 Error "$W/build.log"; exit 1; }
"$W/obj/Vtb" | grep -E "queue|PASS|FAIL"
