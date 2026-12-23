#!/bin/bash
# Lockstep D-cache equivalence (tb_dcache_eq.v): working tree against a git
# revision. Usage: bash run_dcache_eq.sh [ref-rev] [cycles] [seeds...]
# REF must be the last revision before the change being checked. WORK sets the
# build directory.
set -e
cd "$(dirname "$0")"
SIM=$(pwd)
S=${SRC:-$SIM/../srcs/sources_1/imports}
REF=${1:-7abe90b}; CYC=${2:-2000000}; shift 2 2>/dev/null || shift $#
W=${WORK:-$SIM/eq_work}
rm -rf "$W"; mkdir -p "$W/ref"
for f in dcache_pro way_32Bx512 lru_1b DistributedRAM data_block32B SDPBRAMD tag_block18b; do
    git show "$REF:Platform/hw/srcs/sources_1/imports/$f.v" |
        sed -E 's/\b(dcache_pro|way_32Bx512|lru_1b|data_block32B|SDPBRAMD|tag_block18b)\b/\1_ref/g' > "$W/ref/${f}_ref.v"
done
# DistributedRAM itself is unchanged: take the working tree's only
rm "$W/ref/DistributedRAM_ref.v"
verilator --binary --timing -Wno-fatal -O3 --x-assign 0 --top-module tb -Mdir "$W/obj" -j 4 \
    tb_dcache_eq.v "$W"/ref/*.v $S/dcache_pro.v $S/way_32Bx512.v $S/lru_1b.v \
    $S/DistributedRAM.v $S/data_block32B.v $S/SDPBRAMD.v $S/tag_block18b.v > "$W/build.log" 2>&1 ||
    { tail -30 "$W/build.log"; exit 1; }
for s in "${@:-1}"; do
    "$W/obj/Vtb" +seed=$s +cycles=$CYC > "$W/seed$s.log" &
done
wait
for s in "${@:-1}"; do
    grep -E "^seed=|PASS|FAIL|ERROR" "$W/seed$s.log"
    echo "consistency-check messages: $(grep -c MISMATCH "$W/seed$s.log")"
done
