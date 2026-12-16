#!/bin/bash
# D-cache random test: bash run_dcache.sh [seed] [+nob2b]
# Loads, stores (all byte masks), dirty evictions, fence.i clean_all walks and
# invalidates against a flat reference memory, with random memory latency.
# By default it also issues a request in the cycle the previous one completes,
# which is tighter than MEM.v ever does (exercises the late-store bypass).
set -e
cd "$(dirname "$0")"
S=../srcs/sources_1/imports
iverilog -g2005 -o tb_dcache.vvp tb_dcache.v $S/dcache_pro.v $S/way_32Bx512.v $S/data_block32B.v \
    $S/SDPBRAMD.v $S/tag_block18b.v $S/DistributedRAM.v $S/lru_1b.v
vvp -n tb_dcache.vvp +seed="${1:-1}" ${2:-} | grep -E "ops=|PASS|FAIL|ERROR|TIMEOUT"
