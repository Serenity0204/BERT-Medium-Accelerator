#!/bin/bash
# tb_dcache_eq.v with the post-synthesis netlist of dcache_pro as the device
# under test, against the RTL of a git revision.
# Usage: bash netlist_dcache.sh [ref-rev] [cycles] [seed]
set -e
cd "$(dirname "$0")"
SIM=$(pwd)
S=$SIM/../srcs/sources_1/imports
V=${VIVADO:-/tools/Xilinx/Vivado/2024.1}
W=${WORK:-$SIM/netlist_work}
mkdir -p "$W/ref"
F="dcache_pro way_32Bx512 lru_1b DistributedRAM data_block32B SDPBRAMD tag_block18b"
for f in dcache_pro way_32Bx512 lru_1b data_block32B SDPBRAMD tag_block18b; do
    git show "${1:-7abe90b}:./../srcs/sources_1/imports/$f.v" |
        sed -E 's/\b(dcache_pro|way_32Bx512|lru_1b|data_block32B|SDPBRAMD|tag_block18b)\b/\1_ref/g' > "$W/ref/${f}_ref.v"
done
cat > "$W/synth.tcl" <<TCL
set_param general.maxThreads 4
read_verilog [list $(for f in $F; do printf '%s ' "$S/$f.v"; done)]
synth_design -top dcache_pro -part xc7a100tcsg324-1 -mode out_of_context -flatten_hierarchy full
write_verilog -mode funcsim -force $W/dcache_funcsim.v
TCL
cd "$W"
"$V/bin/vivado" -mode batch -source synth.tcl -nolog -nojournal > synth.log
"$V/bin/xvlog" --relax -sv -d NETLIST -d NOCOV "$SIM/tb_dcache_eq.v" dcache_funcsim.v ref/*.v \
    "$S/DistributedRAM.v" "$S/data_block32B.v" "$S/SDPBRAMD.v" "$S/tag_block18b.v" \
    "$V/data/verilog/src/glbl.v" > xvlog.log
"$V/bin/xelab" -L unisims_ver -L secureip tb glbl -s tbs -timescale 1ns/1ps > xelab.log
"$V/bin/xsim" tbs -R -testplusarg seed="${3:-1}" -testplusarg cycles="${2:-200000}" > sim.log
grep -E "^seed=|PASS|FAIL|^ERROR" sim.log
echo "consistency-check messages: $(grep -c MISMATCH sim.log)"
