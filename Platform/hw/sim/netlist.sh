#!/bin/bash
# Post-synthesis functional sim of the NPU with the RTL testbench. It catches
# places where Vivado reads the Verilog differently from the RTL simulator.
#   bash netlist.sh [seed] [stall%] [latency] [test]   (test: netlist, probe, ctx, ...)
# Needs Vivado (VIVADO=/path/to/Vivado/2024.1). Synthesis takes ~5 min.
set -e
cd "$(dirname "$0")"
SIM=$(pwd)
SRCS=$SIM/../srcs
V=${VIVADO:-/tools/Xilinx/Vivado/2024.1}
W=$SIM/netlist_work
mkdir -p "$W"
if [ ! -f "$W/npu_funcsim.v" ] || [ -n "$(find "$SRCS" -name 'npu*.v' -newer "$W/npu_funcsim.v")" ] || [ "$SRCS/NPU.v" -nt "$W/npu_funcsim.v" ]; then
    cat > "$W/synth.tcl" <<TCL
read_verilog [list $SRCS/NPU.v $SRCS/npu_core.v $SRCS/npu_loader.v $SRCS/npu_writer.v $SRCS/npu_ram.v $SRCS/npu_ew.v $SRCS/npu_row.v $SRCS/npu_kmask.v $SRCS/npu_clk2x.v]
synth_design -top NPU -part xc7a100tcsg324-1 -mode out_of_context
write_verilog -mode funcsim -force $W/npu_funcsim.v
TCL
    (cd "$W" && "$V/bin/vivado" -mode batch -source synth.tcl -nolog -nojournal > synth.log)
fi
python3 gen.py "${1:-1}" "${4:-netlist}"
cp mem.hex cmds.hex "$W/"
cd "$W"
"$V/bin/xvlog" "$SIM/tb_npu.v" npu_funcsim.v "$V/data/verilog/src/glbl.v" > xvlog.log
"$V/bin/xelab" -L unisims_ver -L secureip tb_npu glbl -s tbs -timescale 1ns/1ps > xelab.log
"$V/bin/xsim" tbs -R -testplusarg stall="${2:-20}" -testplusarg latency="${3:-6}" | grep -E "DONE|ERROR"
cp mem_out.hex ew_out.txt "$SIM/"
cd "$SIM" && python3 check.py
