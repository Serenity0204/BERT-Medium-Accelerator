// Simple dual-port block RAM with byte write enables and a one-cycle read.
// Port A writes the bytes whose enables are set. Port B reads a whole word.
module npu_ram #(
    parameter NB = 8,          // bytes per word
    parameter DEPTH = 4096,
    parameter AW = 12
) (
    input clk,
    input [NB-1:0] we,
    input [AW-1:0] waddr,
    input [8*NB-1:0] wdata,
    input re,
    input [AW-1:0] raddr,
    output reg [8*NB-1:0] rdata
);
    (* ram_style = "block" *) reg [8*NB-1:0] mem [0:DEPTH-1];
    integer i;
    // Zero contents at configuration. Unwritten X rows share a DSP with written
    // ones; the result is exact for any value, but the simulator needs one.
    initial for (i = 0; i < DEPTH; i = i + 1) mem[i] = {8*NB{1'b0}};
    always @(posedge clk) begin
        for (i = 0; i < NB; i = i + 1)
            if (we[i]) mem[waddr][8*i +: 8] <= wdata[8*i +: 8];
    end
    always @(posedge clk) if (re) rdata <= mem[raddr];
endmodule
