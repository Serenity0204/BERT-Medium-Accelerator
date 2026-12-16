// K-skip mask: one bit per output column of a recorded GEMM (up to 2048), set
// when any drained value of that column differs from the output zero point.
// A later GEMM whose input is that output can then drop every k whose bit is
// clear: (x + x_off) is zero there for all rows, so the products vanish.
//
// 128 words of 16 bits (word = 16-column block). clear resets the valid bits
// in one cycle; an invalid word reads as zero. Two asynchronous read ports.
module npu_kmask (
    input clk,
    input rst_n,
    input clear,
    input set_we,
    input [6:0] set_blk,
    input [3:0] set_col,
    input [6:0] addr_a,
    output [15:0] data_a,
    input [6:0] addr_b,
    output [15:0] data_b,
    output reg [11:0] count
);
    reg [15:0] mem [0:127];
    reg [127:0] valid;
    wire [15:0] cur = valid[set_blk] ? mem[set_blk] : 16'd0;
    wire fresh = !cur[set_col];
    always @(posedge clk) if (set_we) mem[set_blk] <= cur | (16'd1 << set_col);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid <= 0;
            count <= 0;
        end else if (clear) begin
            valid <= 0;
            count <= 0;
        end else if (set_we) begin
            valid[set_blk] <= 1'b1;
            if (fresh) count <= count + 12'd1;
        end
    end
    assign data_a = valid[addr_a] ? mem[addr_a] : 16'd0;
    assign data_b = valid[addr_b] ? mem[addr_b] : 16'd0;
endmodule
