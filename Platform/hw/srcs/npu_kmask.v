// K-skip mask: one bit per output column of a recorded GEMM (up to 2048), set
// when any drained value of that column differs from the output zero point.
// A later GEMM whose input is that output can then drop every k whose bit is
// clear: (x + x_off) is zero there for all rows, so the products vanish.
//
// 128 words of 16 bits (word = 16-column block). clear resets the valid bits
// in one cycle; an invalid word reads as zero. Two asynchronous read ports.
// A write sets columns 2 * set_pair (set_v[0]) and 2 * set_pair + 1 (set_v[1])
// of one block: the core drains two columns per cycle.
module npu_kmask (
    input clk,
    input rst_n,
    input clear,
    input set_we,
    input [6:0] set_blk,
    input [2:0] set_pair,
    input [1:0] set_v,
    input [6:0] addr_a,
    output [15:0] data_a,
    input [6:0] addr_b,
    output [15:0] data_b,
    output reg [11:0] count
);
    reg [15:0] mem [0:127];
    reg [127:0] valid;
    wire [15:0] cur = valid[set_blk] ? mem[set_blk] : 16'd0;
    wire [1:0] old2 = cur[2 * set_pair +: 2];
    wire [1:0] fresh = set_v & ~old2;
    always @(posedge clk) if (set_we) mem[set_blk] <= cur | ({14'd0, set_v} << (2 * set_pair));
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid <= 0;
            count <= 0;
        end else if (clear) begin
            valid <= 0;
            count <= 0;
        end else if (set_we) begin
            valid[set_blk] <= 1'b1;
            count <= count + {11'd0, fresh[0]} + {11'd0, fresh[1]};
        end
    end
    assign data_a = valid[addr_a] ? mem[addr_a] : 16'd0;
    assign data_b = valid[addr_b] ? mem[addr_b] : 16'd0;
endmodule
