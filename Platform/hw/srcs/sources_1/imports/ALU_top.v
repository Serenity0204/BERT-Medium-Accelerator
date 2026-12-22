/* verilator lint_off UNUSEDSIGNAL */
`include "riscv_defs.v"
// Single-cycle integer ALU.
//
// Each result has its own short path from a and b: one carry chain for
// ADD/SUB/SLT/SLTU (b is inverted and the carry-in set, not negated first; a
// less-than is its borrow), the shift amount straight from b[4:0]. The value
// to shift is rs1 itself (Control.v selects rs1 as operand 1 for every shift),
// so it skips the pc/rs1 mux.
//
// Besides `out`, the result is given in parts so that the caller can merge it
// with its other results with the carry chain's outputs as the last inputs
// (95 MHz): out = (is_sum_o ? sum_o : 0) | other_o | lt_o (bit 0).
//
// Results: ALU_MAX/ALU_MAX_SIGNED and undefined codes give 0, as before.
module ALU_top(
    input [3:0] ALU_ctrl,
    input [31:0] a,
    input [31:0] b,
    input        is_imm_i,
    input [31:0] rs1,               // what a is for every shift
    output [31:0] out,
    output [31:0] sum_o,
    output [31:0] other_o,          // logic ops and shifts
    output        is_sum_o,
    output        lt_o
);

wire        is_lt  = ALU_ctrl == `ALU_LESS_THAN || ALU_ctrl == `ALU_LESS_THAN_SIGNED;
wire        sub    = ALU_ctrl == `ALU_SUB || is_lt;
wire [32:0] sum    = {1'b0, a} + {1'b0, sub ? ~b : b} + {32'd0, sub};
wire [4:0]  sh     = b[4:0];
// no carry out = borrow = a < b unsigned; signed flips it when the signs differ
wire        flip   = ALU_ctrl == `ALU_LESS_THAN_SIGNED && (a[31] ^ b[31]);

assign sum_o    = sum[31:0];
assign is_sum_o = ALU_ctrl == `ALU_ADD || ALU_ctrl == `ALU_SUB;
assign lt_o     = is_lt && (!sum[32] ^ flip);

// Shifts in three LUT levels: by sh[1:0], by sh[3:2], then by sh[4] with the
// op decode. SRL and SRA share one right shifter, filled with `fill`.
wire        is_shl = ALU_ctrl == `ALU_SHIFTL;
wire        is_shr = ALU_ctrl == `ALU_SHIFTR || ALU_ctrl == `ALU_SHIFTR_ARITH;
wire        fill   = ALU_ctrl == `ALU_SHIFTR_ARITH && rs1[31];
wire [31:0] l1 = rs1 << sh[1:0];
(* keep = "true" *) wire [31:0] l2;
assign l2 = l1 << {sh[3:2], 2'b00};
wire signed [32:0] r1 = $signed({fill, rs1}) >>> sh[1:0];
(* keep = "true" *) wire signed [32:0] r2;
assign r2 = r1 >>> {sh[3:2], 2'b00};
(* keep = "true" *) wire [31:0] shl, shr;
assign shl = !is_shl ? 32'b0 : sh[4] ? {l2[15:0], 16'b0} : l2;
assign shr = !is_shr ? 32'b0 : sh[4] ? {{16{fill}}, r2[31:16]} : r2[31:0];

reg [31:0] logic_r;
always @(*) begin
    case (ALU_ctrl)
        `ALU_AND:              logic_r = a & b;
        `ALU_OR:               logic_r = a | b;
        `ALU_XOR:              logic_r = a ^ b;
        default:               logic_r = 32'b0;
    endcase
end
assign other_o = logic_r | shl | shr;

assign out = ({32{is_sum_o}} & sum_o) | other_o | {31'b0, lt_o};

endmodule
