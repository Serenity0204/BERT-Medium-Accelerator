/* verilator lint_off UNUSEDSIGNAL */
`include "riscv_defs.v"
// Single-cycle integer ALU.
//
// Each result has its own short path from a and b: one carry chain for
// ADD/SUB (b is inverted and the carry-in set, not negated first), the shift
// amount straight from b[4:0], and comparators on the raw operands. The
// older version negated b in a separate carry chain and fed that into both
// the adder and the shifter's amount, so every operation paid for two carry
// chains.
//
// Results: ALU_MAX/ALU_MAX_SIGNED and undefined codes give 0, as before.
module ALU_top(
    input [3:0] ALU_ctrl,
    input [31:0] a,
    input [31:0] b,
    input        is_imm_i,
    output reg [31:0] out
);

wire        sub = ALU_ctrl == `ALU_SUB;
wire [31:0] sum = a + (sub ? ~b : b) + {31'd0, sub};
wire [4:0]  sh  = b[4:0];

always @(*) begin
    case (ALU_ctrl)
        `ALU_ADD,
        `ALU_SUB:              out = sum;
        `ALU_AND:              out = a & b;
        `ALU_OR:               out = a | b;
        `ALU_XOR:              out = a ^ b;
        `ALU_SHIFTL:           out = a << sh;
        `ALU_SHIFTR:           out = a >> sh;
        `ALU_SHIFTR_ARITH:     out = $signed(a) >>> sh;
        `ALU_LESS_THAN:        out = {31'b0, a < b};
        `ALU_LESS_THAN_SIGNED: out = {31'b0, $signed(a) < $signed(b)};
        default:               out = 32'b0;
    endcase
end

endmodule
