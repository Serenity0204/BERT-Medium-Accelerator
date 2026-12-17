// Radix-2 restoring divider for DIV/DIVU/REM/REMU.
//
// Replaces the 21-stage pipelined SRTDivider, which cost about 3.9k LUTs for
// an instruction the inference path almost never executes (a few divides per
// Invoke, all in setup code). This one is about 200 LUTs and takes 35 cycles
// instead of 21.
//
// Same interface as SRTDivider. DIV_done pulses for one cycle; DIV_out is a
// register and stays valid until the next start. A start while busy abandons
// the old operation, so a stale result can never complete into a later
// instruction.
//
// Timeline: start latches the raw operands; cycle 1 takes absolute values;
// cycles 2..33 run 32 shift-subtract steps; cycle 34 fixes signs and
// registers the result with DIV_done.
//
// RISC-V corner cases:
//   x / 0       -> quotient all ones, remainder x
//   -2^31 / -1  -> quotient -2^31, remainder 0 (falls out of the unsigned
//                  divide of 0x80000000 by 1 followed by negation)
module IterDivider (
    input clk,
    input rst_n,
    input start,
    input wire [31:0] remainder,   // dividend
    input wire [31:0] divisor,

    input wire [2:0] MUL_DIV_ctrl, // [0] unsigned, [1] remainder

    output reg [31:0] DIV_out,
    output reg DIV_done
);

    localparam S_IDLE = 2'd0, S_ABS = 2'd1, S_RUN = 2'd2, S_FIX = 2'd3;

    reg [1:0]  st;
    reg [4:0]  cnt;
    reg [31:0] a, d, q;
    reg [31:0] r;
    reg        uns, want_rem, neg_q, neg_r, d_zero;

    wire [32:0] r_sh = {r, q[31]};
    wire [33:0] diff = {1'b0, r_sh} - {2'b0, d};
    wire        fits = !diff[33];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st       <= S_IDLE;
            DIV_done <= 1'b0;
            DIV_out  <= 32'd0;
        end else begin
            DIV_done <= 1'b0;
            if (start) begin
                a        <= remainder;
                d        <= divisor;
                uns      <= MUL_DIV_ctrl[0];
                want_rem <= MUL_DIV_ctrl[1];
                st       <= S_ABS;
            end else begin
                case (st)
                S_ABS: begin
                    neg_q  <= !uns && (a[31] ^ d[31]);
                    neg_r  <= !uns && a[31];
                    d_zero <= d == 32'd0;
                    q      <= (!uns && a[31]) ? -a : a;
                    d      <= (!uns && d[31]) ? -d : d;
                    r      <= 32'd0;
                    cnt    <= 5'd0;
                    st     <= S_RUN;
                end
                S_RUN: begin
                    r   <= fits ? diff[31:0] : r_sh[31:0];
                    q   <= {q[30:0], fits};
                    cnt <= cnt + 5'd1;
                    if (cnt == 5'd31) st <= S_FIX;
                end
                S_FIX: begin
                    if (want_rem)    DIV_out <= neg_r ? -r : r;
                    else if (d_zero) DIV_out <= 32'hFFFF_FFFF;
                    else             DIV_out <= neg_q ? -q : q;
                    DIV_done <= 1'b1;
                    st       <= S_IDLE;
                end
                default: ;
                endcase
            end
        end
    end

endmodule
