// Four-lane INT8 elementwise unit for the quantized MUL, ADD, SUB and
// squared-difference steps used by LayerNorm, residual ADD and similar ops.
// Every step is built from one primitive that matches TFLite's double rounding:
//   QM(x, L, m, R) = RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x << L, m), R)
//
//   a' = a + oa, b' = b + ob
//   MUL: raw = a' * b'
//   ADD: raw = QM(a', L1, m1, R1) + QM(b', L1, m2, R2)
//   SUB: raw = QM(a', L1, m1, R1) - QM(b', L1, m2, R2)
//   SQD: raw = (QM(a', ...) - QM(b', ...))^2
//   out = clamp(QM(raw, Lo, mo, Ro) + zo, min, max)
//
// Eight parameter slots. push() enters four lane pairs; results come out in
// order through a FIFO that pop() reads.
module npu_ew (
    input clk,
    input rst_n,
    input cfg_we,
    input [2:0] cfg_slot,
    input [3:0] cfg_field,
    input [31:0] cfg_value,
    input push,
    input [2:0] slot,
    input [31:0] a4,
    input [31:0] b4,
    output can_push,
    input pop,
    output [31:0] result,
    output [11:0] result_sum,   // signed sum of result's four bytes
    output has_result
);
    localparam MUL = 2'd0, ADD = 2'd1, SUB = 2'd2, SQD = 2'd3;
    reg signed [9:0] p_oa [0:7], p_ob [0:7];
    reg [4:0] p_l1 [0:7], p_r1 [0:7], p_r2 [0:7], p_lo [0:7], p_ro [0:7];
    reg signed [31:0] p_m1 [0:7], p_m2 [0:7], p_mo [0:7], p_zo [0:7], p_min [0:7], p_max [0:7];
    reg [1:0] p_mode [0:7];

    always @(posedge clk) begin
        if (cfg_we) begin
            case (cfg_field)
                4'd0: p_oa[cfg_slot] <= cfg_value[9:0];
                4'd1: p_ob[cfg_slot] <= cfg_value[9:0];
                4'd2: p_l1[cfg_slot] <= cfg_value[4:0];
                4'd3: p_m1[cfg_slot] <= cfg_value;
                4'd4: p_r1[cfg_slot] <= cfg_value[4:0];
                4'd5: p_m2[cfg_slot] <= cfg_value;
                4'd6: p_r2[cfg_slot] <= cfg_value[4:0];
                4'd7: p_lo[cfg_slot] <= cfg_value[4:0];
                4'd8: p_mo[cfg_slot] <= cfg_value;
                4'd9: p_ro[cfg_slot] <= cfg_value[4:0];
                4'd10: p_zo[cfg_slot] <= cfg_value;
                4'd11: p_min[cfg_slot] <= cfg_value;
                4'd12: p_max[cfg_slot] <= cfg_value;
                4'd13: p_mode[cfg_slot] <= cfg_value[1:0];
                default: ;
            endcase
        end
    end

    function signed [31:0] srdhm_finish(input signed [63:0] p);
        reg signed [63:0] t, u;
        begin
            t = p + (p >= 0 ? 64'sd1073741824 : -64'sd1073741823);
            u = t + (t < 0 ? 64'sd2147483647 : 64'sd0);
            srdhm_finish = u[62:31];
        end
    endfunction


    // rdbp with the mask (1 << e) - 1 supplied by the caller
    function signed [31:0] rdbp_m(input signed [31:0] x, input [4:0] e, input signed [31:0] mask);
        reg signed [31:0] rem, thr, shr;
        begin
            rem = x & mask;
            thr = (mask >>> 1) + $signed({31'd0, x[31]});
            shr = x >>> e;
            rdbp_m = shr + $signed({31'd0, rem > thr});
        end
    endfunction
    // ---------------- pipeline ----------------
    // The slot index travels with each item; parameters are read from the slot
    // registers at the stage that needs them (software does not reconfigure a
    // slot while its items are in flight). Input scaling uses
    // (a' << L1) * m1 == (a' * m1) << L1, exact while a' << L1 fits in 32 bits
    // (L1 <= 21, checked by software), so the multiplier is only 10 x 32 bits.
    localparam DEPTH = 13;
    reg [DEPTH:1] v;
    // Input register (S0): the operands come straight from the row unit's
    // buffer reads or the CFU, so S1's offset add starts from a register.
    // can_push counts an item as in flight from push() on, so the extra stage
    // needs no change there.
    reg push_q;
    reg [2:0] slot_q;
    reg [31:0] a4_q, b4_q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) push_q <= 1'b0;
        else push_q <= push;
    end
    always @(posedge clk) begin
        slot_q <= slot;
        a4_q <= a4;
        b4_q <= b4;
    end
    reg [2:0] sl [1:DEPTH];

    reg signed [9:0] s1a [0:3], s1b [0:3];
    reg signed [41:0] s2a [0:3], s2b [0:3];
    reg signed [19:0] s2p [0:3], s3p [0:3], s4p [0:3], s5p [0:3];
    reg signed [63:0] s3a [0:3], s3b [0:3];
    reg signed [31:0] s4a [0:3], s4b [0:3];
    reg signed [31:0] s5a [0:3], s5b [0:3];
    reg signed [31:0] s6r [0:3];
    reg signed [31:0] s7q [0:3];
    reg signed [31:0] s8x [0:3];
    reg signed [63:0] s9m [0:3], s10m [0:3];
    reg signed [31:0] s11t [0:3];
    reg signed [31:0] s12q [0:3];
    reg [7:0] s13o [0:3];

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) v <= 0;
        else v <= {v[DEPTH-1:1], push_q};
    end

    // Shift amounts and masks of the two rounding stages (S5, S12), read from
    // the slot one stage early (the slot moves one stage every cycle), so the
    // slot-table read and the mask are not in front of the rounding.
    reg [4:0] e_r1, e_r2, e_ro;
    reg signed [31:0] k_r1, k_r2, k_ro;
    // Output zero point and clamp bounds of S13, likewise read one stage early.
    reg signed [31:0] z_zo, z_min, z_max;
    always @(posedge clk) begin
        e_r1 <= p_r1[sl[3]];
        e_r2 <= p_r2[sl[3]];
        e_ro <= p_ro[sl[10]];
        k_r1 <= (32'sd1 <<< p_r1[sl[3]]) - 32'sd1;
        k_r2 <= (32'sd1 <<< p_r2[sl[3]]) - 32'sd1;
        k_ro <= (32'sd1 <<< p_ro[sl[10]]) - 32'sd1;
        z_zo <= p_zo[sl[11]];
        z_min <= p_min[sl[11]];
        z_max <= p_max[sl[11]];
    end
    reg signed [31:0] raw2;
    reg signed [31:0] o_full, o_lo;
    always @(posedge clk) begin
        sl[1] <= slot_q;
        for (i = 2; i <= DEPTH; i = i + 1) sl[i] <= sl[i - 1];
        for (i = 0; i < 4; i = i + 1) begin
            // S1: operand offsets
            s1a[i] <= $signed({{2{a4_q[8*i + 7]}}, a4_q[8*i +: 8]}) + p_oa[slot_q];
            s1b[i] <= $signed({{2{b4_q[8*i + 7]}}, b4_q[8*i +: 8]}) + p_ob[slot_q];
            // S2: products
            s2a[i] <= s1a[i] * p_m1[sl[1]];
            s2b[i] <= s1b[i] * p_m2[sl[1]];
            s2p[i] <= s1a[i] * s1b[i];
            // S3: input pre-shift
            s3a[i] <= {{22{s2a[i][41]}}, s2a[i]} <<< p_l1[sl[2]];
            s3b[i] <= {{22{s2b[i][41]}}, s2b[i]} <<< p_l1[sl[2]];
            s3p[i] <= s2p[i];
            // S4, S5: rounding high multiply, rounding shift
            s4a[i] <= srdhm_finish(s3a[i]);
            s4b[i] <= srdhm_finish(s3b[i]);
            s4p[i] <= s3p[i];
            s5a[i] <= rdbp_m(s4a[i], e_r1, k_r1);
            s5b[i] <= rdbp_m(s4b[i], e_r2, k_r2);
            s5p[i] <= s4p[i];
            // S6: combine
            case (p_mode[sl[5]])
                MUL: s6r[i] <= {{12{s5p[i][19]}}, s5p[i]};
                ADD: s6r[i] <= s5a[i] + s5b[i];
                default: s6r[i] <= s5a[i] - s5b[i];
            endcase
            // S7: square; S8: output pre-shift (split so the square's DSP
            // cascade does not feed the shifter and the next DSP in one cycle)
            raw2 = p_mode[sl[6]] == SQD ? s6r[i] * s6r[i] : s6r[i];
            s7q[i] <= raw2;
            s8x[i] <= s7q[i] <<< p_lo[sl[7]];
            // S9, S10: output multiply (two register stages for the DSP cascade)
            s9m[i] <= s8x[i] * p_mo[sl[8]];
            s10m[i] <= s9m[i];
            // S11, S12, S13
            s11t[i] <= srdhm_finish(s10m[i]);
            s12q[i] <= rdbp_m(s11t[i], e_ro, k_ro);
            o_full = s12q[i] + z_zo;
            o_lo = o_full < z_min ? z_min : o_full;
            s13o[i] <= (o_lo > z_max ? z_max : o_lo);
        end
    end

    // ---------------- result FIFO ----------------
    localparam FD = 32;
    reg [31:0] fifo [0:FD-1];
    // Each entry's byte sum is stored with it, so a reader that accumulates
    // row sums (npu_row.v) does not add the bytes after the FIFO read.
    reg [11:0] fsum [0:FD-1];
    wire [11:0] s13_sum = {{4{s13o[0][7]}}, s13o[0]} + {{4{s13o[1][7]}}, s13o[1]} +
                          {{4{s13o[2][7]}}, s13o[2]} + {{4{s13o[3][7]}}, s13o[3]};
    reg [4:0] f_wr, f_rd;
    reg [5:0] f_count;
    reg [4:0] inflight;
    wire done_s = v[DEPTH];
    assign can_push = {1'd0, inflight} + f_count < FD;
    assign has_result = f_count != 0;
    assign result = fifo[f_rd];
    assign result_sum = fsum[f_rd];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            f_wr <= 0;
            f_rd <= 0;
            f_count <= 0;
            inflight <= 0;
        end else begin
            if (done_s) begin
                fifo[f_wr] <= {s13o[3], s13o[2], s13o[1], s13o[0]};
                fsum[f_wr] <= s13_sum;
                f_wr <= f_wr + 5'd1;
            end
            if (pop) f_rd <= f_rd + 5'd1;
            f_count <= f_count + {5'd0, done_s} - {5'd0, pop};
            inflight <= inflight + {4'd0, push} - {4'd0, done_s};
        end
    end
endmodule
