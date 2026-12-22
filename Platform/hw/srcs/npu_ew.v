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
    output can_push_far,  // room also for the items still in npu_mq's multiply unit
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
    // The multipliers' slot-table reads, likewise one stage early: table mux ->
    // DSP was one path (95 MHz).
    reg signed [31:0] m1_q, m2_q, mo_q;
    always @(posedge clk) begin
        m1_q <= p_m1[slot_q];
        m2_q <= p_m2[slot_q];
        mo_q <= p_mo[sl[7]];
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
            s2a[i] <= s1a[i] * m1_q;
            s2b[i] <= s1b[i] * m2_q;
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
            s9m[i] <= s8x[i] * mo_q;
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
    // npu_mq holds at most 10 items that become pushes later
    assign can_push_far = {1'd0, inflight} + f_count < FD - 11;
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

// Fast LayerNorm arithmetic for npu_row.v, beside the EW unit.
//
// M: four lanes of y = sat8(((a + oa) * (b + ob) * m + C) >>> S), the MUL slot
// of TFLite with a 24-bit constant, in front of the EW unit: it feeds the SUB
// (offset) and ADD (output) passes, so each needs no pass of its own for its
// MUL. Two register sets: set 0 for MUL(mean, gain), set 1 for MUL(x, gain).
// The other EW operand c is delayed alongside, and both leave together.
// S = 27 + sel. TFLite's rounding of a negative product is one half unit of its
// first rounding below that of a positive one, so C differs with the sign of
// the product in bits [39:24] only.
//
// Q: four lanes of the squared difference (slot 0) for the other half of a row:
//   d = ((x + oa) << 6) - sb[mean],  out = min(255, (d * d * m + C) >> S) - 128
// summed into acc, S = 40 + sel. sb[mean] is the scaled (mean + ob).
//
// Software derives m and C from the TFLite parameters and checks them against
// the reference over the whole operand range (bert_fusions.cc, LnFastBuild).
//
// Table 10, by index: 0, 1 m of set 0, 1; 2, 3 C of set 0 (low, high word);
// 4, 5 C of set 1; 6, 7 C[39:24] of set 0, 1 for negative products;
// 8, 9 {ob[25:16], oa[9:0]} of set 0, 1; 10 {sel1[7:4], sel0[3:0]};
// 11 Q m; 12, 13 Q C; 14 {Q sel[18:16], Q oa[9:0]}; 15 bit 0: fast path on.
// Table 11: sb, two 16-bit values per word (index i: mean + 128 = 2i, 2i + 1).
module npu_mq (
    input clk,
    input rst_n,
    input tab_we,
    input [3:0] tab_sel,
    input [9:0] tab_idx,
    input [31:0] tab_val,
    output reg fast,

    input m_issue,
    input m_set,
    input [31:0] m_a,
    input [31:0] m_b,
    input [31:0] m_c,
    output m_busy,
    output mo_valid,
    output mo_set,
    output reg [31:0] mo_a,   // EW operands: set 0 (c, y), set 1 (y, c)
    output reg [31:0] mo_b,

    input [7:0] mean,         // int8
    input q_clear,
    input q_issue,
    input [31:0] q_x,
    output q_busy,
    output reg signed [17:0] q_acc
);
    reg [23:0] pm0, pm1, qm;
    reg [47:0] pc0, pc1, qc;
    reg [15:0] pn0, pn1;
    reg signed [9:0] oa0, ob0, oa1, ob1, qoa;
    reg [3:0] sel0, sel1;
    reg [2:0] qsel;
    wire we10 = tab_we && tab_sel == 4'd10;
    always @(posedge clk) begin
        if (we10) begin
            case (tab_idx[3:0])
                4'd0: pm0 <= tab_val[23:0];
                4'd1: pm1 <= tab_val[23:0];
                4'd2: pc0[31:0] <= tab_val;
                4'd3: pc0[47:32] <= tab_val[15:0];
                4'd4: pc1[31:0] <= tab_val;
                4'd5: pc1[47:32] <= tab_val[15:0];
                4'd6: pn0 <= tab_val[15:0];
                4'd7: pn1 <= tab_val[15:0];
                4'd8: {ob0, oa0} <= {tab_val[25:16], tab_val[9:0]};
                4'd9: {ob1, oa1} <= {tab_val[25:16], tab_val[9:0]};
                4'd10: {sel1, sel0} <= tab_val[7:0];
                4'd11: qm <= tab_val[23:0];
                4'd12: qc[31:0] <= tab_val;
                4'd13: qc[47:32] <= tab_val[15:0];
                4'd14: {qsel, qoa} <= {tab_val[18:16], tab_val[9:0]};
                default: ;
            endcase
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) fast <= 1'b0;
        else if (we10 && tab_idx[3:0] == 4'd15) fast <= tab_val[0];
    end

    // sb, in two halves so that one table write fills two entries
    reg [15:0] sbl [0:127];
    reg [15:0] sbh [0:127];
    wire [7:0] mi = mean ^ 8'h80;
    reg signed [15:0] sb_r;
    always @(posedge clk) begin
        if (tab_we && tab_sel == 4'd11) begin
            sbl[tab_idx[6:0]] <= tab_val[15:0];
            sbh[tab_idx[6:0]] <= tab_val[31:16];
        end
        sb_r <= mi[0] ? sbh[mi[7:1]] : sbl[mi[7:1]];
    end

    // ---------------- M ----------------
    // mv[k]: stage k holds an item. ms[k]: its register set.
    reg [9:0] mv;
    reg [9:0] ms;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) mv <= 0;
        else mv <= {mv[8:0], m_issue};
    end
    always @(posedge clk) ms <= {ms[8:0], m_set};
    assign m_busy = |mv;
    assign mo_valid = mv[9];
    assign mo_set = ms[9];

    reg [31:0] a_q, b_q;
    always @(posedge clk) begin
        a_q <= m_a;
        b_q <= m_b;
    end
    reg [31:0] cd [0:8];   // c, delayed to the output register (shift-register LUTs)
    integer k;
    always @(posedge clk) begin
        cd[0] <= m_c;
        for (k = 1; k < 9; k = k + 1) cd[k] <= cd[k - 1];
    end

    // the parts of C that do not depend on the sign
    wire [47:0] c_pos = ms[4] ? pc1 : pc0;
    wire [15:0] c_neg = ms[4] ? pn1 : pn0;
    wire [31:0] y;
    genvar g;
    generate
        for (g = 0; g < 4; g = g + 1) begin : mlane
            reg signed [9:0] sa, sb;
            // a 10 x 10 product that synthesis would otherwise build from LUTs
            (* use_dsp = "yes" *) reg signed [19:0] p_m;
            reg signed [19:0] p_r;
            reg signed [17:0] p_b;
            reg signed [24:0] mm;
            reg signed [42:0] prod;
            reg signed [47:0] cr, sum;
            reg signed [20:0] u1, u2;
            wire [3:0] sel_a = ms[6] ? sel1 : sel0;
            wire [3:0] sel_b = ms[7] ? sel1 : sel0;
            always @(posedge clk) begin
                sa <= $signed({{2{a_q[8*g + 7]}}, a_q[8*g +: 8]}) + (ms[0] ? oa1 : oa0);
                sb <= $signed({{2{b_q[8*g + 7]}}, b_q[8*g +: 8]}) + (ms[0] ? ob1 : ob0);
                p_m <= sa * sb;
                p_r <= p_m;
                p_b <= p_r[17:0];
                mm <= $signed({1'b0, ms[3] ? pm1 : pm0});
                prod <= mm * p_b;
                cr <= $signed({c_pos[47:40], p_b[17] ? c_neg : c_pos[39:24], c_pos[23:0]});
                sum <= prod + cr;
                u1 <= $signed(sum[47:27]) >>> {sel_a[3:2], 2'b00};
                u2 <= u1 >>> sel_b[1:0];
            end
            assign y[8*g +: 8] = u2[20:7] == {14{u2[20]}} ? u2[7:0] : {u2[20], {7{~u2[20]}}};
        end
    endgenerate
    always @(posedge clk) begin
        mo_a <= ms[8] ? y : cd[8];
        mo_b <= ms[8] ? cd[8] : y;
    end

    // ---------------- Q ----------------
    reg [10:0] qv;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) qv <= 0;
        else qv <= {qv[9:0], q_issue};
    end
    assign q_busy = |qv;
    reg [31:0] x_q;
    always @(posedge clk) x_q <= q_x;
    wire [31:0] qy;   // min(255, ...) - 128 per lane
    generate
        for (g = 0; g < 4; g = g + 1) begin : qlane
            wire signed [9:0] xo = $signed({{2{x_q[8*g + 7]}}, x_q[8*g +: 8]}) + qoa;
            reg signed [16:0] d;
            reg [33:0] sq_m;
            reg [29:0] sq;
            reg signed [24:0] m25;
            reg signed [17:0] lo, hi_a, hi;
            reg signed [42:0] p_lo, p_hi;
            reg signed [47:0] p1, p2;
            reg [15:0] u;
            reg [7:0] o;
            wire signed [33:0] dd = d * d;
            always @(posedge clk) begin
                d <= $signed({xo[9], xo, 6'd0}) - $signed({sb_r[15], sb_r});
                sq_m <= dd;
                sq <= sq_m[29:0];
                m25 <= $signed({1'b0, qm});
                lo <= $signed({1'b0, sq[16:0]});
                hi_a <= $signed({5'd0, sq[29:17]});
                hi <= hi_a;
                p_lo <= m25 * lo;
                p_hi <= m25 * hi;
                p1 <= p_lo + $signed(qc);
                p2 <= p_hi + (p1 >>> 17);
                u <= p2[38:23] >> qsel;
                o <= (u[15:8] != 0 ? 8'd255 : u[7:0]) ^ 8'h80;
            end
            assign qy[8*g +: 8] = o;
        end
    endgenerate
    reg signed [11:0] qs;
    always @(posedge clk) begin
        qs <= $signed({{4{qy[7]}}, qy[7:0]}) + $signed({{4{qy[15]}}, qy[15:8]}) +
              $signed({{4{qy[23]}}, qy[23:16]}) + $signed({{4{qy[31]}}, qy[31:24]});
        if (q_clear) q_acc <= 0;
        else if (qv[10]) q_acc <= q_acc + qs;
    end
endmodule
