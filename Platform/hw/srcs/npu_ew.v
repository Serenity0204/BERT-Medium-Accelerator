// Fixed-function elementwise units of the row unit (npu_row.v). Each computes
// one quantized step of ADD + LayerNorm with constants that software derives
// from the TFLite parameters and proves equal to the reference arithmetic over
// the whole operand range (bert_fusions.cc). All work on four INT8 lanes
// (Q: eight).
//
//   A (npu_ea)  sat8((a * ma + b * mb + C) >>> 23): SUB (offset), ADD (output)
//               and PASS (result = a)
//   L (npu_res) sat8((a * 2^23 + b * mb + C) >>> 23): the residual ADD, while
//               the B row loads
//   M (npu_mq)  sat8(((a + oa) * (b + ob) * m + C) >>> S): the three MULs, in
//               front of A
//   Q (npu_mq)  min(255, f(|64 * (x + oa) - sb[mean]|)) - 128: the squared
//               differences, summed
//
// Table 10, by index (write only while the row unit is idle):
//   0, 1, 2     M: m of set 0 (mean * gain), 1 (x * gain), 2 (inv * gamma)
//   3 + 2k, 4 + 2k   M: C of set k (low, high word)
//   9, 10, 11   M: C[39:24] of set 0, 1, 2 for negative products
//   12, 13, 14  M: {ob[25:16], oa[9:0]} of set 0, 1, 2
//   15          M: {sel2[11:8], sel1[7:4], sel0[3:0]}, S = 27 + sel
//   16 .. 19    A, SUB: ma, mb (25 bits), C (low word, bits [39:32])
//   20 .. 23    A, ADD: the same
//   24 .. 26    L: mb, C (low word, bits [39:32])
// Table 11: 64 * oa - sb[mean] of Q, two int16 per word (index i: mean + 128 =
// 2i, 2i + 1).
// Table 12: the squared difference of Q by |d| >> 4, two entries {v0[7:0], t[3:0]}
// per word (bits [11:0]: index 2i, bits [27:16]: 2i + 1): the result is v0,
// plus one if t != 0 and |d|[3:0] >= t; |d| >= 2^14 gives 255.

// Unit A. push() enters four lane pairs with a constant set (0 SUB, 1 ADD,
// 2 PASS); results come out in order through a FIFO that pop() reads. Two DSPs
// per lane, cascaded.
module npu_ea (
    input clk,
    input rst_n,
    input tab_we,
    input [3:0] tab_sel,
    input [9:0] tab_idx,
    input [31:0] tab_val,
    input push,
    input [1:0] set,
    input [31:0] a4,
    input [31:0] b4,
    output can_push,
    output can_push_far,  // room also for the items still in npu_mq's multiply unit
    input pop,
    output [31:0] result,
    output has_result
);
    reg signed [24:0] p_ma [0:1], p_mb [0:1];
    reg [39:0] p_c [0:1];
    wire we = tab_we && tab_sel == 4'd10 && tab_idx[4:3] == 2'b10;   // entries 16 .. 23
    always @(posedge clk) begin
        if (we) begin
            case (tab_idx[1:0])
                2'd0: p_ma[tab_idx[2]] <= tab_val[24:0];
                2'd1: p_mb[tab_idx[2]] <= tab_val[24:0];
                2'd2: p_c[tab_idx[2]][31:0] <= tab_val;
                default: p_c[tab_idx[2]][39:32] <= tab_val[7:0];
            endcase
        end
    end

    // Stages: 1 operands and the set's constants, 2 product a * ma, 3 plus C,
    // product b * mb, 4 their sum, 5 saturate.
    reg [5:1] v;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) v <= 0;
        else v <= {v[4:1], push};
    end
    reg [31:0] a1, b1, b2;
    reg signed [24:0] ma1, mb1, mb2;
    reg signed [39:0] c1, c2;
    always @(posedge clk) begin
        a1 <= a4;
        b1 <= b4;
        ma1 <= set[1] ? 25'sh0800000 : p_ma[set[0]];
        mb1 <= set[1] ? 25'sd0 : p_mb[set[0]];
        c1 <= set[1] ? 40'sd0 : p_c[set[0]];
        b2 <= b1;
        mb2 <= mb1;
        c2 <= c1;
    end
    wire [31:0] o4;
    genvar g;
    generate
        for (g = 0; g < 4; g = g + 1) begin : alane
            (* use_dsp = "yes" *) reg signed [32:0] m_a, m_b;
            reg signed [47:0] p_a, p_b;
            reg [7:0] o;
            wire fits = p_b[47:30] == {18{p_b[47]}};
            always @(posedge clk) begin
                m_a <= ma1 * $signed(a1[8*g +: 8]);
                p_a <= m_a + c2;
                m_b <= mb2 * $signed(b2[8*g +: 8]);
                p_b <= p_a + m_b;
                o <= fits ? p_b[30:23] : {p_b[47], {7{~p_b[47]}}};
            end
            assign o4[8*g +: 8] = o;
        end
    endgenerate

    // ---------------- result FIFO ----------------
    localparam FD = 32;
    reg [31:0] fifo [0:FD-1];
    reg [4:0] f_wr, f_rd;
    reg [5:0] f_count;
    reg [4:0] inflight;
    wire done_s = v[5];
    assign can_push = {1'd0, inflight} + f_count < FD;
    // npu_mq holds at most 10 items that become pushes later
    assign can_push_far = {1'd0, inflight} + f_count < FD - 11;
    assign has_result = f_count != 0;
    assign result = fifo[f_rd];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            f_wr <= 0;
            f_rd <= 0;
            f_count <= 0;
            inflight <= 0;
        end else begin
            if (done_s) begin
                fifo[f_wr] <= o4;
                f_wr <= f_wr + 5'd1;
            end
            if (pop) f_rd <= f_rd + 5'd1;
            f_count <= f_count + {5'd0, done_s} - {5'd0, pop};
            inflight <= inflight + {4'd0, push} - {4'd0, done_s};
        end
    end
endmodule

// Unit L. in_v enters four byte pairs with the buffer word they belong to; the
// sum comes out five cycles later (out_*), its signed byte sum one cycle after
// that (sum_*). One DSP per lane: a * 2^23 and C's part above bit 22 go into
// the DSP's C input, added before it, and C[22:0] below them.
module npu_res (
    input clk,
    input rst_n,
    input tab_we,
    input [3:0] tab_sel,
    input [9:0] tab_idx,
    input [31:0] tab_val,
    input in_v,
    input [1:0] in_buf,
    input [6:0] in_addr,
    input [31:0] a4,
    input [31:0] b4,
    output busy,
    output out_v,
    output [1:0] out_buf,
    output [6:0] out_addr,
    output [31:0] out_data,
    output reg sum_v,
    output reg [1:0] sum_buf,
    output reg signed [11:0] sum
);
    reg signed [24:0] p_mb;
    reg [39:0] p_c;
    always @(posedge clk) begin
        if (tab_we && tab_sel == 4'd10) begin
            if (tab_idx[4:0] == 5'd24) p_mb <= tab_val[24:0];
            if (tab_idx[4:0] == 5'd25) p_c[31:0] <= tab_val;
            if (tab_idx[4:0] == 5'd26) p_c[39:32] <= tab_val[7:0];
        end
    end
    wire signed [16:0] c_hi = p_c[39:23];

    // Stages: 1 operands, 2 a + c_hi, 3 product, 4 sum, 5 saturate.
    reg [5:1] v;
    reg [9:0] vb;           // buffers of stages 1 .. 5
    reg [34:0] ad;          // ... and their addresses
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) v <= 0;
        else v <= {v[4:1], in_v};
    end
    always @(posedge clk) begin
        vb <= {vb[7:0], in_buf};
        ad <= {ad[27:0], in_addr};
    end
    reg [31:0] a1, b1, b2;
    reg signed [24:0] mb2;
    always @(posedge clk) begin
        a1 <= a4;
        b1 <= b4;
        b2 <= b1;
        mb2 <= p_mb;
    end
    genvar g;
    generate
        for (g = 0; g < 4; g = g + 1) begin : llane
            reg signed [17:0] ci;
            reg signed [47:0] cin, p;
            (* use_dsp = "yes" *) reg signed [32:0] m;
            reg [7:0] o;
            wire fits = p[47:30] == {18{p[47]}};
            always @(posedge clk) begin
                ci <= $signed(a1[8*g +: 8]) + c_hi;
                cin <= $signed({ci, p_c[22:0]});
                m <= mb2 * $signed(b2[8*g +: 8]);
                p <= m + cin;
                o <= fits ? p[30:23] : {p[47], {7{~p[47]}}};
            end
            assign out_data[8*g +: 8] = o;
        end
    endgenerate
    assign out_v = v[5];
    assign out_buf = vb[9:8];
    assign out_addr = ad[34:28];
    assign busy = in_v || |v || sum_v;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) sum_v <= 1'b0;
        else sum_v <= out_v;
    end
    always @(posedge clk) begin
        sum_buf <= out_buf;
        sum <= $signed({{4{out_data[7]}}, out_data[7:0]}) + $signed({{4{out_data[15]}}, out_data[15:8]}) +
               $signed({{4{out_data[23]}}, out_data[23:16]}) + $signed({{4{out_data[31]}}, out_data[31:24]});
    end
endmodule

// Units M and Q.
//
// M: four lanes of y = sat8(((a + oa) * (b + ob) * m + C) >>> S), the MUL of
// TFLite with a 24-bit constant, in front of unit A, which gets (c, y) for set
// 0, (y, c) for set 1 and y for set 2 (A passes it). Three register sets. The
// other A operand c is delayed alongside, and both leave together. TFLite's
// rounding of a negative product is one half unit of its first rounding below
// that of a positive one, so C differs with the sign of the product in bits
// [39:24] only.
//
// Q: eight lanes of the squared difference, two words per cycle:
//   d = 64 * x + (64 * oa - sb[mean]),  out = f(|d|) - 128, summed into acc
// with f from table 12 (two lanes share one block RAM through its two ports).
// q_two: the second word belongs to the row.
module npu_mq (
    input clk,
    input rst_n,
    input tab_we,
    input [3:0] tab_sel,
    input [9:0] tab_idx,
    input [31:0] tab_val,

    input m_issue,
    input [1:0] m_set,
    input [31:0] m_a,
    input [31:0] m_b,
    input [31:0] m_c,
    output m_busy,
    output mo_valid,
    output [1:0] mo_set,
    output reg [31:0] mo_a,
    output reg [31:0] mo_b,

    input [7:0] mean,         // int8
    input q_clear,
    input q_issue,
    input q_two,
    input [31:0] q_x0,
    input [31:0] q_x1,
    output q_busy,
    output reg signed [17:0] q_acc
);
    reg [23:0] pm [0:2];
    reg [47:0] pc [0:2];
    reg [15:0] pn [0:2];
    reg signed [9:0] oa [0:2], ob [0:2];
    reg [3:0] sel [0:2];
    wire we10 = tab_we && tab_sel == 4'd10;
    integer t;
    always @(posedge clk) begin
        for (t = 0; t < 3; t = t + 1) begin
            if (we10 && tab_idx[4:0] == t) pm[t] <= tab_val[23:0];
            if (we10 && tab_idx[4:0] == 3 + 2 * t) pc[t][31:0] <= tab_val;
            if (we10 && tab_idx[4:0] == 4 + 2 * t) pc[t][47:32] <= tab_val[15:0];
            if (we10 && tab_idx[4:0] == 9 + t) pn[t] <= tab_val[15:0];
            if (we10 && tab_idx[4:0] == 12 + t) {ob[t], oa[t]} <= {tab_val[25:16], tab_val[9:0]};
            if (we10 && tab_idx[4:0] == 5'd15) sel[t] <= tab_val[4 * t +: 4];
        end
    end

    // ---------------- M ----------------
    // mv[k]: stage k holds an item. ms[k]: its register set.
    reg [9:0] mv;
    reg [1:0] ms [0:9];
    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) mv <= 0;
        else mv <= {mv[8:0], m_issue};
    end
    always @(posedge clk) begin
        ms[0] <= m_set;
        for (k = 1; k < 10; k = k + 1) ms[k] <= ms[k - 1];
    end
    assign m_busy = |mv;
    assign mo_valid = mv[9];
    assign mo_set = ms[9];

    reg [31:0] a_q, b_q;
    always @(posedge clk) begin
        a_q <= m_a;
        b_q <= m_b;
    end
    reg [31:0] cd [0:8];   // c, delayed to the output register (shift-register LUTs)
    always @(posedge clk) begin
        cd[0] <= m_c;
        for (k = 1; k < 9; k = k + 1) cd[k] <= cd[k - 1];
    end

    // the parts of C that do not depend on the sign
    wire [47:0] c_pos = pc[ms[4]];
    wire [15:0] c_neg = pn[ms[4]];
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
            wire [3:0] sel_a = sel[ms[6]];
            wire [3:0] sel_b = sel[ms[7]];
            always @(posedge clk) begin
                sa <= $signed({{2{a_q[8*g + 7]}}, a_q[8*g +: 8]}) + oa[ms[0]];
                sb <= $signed({{2{b_q[8*g + 7]}}, b_q[8*g +: 8]}) + ob[ms[0]];
                p_m <= sa * sb;
                p_r <= p_m;
                p_b <= p_r[17:0];
                mm <= $signed({1'b0, pm[ms[3]]});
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
        mo_a <= ms[8] == 2'd0 ? cd[8] : y;
        mo_b <= ms[8] == 2'd0 ? y : cd[8];
    end

    // ---------------- Q ----------------
    // 64 * oa - sb[mean], in two halves so that one table write fills two entries
    reg [15:0] sbl [0:127];
    reg [15:0] sbh [0:127];
    wire [7:0] mi = mean ^ 8'h80;
    reg signed [15:0] off_r;
    always @(posedge clk) begin
        if (tab_we && tab_sel == 4'd11) begin
            sbl[tab_idx[6:0]] <= tab_val[15:0];
            sbh[tab_idx[6:0]] <= tab_val[31:16];
        end
        off_r <= mi[0] ? sbh[mi[7:1]] : sbl[mi[7:1]];
    end

    // Stages: 1 x, 2 d, 3 |d|, 4 table read, 5 its output register, 6 compare
    // with the threshold, 7 result, 8 sums of four lanes, 9 their sum, 10 acc.
    reg [8:0] qv;      // qv[k]: an item is in stage k + 2
    reg [6:0] qv2;     // ... with its second word
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            qv <= 0;
            qv2 <= 0;
        end else begin
            qv <= {qv[7:0], q_issue};
            qv2 <= {qv2[5:0], q_issue && q_two};
        end
    end
    assign q_busy = |qv;
    reg [31:0] x_q0, x_q1;
    always @(posedge clk) begin
        x_q0 <= q_x0;
        x_q1 <= q_x1;
    end
    wire [63:0] x_q = {x_q1, x_q0};
    wire [63:0] qy;       // the result per lane, int8
    // A table 12 write fills its two entries one after the other through port
    // A. (With a write on each port, Vivado 2024.1 leaves out the write address
    // muxes.) Table writes are at least two cycles apart.
    wire we12 = tab_we && tab_sel == 4'd12;
    reg we12_q, sq_we;
    reg [8:0] sq_idx;
    reg sq_odd;
    reg [11:0] sq_val, sq_hi;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            we12_q <= 1'b0;
            sq_we <= 1'b0;
        end else begin
            we12_q <= we12;
            sq_we <= we12 || we12_q;
        end
    end
    always @(posedge clk) begin
        if (we12) begin
            sq_idx <= tab_idx[8:0];
            sq_hi <= tab_val[27:16];
        end
        sq_odd <= !we12;
        sq_val <= we12 ? tab_val[11:0] : sq_hi;
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (we12 && we12_q) $display("ERROR: npu_mq: table 12 writes in consecutive cycles");
`endif
    genvar h;
    generate
        for (g = 0; g < 4; g = g + 1) begin : qpair
            wire [13:0] adr [0:1];    // |d| of the pair's two lanes (below 2^14)
            wire [11:0] tq [0:1];
            (* ram_style = "block" *) reg [11:0] sqt [0:1023];
            reg [11:0] ta, tb, ta2, tb2;
            wire [9:0] addr_a = sq_we ? {sq_idx, sq_odd} : adr[0][13:4];
            always @(posedge clk) begin
                if (sq_we) sqt[addr_a] <= sq_val;
                ta <= sqt[addr_a];
                ta2 <= ta;
            end
            always @(posedge clk) begin
                tb <= sqt[adr[1][13:4]];
                tb2 <= tb;
            end
            assign tq[0] = ta2;
            assign tq[1] = tb2;
            for (h = 0; h < 2; h = h + 1) begin : qlane
                wire signed [16:0] x64 = $signed({{3{x_q[16*g + 8*h + 7]}}, x_q[16*g + 8*h +: 8], 6'd0});
                reg signed [16:0] d;
                reg [16:0] mag;
                reg [3:0] low3, low4;
                reg over3, over4, over5, inc;
                reg [7:0] v0, o;
                always @(posedge clk) begin
                    d <= x64 + off_r;
                    mag <= (d ^ {17{d[16]}}) + {16'd0, d[16]};
                    low3 <= mag[3:0];
                    over3 <= mag[16:14] != 3'd0;
                    low4 <= low3;
                    over4 <= over3;
                    inc <= tq[h][3:0] != 4'd0 && low4 >= tq[h][3:0];
                    v0 <= tq[h][11:4];
                    over5 <= over4;
                    o <= (over5 ? 8'd255 : v0 + {7'd0, inc}) ^ 8'h80;
                end
                assign adr[h] = mag[13:0];
                assign qy[16*g + 8*h +: 8] = o;
            end
        end
    endgenerate
    // the four lanes of one word
    function signed [11:0] sum4(input [31:0] w);
        sum4 = $signed({{4{w[7]}}, w[7:0]}) + $signed({{4{w[15]}}, w[15:8]}) +
               $signed({{4{w[23]}}, w[23:16]}) + $signed({{4{w[31]}}, w[31:24]});
    endfunction
    // lane h of pair g is byte h + 2 g of qy: lanes 0 .. 3 are word 0
    reg signed [11:0] qs0, qs1;
    reg signed [12:0] qs;
    always @(posedge clk) begin
        qs0 <= sum4(qy[31:0]);
        qs1 <= qv2[6] ? sum4(qy[63:32]) : 12'sd0;
        qs <= qs0 + qs1;
        if (q_clear) q_acc <= 0;
        else if (qv[8]) q_acc <= q_acc + qs;
    end
endmodule
