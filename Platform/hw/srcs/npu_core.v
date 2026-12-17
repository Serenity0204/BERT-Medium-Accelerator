// GEMM core: operand buffers, a 16 x 16 output-stationary MAC array, and the
// requantization pipeline that turns finished tiles into INT8 output rows.
//
// One RUN computes, for every group g of 16 tokens held in the X buffer,
//   out[16g + r][c] = requant(bias[c] + sum_k (X[16g + r][k] + x_off) * (W[c][k] + w_off))
// with the 16 output channels c held in W buffer `sbuf`.
//
// The array multiplies raw INT8 values. Each DSP48 forms two products that share
// a weight, (x_hi * 2^16 + x_lo) * w, and the two 16-bit-exact halves are
// accumulated in fabric. The offsets are added when a tile drains:
//   sum (x + xo)(w + wo) = sum x w + xo * sum w + wo * sum x + K * xo * wo
// with the row sums of x and the column sums of w accumulated alongside.
// Each finished tile is copied into a shadow bank, so the array starts the next
// tile while the previous one drains through the requantizer, two values (two
// adjacent columns of one row) per cycle.
module npu_core (
    input clk,
    input rst_n,

    input start,
    input sbuf,
    input [31:0] out_base,
    input [4:0] vcols,

    input [11:0] K,
    input [9:0] k4,
    input [7:0] T,
    input [15:0] out_stride,
    input signed [9:0] x_off,
    input signed [9:0] w_off,
    input signed [31:0] mult,
    input signed [7:0] shift,
    input signed [31:0] zp,
    input signed [31:0] amin,
    input signed [31:0] amax,

    output running,
    output reg run_done,
    output done_buf,
    output idle,

    input [63:0] x_we,
    input [47:0] x_waddr,
    input [31:0] x_wdata,       // byte b goes to sub-bank b, in the lanes x_we selects
    input w_sel,
    input [63:0] w_we,
    input [35:0] w_waddr,
    input [511:0] w_wdata,
    input bias_we,
    input bias_sel,
    input [3:0] bias_idx,
    input [31:0] bias_data,
    input bias_clear,
    input clear_sel,

    output row_valid,
    output [31:0] row_addr,
    output [127:0] row_data,
    output [4:0] row_vc,
    input row_ready,

    // k-skip recording: RUN i covers output columns 16i..16i+15 since rec_reset
    input rec_en,
    input rec_reset,
    output reg rec_we,
    output reg [6:0] rec_blk,
    output reg [2:0] rec_pair,
    output reg [1:0] rec_v
);
    // ---------------- operand buffers ----------------
    // X: bank k%4, word grp + k/4, lane r%16 (16 tokens per group).
    reg [11:0] xr_addr;
    reg [8:0] wr_addr;
    wire [127:0] x_rd [0:3];
    wire [127:0] w_rd [0:7];   // index = buf*4 + bank
    genvar gb, gw;
    generate
        for (gb = 0; gb < 4; gb = gb + 1) begin : xbank
            npu_ram #(.NB(16), .DEPTH(4096), .AW(12)) ram (
                .clk(clk), .we(x_we[16*gb +: 16]), .waddr(x_waddr[12*gb +: 12]),
                .wdata({16{x_wdata[8*gb +: 8]}}), .re(1'b1), .raddr(xr_addr), .rdata(x_rd[gb])
            );
        end
        for (gw = 0; gw < 8; gw = gw + 1) begin : wbank
            npu_ram #(.NB(16), .DEPTH(512), .AW(9)) ram (
                .clk(clk), .we((w_sel == gw / 4) ? w_we[16*(gw%4) +: 16] : 16'd0),
                .waddr(w_waddr[9*(gw%4) +: 9]), .wdata(w_wdata[128*(gw%4) +: 128]),
                .re(1'b1), .raddr(wr_addr), .rdata(w_rd[gw])
            );
        end
    endgenerate

    reg [31:0] bias [0:31];    // index = buf*16 + channel
    // Bias writes are registered here first (timing: the loader's select
    // fans out to all 32 words). They land one cycle later, long before a RUN
    // can read them (wready is set after the loader goes idle).
    reg b_clear, b_we, b_sel, b_csel;
    reg [3:0] b_idx;
    reg [31:0] b_data;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            b_clear <= 0;
            b_we <= 0;
        end else begin
            b_clear <= bias_clear;
            b_we <= bias_we;
        end
    end
    always @(posedge clk) begin
        b_sel <= bias_sel;
        b_csel <= clear_sel;
        b_idx <= bias_idx;
        b_data <= bias_data;
    end
    integer bi;
    always @(posedge clk) begin
        if (b_clear) begin
            for (bi = 0; bi < 16; bi = bi + 1) bias[{b_csel, bi[3:0]}] <= 32'd0;
        end else if (b_we) begin
            bias[{b_sel, b_idx}] <= b_data;
        end
    end

    // ---------------- sequencer ----------------
    reg run;
    reg rbuf;
    reg [11:0] k;
    reg [11:0] xbase;
    reg [7:0] rem_t;
    reg [31:0] tile_addr;
    reg [4:0] rvc;
    reg cap_pending;
    reg [31:0] pend_addr;
    reg [4:0] pend_rows;
    reg [4:0] pend_vc;
    reg pend_buf;
    reg pend_last;
    reg [6:0] blk_ctr, run_blk, pend_blk;
    wire issue = run && !(k == 12'd0 && cap_pending);
    wire k_last = k == K - 12'd1;

    // control pipeline: valid, first, last, sel[1:0], buf
    reg c1v, c1f, c1l, c1b; reg [1:0] c1s;
    // c2v and c4f reach every multiplier input register and accumulator
    // clear; they are replicated (max_fanout) so no copy drives the whole array.
    (* max_fanout = 64 *) reg c2v;
    reg c2f, c2l, c2b; reg [1:0] c2s;
    reg c3v, c3f, c3l;
    (* max_fanout = 64 *) reg c4f;
    reg c4v, c4l;
    reg c5v, c5l;
    reg p_hold;
    wire final_now = (c5v && c5l) || p_hold;
    reg drain_busy;
    wire capture = final_now && !drain_busy;

    assign running = run;
    assign done_buf = pend_buf;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run <= 0;
            run_done <= 0;
            cap_pending <= 0;
            c1v <= 0; c2v <= 0; c3v <= 0; c4v <= 0; c5v <= 0;
            p_hold <= 0;
            blk_ctr <= 0;
        end else begin
            run_done <= 0;
            if (rec_reset) blk_ctr <= 0;
            if (start && !run) begin
                run <= 1;
                rbuf <= sbuf;
                run_blk <= blk_ctr;
                if (!rec_reset) blk_ctr <= blk_ctr + 7'd1;
                k <= 0;
                xbase <= 0;
                rem_t <= T;
                tile_addr <= out_base;
                rvc <= vcols;
            end
            c1v <= issue;
            if (issue) begin
                c1f <= k == 12'd0;
                c1l <= k_last;
                c1s <= k[1:0];
                c1b <= rbuf;
                xr_addr <= xbase + {2'b0, k[11:2]};
                wr_addr <= k[10:2];
                if (k_last) begin
                    k <= 0;
                    xbase <= xbase + {2'b0, k4};
                    tile_addr <= tile_addr + {12'd0, out_stride, 4'd0};
                    rem_t <= rem_t > 8'd16 ? rem_t - 8'd16 : 8'd0;
                    cap_pending <= 1;
                    pend_addr <= tile_addr;
                    pend_rows <= rem_t > 8'd16 ? 5'd16 : rem_t[4:0];
                    pend_vc <= rvc;
                    pend_buf <= rbuf;
                    pend_blk <= run_blk;
                    pend_last <= rem_t <= 8'd16;
                    if (rem_t <= 8'd16) run <= 0;
                end else begin
                    k <= k + 12'd1;
                end
            end
            c2v <= c1v; c2f <= c1f; c2l <= c1l; c2s <= c1s; c2b <= c1b;
            c3v <= c2v; c3f <= c2f; c3l <= c2l;
            c4v <= c3v; c4f <= c3f && c3v; c4l <= c3l;
            c5v <= c4v; c5l <= c4l && c4v;
            if (capture) begin
                p_hold <= 0;
                cap_pending <= 0;
                // The W buffer and its bias stay owned by this RUN until its last tile is captured.
                run_done <= pend_last;
            end else if (c5v && c5l) begin
                p_hold <= 1;
            end
        end
    end

    // ---------------- operand select ----------------
    // Idle cycles feed zero x, so every product and row sum is zero then.
    reg signed [24:0] xa [0:7];     // x[2p+1] * 2^16 + x[2p]
    reg signed [7:0] wb [0:15];
    reg signed [7:0] x3 [0:15], x4 [0:15];
    reg signed [7:0] w3 [0:15], w4 [0:15];
    wire [127:0] x_sel = x_rd[c2s];
    wire [127:0] w_selw = w_rd[{c2b, c2s}];
    integer ri, ci;
    always @(posedge clk) begin
        // x_hi * 2^16 + x_lo: the low 16 bits are x_lo sign-extended and only
        // the top 9 bits need an add (x_hi - borrow), not a 25-bit carry chain.
        for (ri = 0; ri < 8; ri = ri + 1)
            xa[ri] <= c2v ? {{x_sel[16*ri + 15], x_sel[16*ri + 8 +: 8]} - {8'd0, x_sel[16*ri + 7]},
                             {8{x_sel[16*ri + 7]}}, x_sel[16*ri +: 8]} : 25'sd0;
        for (ci = 0; ci < 16; ci = ci + 1) begin
            wb[ci] <= w_selw[8*ci +: 8];
            x3[ci] <= c2v ? x_sel[8*ci +: 8] : 8'd0;
            w3[ci] <= c2v ? w_selw[8*ci +: 8] : 8'd0;
            x4[ci] <= x3[ci];
            w4[ci] <= w3[ci];
        end
    end

    // ---------------- row and column sums ----------------
    reg signed [19:0] rx [0:15];
    reg signed [19:0] cw [0:15];
    integer si;
    always @(posedge clk) begin
        for (si = 0; si < 16; si = si + 1) begin
            rx[si] <= (c4f ? 20'sd0 : rx[si]) + x4[si];
            cw[si] <= (c4f ? 20'sd0 : cw[si]) + w4[si];
        end
    end

    // ---------------- MAC array ----------------
    wire signed [32:0] m [0:127];
    wire signed [27:0] p_out [0:255];   // index = row*16 + column
    genvar r, c;
    generate
        for (r = 0; r < 8; r = r + 1) begin : row
            for (c = 0; c < 16; c = c + 1) begin : col
                npu_mul mul (.clk(clk), .a(xa[r]), .b(wb[c]), .m(m[16*r + c]));
                npu_acc2 acc (.clk(clk), .m(m[16*r + c]), .clr(c4f),
                              .lo(p_out[32*r + c]), .hi(p_out[32*r + 16 + c]));
            end
        end
    endgenerate

    // ---------------- capture + drain ----------------
    reg signed [27:0] shadow [0:255];
    reg [31:0] bias_sh [0:15];
    reg signed [19:0] rx_sh [0:15];
    reg signed [19:0] cw_sh [0:15];
    reg [3:0] dr;
    reg [2:0] dp;              // column pair: columns 2 dp and 2 dp + 1
    reg [4:0] d_rows;
    reg [31:0] d_addr;
    reg [4:0] d_vc;
    reg [6:0] d_blk;
    integer hi;
    always @(posedge clk) begin
        if (capture) begin
            for (hi = 0; hi < 256; hi = hi + 1) shadow[hi] <= p_out[hi];
            for (hi = 0; hi < 16; hi = hi + 1) begin
                bias_sh[hi] <= bias[{pend_buf, hi[3:0]}];
                rx_sh[hi] <= rx[hi];
                cw_sh[hi] <= cw[hi];
            end
        end
    end

    // K * x_off * w_off (configuration changes only while the core is idle)
    reg signed [31:0] kxw;
    always @(posedge clk) kxw <= $signed({20'd0, K}) * x_off * w_off;

    localparam FD = 8;
    reg [3:0] f_count;
    reg [2:0] inflight;
    wire row_start_ok = {1'b0, f_count} + {2'd0, inflight} < FD;
    wire d_step = drain_busy && (dp != 3'd0 || row_start_ok);
    wire row_push;

    // drain pipeline: stage 1 reads the tile, stage 2 adds the bias, stages
    // 3-4 add the offset terms, stages 5-9 requantize (q2..q6 of the reference
    // sequence), stage 10 holds the clamped byte. Lane l of a step handles column 2 dp + l. All reads of the
    // captured tile happen in the d_step cycle, as before.
    localparam NS = 10;
    reg qv [1:NS];
    reg [2:0] qp [1:NS];
    reg qe [1:NS];
    reg [31:0] qa [1:NS];
    reg [4:0] qn [1:NS];
    reg [6:0] qb [1:NS];
    reg signed [27:0] s0 [0:1];
    reg signed [31:0] b0 [0:1];
    reg signed [19:0] cw0 [0:1];
    reg signed [19:0] rx0;
    reg signed [31:0] s1 [0:1], s2 [0:1], s3 [0:1];
    reg signed [19:0] cw1 [0:1];
    reg signed [19:0] rx1;
    reg signed [31:0] pa2 [0:1];
    reg signed [31:0] pb2;
    reg signed [31:0] q2x [0:1];
    reg signed [63:0] q3x [0:1], q4x [0:1];
    reg signed [31:0] q5x [0:1], q6x [0:1];
    reg [7:0] c7 [0:1];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            drain_busy <= 0;
            inflight <= 0;
        end else begin
            if (capture) begin
                drain_busy <= 1;
                dr <= 0;
                dp <= 0;
                d_rows <= pend_rows;
                d_addr <= pend_addr;
                d_vc <= pend_vc;
                d_blk <= pend_blk;
            end else if (d_step) begin
                dp <= dp + 3'd1;
                if (dp == 3'd7) begin
                    dr <= dr + 4'd1;
                    d_addr <= d_addr + {16'd0, out_stride};
                    if ({1'b0, dr} == d_rows - 5'd1) drain_busy <= 0;
                end
            end
            inflight <= inflight + {2'd0, d_step && dp == 3'd0} - {2'd0, row_push};
        end
    end

    // Shift amounts and rounding mask, registered from the configuration
    // (which changes only while the core is idle).
    reg [5:0] ls, rs;
    reg signed [31:0] q5_mask;
    always @(posedge clk) begin
        ls <= shift > 0 ? shift[5:0] : 6'd0;
        rs <= shift < 0 ? 6'd0 - shift[5:0] : 6'd0;
        q5_mask <= (32'sd1 <<< (shift < 0 ? 6'd0 - shift[5:0] : 6'd0)) - 32'sd1;
    end
    wire signed [63:0] q4n_r [0:1];
    wire signed [31:0] q5_res [0:1];
    wire signed [31:0] q6_c [0:1];
    genvar gq;
    generate
        for (gq = 0; gq < 2; gq = gq + 1) begin : rq
            wire signed [63:0] t = q4x[gq] + (q4x[gq] >= 0 ? 64'sd1073741824 : -64'sd1073741823);
            assign q4n_r[gq] = t + (t < 0 ? 64'sd2147483647 : 64'sd0);
            wire signed [31:0] rem = q5x[gq] & q5_mask;
            wire signed [31:0] thr = (q5_mask >>> 1) + $signed({31'd0, q5x[gq][31]});
            assign q5_res[gq] = (q5x[gq] >>> rs) + $signed({31'd0, rem > thr});
            wire signed [31:0] o = q6x[gq] + zp;
            wire signed [31:0] lo = o < amin ? amin : o;
            assign q6_c[gq] = lo > amax ? amax : lo;
        end
    endgenerate

    integer qi;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (qi = 1; qi <= NS; qi = qi + 1) qv[qi] <= 0;
        end else begin
            qv[1] <= d_step;
            qp[1] <= dp; qe[1] <= dp == 3'd7; qa[1] <= d_addr; qn[1] <= d_vc; qb[1] <= d_blk;
            for (qi = 2; qi <= NS; qi = qi + 1) begin
                qv[qi] <= qv[qi - 1]; qp[qi] <= qp[qi - 1]; qe[qi] <= qe[qi - 1];
                qa[qi] <= qa[qi - 1]; qn[qi] <= qn[qi - 1]; qb[qi] <= qb[qi - 1];
            end
        end
    end

    integer ql;
    always @(posedge clk) begin
        rx0 <= rx_sh[dr];
        rx1 <= rx0;
        pb2 <= rx1 * w_off;
        for (ql = 0; ql < 2; ql = ql + 1) begin
            // 1: tile value, bias and the sums its offset terms need
            s0[ql] <= shadow[{dr, dp, ql[0]}];
            b0[ql] <= bias_sh[{dp, ql[0]}];
            cw0[ql] <= cw_sh[{dp, ql[0]}];
            // 2: tile value + bias
            s1[ql] <= {{4{s0[ql][27]}}, s0[ql]} + b0[ql];
            cw1[ql] <= cw0[ql];
            // 2: offset products
            s2[ql] <= s1[ql];
            pa2[ql] <= cw1[ql] * x_off;
            // 3: accumulator as the reference computes it
            s3[ql] <= s2[ql] + pa2[ql] + pb2 + kxw;
            // 4..8: requantize
            q2x[ql] <= s3[ql] <<< ls;
            q3x[ql] <= q2x[ql] * mult;
            q4x[ql] <= q3x[ql];
            q5x[ql] <= q4n_r[ql][62:31];
            q6x[ql] <= q5_res[ql];
            // 9: zero point + activation clamp
            c7[ql] <= q6_c[ql][7:0];
        end
    end

    // ---------------- row assembly + FIFO ----------------
    reg [127:0] rowbuf;
    reg [127:0] row_next;
    always @* begin
        row_next = rowbuf;
        row_next[16*qp[NS] +: 16] = {c7[1], c7[0]};
    end
    always @(posedge clk) if (qv[NS]) rowbuf <= row_next;
    assign row_push = qv[NS] && qe[NS];
    wire [1:0] rec_set;
    assign rec_set[0] = {1'b0, qp[NS], 1'b0} < qn[NS] && c7[0] != zp[7:0];
    assign rec_set[1] = {1'b0, qp[NS], 1'b1} < qn[NS] && c7[1] != zp[7:0];
    // Registered one stage: the k-mask update (a read-modify-write of a
    // distributed RAM) no longer follows the requantize clamp in the same
    // cycle. The mask is read only by a later job, long after this one drains.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) rec_we <= 0;
        else rec_we <= rec_en && qv[NS] && (rec_set[0] || rec_set[1]);
    end
    always @(posedge clk) begin
        rec_blk <= qb[NS];
        rec_pair <= qp[NS];
        rec_v <= rec_set;
    end

    reg [164:0] fifo [0:FD-1];
    reg [2:0] f_wr, f_rd;
    wire f_pop = row_valid && row_ready;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            f_wr <= 0;
            f_rd <= 0;
            f_count <= 0;
        end else begin
            if (row_push) begin
                fifo[f_wr] <= {qn[NS], qa[NS], row_next};
                f_wr <= f_wr + 3'd1;
            end
            if (f_pop) f_rd <= f_rd + 3'd1;
            f_count <= f_count + {3'd0, row_push} - {3'd0, f_pop};
        end
    end
    assign row_valid = f_count != 0;
    assign row_data = fifo[f_rd][127:0];
    assign row_addr = fifo[f_rd][159:128];
    assign row_vc = fifo[f_rd][164:160];

    assign idle = !run && !cap_pending && !p_hold && !drain_busy && inflight == 0 &&
                  !c1v && !c2v && !c3v && !c4v && !c5v && f_count == 0 && !rec_we;
endmodule


// Two INT8 products that share a weight: m = (x_hi * 2^16 + x_lo) * w.
// use_dsp forces the multiply into a DSP48 (MREG).
(* use_dsp = "yes" *)
module npu_mul (
    input  wire               clk,
    input  wire signed [24:0] a,
    input  wire signed [7:0]  b,
    output reg  signed [32:0] m
);
    always @(posedge clk) m <= a * b;
endmodule

// Splits m into its exact halves and accumulates them in fabric. x_lo * w lies
// in [-16256, 16384], so the low 16 bits of m hold it as a signed value and
// x_hi * w = m[32:16] + m[15].
(* use_dsp = "no" *)
module npu_acc2 (
    input  wire               clk,
    input  wire        [32:0] m,
    input  wire               clr,
    output reg  signed [27:0] lo,
    output reg  signed [27:0] hi
);
    wire signed [27:0] l = {{12{m[15]}}, m[15:0]};
    wire signed [27:0] h = {{11{m[32]}}, m[32:16]};
    always @(posedge clk) begin
        lo <= (clr ? 28'sd0 : lo) + l;
        hi <= (clr ? 28'sd0 : hi) + h + {27'd0, m[15]};
    end
endmodule
