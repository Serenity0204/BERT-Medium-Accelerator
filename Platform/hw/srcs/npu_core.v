// GEMM core: operand buffers, a 16 x 16 output-stationary MAC array, and the
// requantization pipeline that turns finished tiles into INT8 output rows.
//
// One RUN computes, for every group g of 16 tokens held in the X buffer,
//   out[16g + r][c] = requant(bias[c] + sum_k (X[16g + r][k] + x_off) * (W[c][k] + w_off))
// with the 16 output channels c held in W buffer `sbuf`.
//
// The array multiplies raw INT8 values. Each DSP48 forms two products that share
// a weight, (x_hi * 2^16 + x_lo) * w, and runs on clk2x, so it takes two k (two
// lanes, from the same buffer word) per clk cycle: 512 MAC per cycle. It sums
// the two in its P register, and the two 16-bit halves of that sum are
// accumulated in fabric. The offsets are added when a tile drains:
//   sum (x + xo)(w + wo) = sum x w + xo * sum w + wo * sum x + K * xo * wo
// with the row sums of x and the column sums of w accumulated alongside.
// With group skip (gs_en at start), each group runs only over the k whose bit
// is set in the group-skip bitmap (some row of the group has x + x_off != 0;
// the loader writes it with every X load), so the products it leaves out are
// all zero. The tile then holds sums over that set S of k, and the offset terms
// use those sums and |S| in place of K. A group with no set bit, or whose last
// k/4 word has none, also runs k = 4 * (k4 - 1), which adds zero. A cycle
// takes up to two set bits of one word. The scan reads two words (8 k) of the
// bitmap per cycle and queues only the nonempty pairs.
// Since sum x w + xo sum w + wo sum x + n xo wo = sum (x + xo)(w + wo) holds
// term by term, a k run with x + xo = 0 in every row adds zero whatever bytes
// the W buffer holds there. W rows that a "full" LOAD_W (npu_loader) did not
// fetch are stale, and are only ever run like this (rows >= T of the last group
// may hold anything, but their outputs are never drained).
//
// With ffx (CFG 15 bit 4), a RUN reads X from the small buffer (64 KB, rows a
// row job forwarded there, CFG 14 bits 19 and 20) and its result goes to the big X buffer and the
// group-skip bitmap instead of the row FIFO, as the X operand of a later RUN
// with K = 2048: column c of RUN i (since the CFG 15 write) of row r is byte
// 16i + c of row r, so group g = r / 16 starts at word 512 g. All 16 columns of
// a RUN are written. The bitmap bit of (g, k) is written by row 0 of the group
// and only set by the others, as a LOAD_X does; a byte is nonzero when it
// differs from the output zero point, so the reading RUN must have x_off =
// -zp. Group skip is ignored for an ffx RUN itself. The drain writes are the
// only writes to the big buffer and bitmap while an ffx RUN is in flight (the
// dispatcher holds X loads until the core is idle).
// Each finished tile is copied into a shadow bank, so the array starts the next
// tile while the previous one drains through the requantizer, two values (two
// adjacent columns of one row) per cycle.
module npu_core (
    input clk,
    input clk2x,               // twice clk, edges aligned (MAC array only)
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
    input ffx,                  // RUNs read the small buffer and write the big one
    input [15:0] xs_we,         // small X buffer: lanes, same word in all sub-banks
    input [9:0] xs_waddr,
    input [31:0] xs_wdata,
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
    input gs_en,
    input [3:0] gs_we,
    input [47:0] gs_waddr,
    input [3:0] gs_wdata,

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
    // Read addresses. Each bank has its own copy of the address register: one
    // register driving block RAMs all over the chip was a routing-only
    // critical path (95 MHz). dont_touch keeps synthesis from merging them.
    wire issue;                 // see the sequencer
    wire [11:0] xr_next;
    wire [8:0] wr_next;
    wire [127:0] x_rd [0:3];
    wire [127:0] xb_rd [0:3];   // big buffer
    wire [127:0] xs_rd [0:3];   // small buffer: 8 groups x 128 words
    // Writes of the ffx drain (registered, see the drain below)
    reg dx_v;
    reg [2:0] dx_grp;
    reg [3:0] dx_row;
    reg [15:0] dx_byte;         // columns 2 p and 2 p + 1 of the RUN, p = rec_pair
    reg [1:0] dx_nz;
    wire [11:0] dx_word = {dx_grp, rec_blk, rec_pair[2:1]};     // 512 g + (16 i + c) / 4
    wire [31:0] bx_wdata = dx_v ? {dx_byte, dx_byte} : x_wdata;
    wire [15:0] dx_lane = 16'd1 << dx_row;
    wire [127:0] w_rd [0:7];   // index = buf*4 + bank
    genvar gb, gw;
    generate
        for (gb = 0; gb < 4; gb = gb + 1) begin : xbank
            // the drain's two columns are sub-banks {p[0], 0} and {p[0], 1}
            wire dx_sel = gb / 2 == rec_pair[0];
            (* dont_touch = "true" *) reg [11:0] ra;
            (* dont_touch = "true" *) reg [9:0] ra_small;
            always @(posedge clk) if (issue) begin
                ra <= xr_next;
                ra_small <= xr_next[9:0];
            end
            npu_ram #(.NB(16), .DEPTH(4096), .AW(12)) ram (
                .clk(clk), .we(dx_v ? (dx_sel ? dx_lane : 16'd0) : x_we[16*gb +: 16]),
                .waddr(dx_v ? dx_word : x_waddr[12*gb +: 12]),
                .wdata({16{bx_wdata[8*gb +: 8]}}), .re(1'b1), .raddr(ra), .rdata(xb_rd[gb])
            );
            npu_ram #(.NB(16), .DEPTH(1024), .AW(10)) small_ram (
                .clk(clk), .we(xs_we), .waddr(xs_waddr),
                .wdata({16{xs_wdata[8*gb +: 8]}}), .re(1'b1), .raddr(ra_small), .rdata(xs_rd[gb])
            );
            assign x_rd[gb] = ffx ? xs_rd[gb] : xb_rd[gb];
        end
        for (gw = 0; gw < 8; gw = gw + 1) begin : wbank
            (* dont_touch = "true" *) reg [8:0] ra;
            always @(posedge clk) if (issue) ra <= wr_next;
            npu_ram #(.NB(16), .DEPTH(512), .AW(9)) ram (
                .clk(clk), .we((w_sel == gw / 4) ? w_we[16*(gw%4) +: 16] : 16'd0),
                .waddr(w_waddr[9*(gw%4) +: 9]), .wdata(w_wdata[128*(gw%4) +: 128]),
                .re(1'b1), .raddr(ra), .rdata(w_rd[gw])
            );
        end
    endgenerate

    // Group-skip bitmap: bank b holds k % 4 == b, written one k/4 word at a
    // time (loader, or the ffx drain), address {group, k / 4}, and read two
    // words at once, address {group, k / 8}: bits [3:0] of bm_q are word
    // 2 (k / 8), bits [7:4] the next. A wider read port, so the four banks stay
    // one RAMB18 each.
    reg [10:0] bm_raddr;
    wire [7:0] bm_q;
    genvar gm;
    generate
        for (gm = 0; gm < 4; gm = gm + 1) begin : bmbank
            wire dsel = gm / 2 == rec_pair[0] && (dx_row == 4'd0 || dx_nz[gm % 2]);
            wire we = dx_v ? dsel : gs_we[gm];
            wire [11:0] wa = dx_v ? dx_word : gs_waddr[12*gm +: 12];
            wire wd = dx_v ? dx_nz[gm % 2] : gs_wdata[gm];
            reg bm [0:4095];
            reg [1:0] q;
            integer h;
            reg lsb;
            always @(posedge clk) if (we) bm[wa] <= wd;
            always @(posedge clk)
                for (h = 0; h < 2; h = h + 1) begin
                    lsb = h;
                    q[h] <= bm[{bm_raddr, lsb}];
                end
            assign bm_q[gm] = q[0];
            assign bm_q[4 + gm] = q[1];
        end
    endgenerate

    reg [31:0] bias [0:31];    // index = buf*16 + channel
    // Bias writes are registered here first (timing: the loader's select
    // fans out to all 32 words). They land one cycle later, long before a RUN
    // can read them (wready is set after the loader goes idle).
    reg b_clear, b_we, b_sel, b_csel;
    (* max_fanout = 64 *) reg [3:0] b_idx;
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
    reg [2:0] pend_grp;
    reg r_gs;
    reg [11:0] tcnt, pend_cnt;     // k issued in the current tile; |S| of the pending tile

    // Group-skip scan. The prefetcher reads two bitmap words (eight k) per
    // cycle for group g_idx and queues the nonempty pairs; the issue side takes
    // up to two set bits of one word per cycle from cur_nib (lane 0 the lowest,
    // lane 1 the next), then turns to the pair's upper word (cur_hnib).
    reg [2:0] g_idx;
    reg pf_on;
    reg [7:0] pf_w;                // pair of words: k / 8
    reg bm_v1, bm_v2, bm_l1, bm_l2;
    reg [7:0] bm_w1, bm_w2;
    reg [16:0] gsq [0:3];           // {last pair, pair[7:0], bits[7:0]}
    reg [1:0] gsq_rd, gsq_wr;
    reg [2:0] gsq_cnt;
    reg [3:0] cur_nib, cur_hnib;
    reg [8:0] cur_w;
    reg cur_last;
    reg gfirst;
    reg [3:0] lmask;               // valid bits of the last word
    wire [8:0] k4m1 = k4[8:0] - 9'd1;
    // In the last pair the last word is the upper one when k4 is even;
    // otherwise the upper word lies past K.
    wire bm_lo_last = bm_l2 && !k4m1[0];
    wire bm_hi_last = bm_l2 && k4m1[0];
    wire [3:0] bm_lo0 = bm_lo_last ? (bm_q[3:0] & lmask) : bm_q[3:0];
    wire [3:0] bm_hi0 = bm_hi_last ? (bm_q[7:4] & lmask) : bm_lo_last ? 4'd0 : bm_q[7:4];
    wire [3:0] bm_lo = (bm_lo_last && bm_lo0 == 4'd0) ? 4'd1 : bm_lo0;
    wire [3:0] bm_hi = (bm_hi_last && bm_hi0 == 4'd0) ? 4'd1 : bm_hi0;
    wire gsq_push = bm_v2 && {bm_hi, bm_lo} != 8'd0;
    wire [1:0] cur_lsb = cur_nib[0] ? 2'd0 : cur_nib[1] ? 2'd1 : cur_nib[2] ? 2'd2 : 2'd3;
    wire [3:0] cur_rest1 = cur_nib & (cur_nib - 4'd1);       // after lane 0
    wire [1:0] cur_lsb1 = cur_rest1[1] ? 2'd1 : cur_rest1[2] ? 2'd2 : 2'd3;
    wire [3:0] cur_rest = cur_rest1 & (cur_rest1 - 4'd1);    // after both lanes
    wire issue_gs = run && r_gs && cur_nib != 4'd0 && !(gfirst && cap_pending);
    wire gs_last = cur_last && cur_rest == 4'd0 && cur_hnib == 4'd0;
    wire nib_done = (issue_gs && cur_rest == 4'd0) || cur_nib == 4'd0;
    wire cur_take = nib_done && cur_hnib == 4'd0;
    wire gsq_pop = cur_take && gsq_cnt != 3'd0;
    wire [16:0] gsq_head = gsq[gsq_rd];
    wire head_lo = gsq_head[3:0] != 4'd0;

    wire issue_n = run && !r_gs && !(k == 12'd0 && cap_pending);
    assign issue = issue_n || issue_gs;
    assign xr_next = xbase + (r_gs ? {3'b0, cur_w} : {2'b0, k[11:2]});
    assign wr_next = r_gs ? cur_w : k[10:2];
    // Without group skip k is even, lane 0 runs k and lane 1 runs k + 1; the
    // last issue of an odd K has no lane 1.
    reg [10:0] k_end;              // (K - 1) / 2
    wire k_last = r_gs ? gs_last : k[11:1] == k_end;
    wire lane1 = r_gs ? cur_rest1 != 4'd0 : !(k_last && K[0]);
    wire is_first = r_gs ? gfirst : k == 12'd0;
    wire [1:0] nk = {lane1, !lane1};   // k issued this cycle: 1 or 2
    wire [11:0] cnt_now = (is_first ? 12'd0 : tcnt) + {10'd0, nk};
    wire pf_rd = pf_on && {1'b0, gsq_cnt} + {3'd0, bm_v1} + {3'd0, bm_v2} <= 4'd3;

    // control pipeline: valid, first, last, buf, and per lane a valid bit and
    // the bank (sel). c1v/c2v are lane 0, which every issue has; c1v1/c2v1 are
    // lane 1. Stage 2 gates the operands, stage 4 clears the row and column
    // sums, stage 6 clears the accumulators, and the tile is complete after
    // stage 7.
    reg c1v, c1v1, c1f, c1l, c1b; reg [1:0] c1s, c1s1;
    // c2v, c2v1, c4f and c6f reach many operand registers or accumulator
    // clears; they are replicated (max_fanout) so no copy drives the whole array.
    (* max_fanout = 64 *) reg c2v, c2v1;
    reg c2f, c2l, c2b; reg [1:0] c2s, c2s1;
    reg c3v, c3f, c3l;
    (* max_fanout = 64 *) reg c4f;
    reg c4v, c4l;
    reg c5v, c5f, c5l;
    (* max_fanout = 64 *) reg c6f;
    reg c6v, c6l;
    reg c7v, c7l;
    reg p_hold;
    wire final_now = (c7v && c7l) || p_hold;
    reg drain_busy;
    wire capture = final_now && !drain_busy;

    assign running = run;
    assign done_buf = pend_buf;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run <= 0;
            run_done <= 0;
            cap_pending <= 0;
            c1v <= 0; c2v <= 0; c3v <= 0; c4v <= 0; c5v <= 0; c6v <= 0; c7v <= 0;
            c1v1 <= 0; c2v1 <= 0;
            p_hold <= 0;
            blk_ctr <= 0;
        end else begin
            run_done <= 0;
            if (rec_reset) blk_ctr <= 0;
            if (start && !run) begin
                run <= 1;
                r_gs <= gs_en && !ffx;
                g_idx <= 0;
                pf_on <= gs_en && !ffx;
                pf_w <= 0;
                gfirst <= 1;
                lmask <= K[1:0] == 2'd1 ? 4'b0001 : K[1:0] == 2'd2 ? 4'b0011 : K[1:0] == 2'd3 ? 4'b0111 : 4'b1111;
                rbuf <= sbuf;
                run_blk <= blk_ctr;
                if (!rec_reset) blk_ctr <= blk_ctr + 7'd1;
                k <= 0;
                k_end <= (K - 12'd1) >> 1;
                xbase <= 0;
                rem_t <= T;
                tile_addr <= out_base;
                rvc <= vcols;
            end
            if (pf_rd) begin
                if (pf_w == k4m1[8:1]) pf_on <= 0;
                else pf_w <= pf_w + 8'd1;
            end
            c1v <= issue;
            c1v1 <= issue && lane1;
            if (issue) begin
                c1f <= is_first;
                c1l <= k_last;
                c1s <= r_gs ? cur_lsb : {k[1], 1'b0};
                c1s1 <= r_gs ? cur_lsb1 : {k[1], 1'b1};
                c1b <= rbuf;
                tcnt <= cnt_now;
                gfirst <= k_last;
                if (k_last) begin
                    pend_cnt <= cnt_now;
                    // next group's scan
                    g_idx <= g_idx + 3'd1;
                    pf_w <= 0;
                    pf_on <= r_gs && rem_t > 8'd16;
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
                    pend_grp <= g_idx;
                    pend_last <= rem_t <= 8'd16;
                    if (rem_t <= 8'd16) run <= 0;
                end else begin
                    k <= k + 12'd2;
                end
            end
            c2v <= c1v; c2f <= c1f; c2l <= c1l; c2s <= c1s; c2b <= c1b;
            c2v1 <= c1v1; c2s1 <= c1s1;
            c3v <= c2v; c3f <= c2f; c3l <= c2l;
            c4v <= c3v; c4f <= c3f && c3v; c4l <= c3l;
            c5v <= c4v; c5f <= c4f; c5l <= c4l;
            c6v <= c5v; c6f <= c5f; c6l <= c5l;
            c7v <= c6v; c7l <= c6l && c6v;
            if (capture) begin
                p_hold <= 0;
                cap_pending <= 0;
                // The W buffer and its bias stay owned by this RUN until its last tile is captured.
                run_done <= pend_last;
            end else if (c7v && c7l) begin
                p_hold <= 1;
            end
        end
    end

    // group-skip prefetch and queue
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bm_v1 <= 0;
            bm_v2 <= 0;
            gsq_rd <= 0;
            gsq_wr <= 0;
            gsq_cnt <= 0;
            cur_nib <= 0;
            cur_hnib <= 0;
        end else begin
            bm_v1 <= 0;
            if (pf_rd) begin
                bm_v1 <= 1;
                bm_raddr <= {g_idx, pf_w};
                bm_w1 <= pf_w;
                bm_l1 <= pf_w == k4m1[8:1];
            end
            bm_v2 <= bm_v1;
            bm_w2 <= bm_w1;
            bm_l2 <= bm_l1;
            if (gsq_push) begin
                gsq[gsq_wr] <= {bm_l2, bm_w2, bm_hi, bm_lo};
                gsq_wr <= gsq_wr + 2'd1;
            end
            if (gsq_pop) gsq_rd <= gsq_rd + 2'd1;
            gsq_cnt <= gsq_cnt + {2'd0, gsq_push} - {2'd0, gsq_pop};
            if (issue_gs && cur_rest != 4'd0) begin
                cur_nib <= cur_rest;
            end else if (nib_done && cur_hnib != 4'd0) begin
                cur_nib <= cur_hnib;
                cur_hnib <= 0;
                cur_w[0] <= 1'b1;
            end else if (cur_take) begin
                if (gsq_cnt != 3'd0) begin
                    cur_nib <= head_lo ? gsq_head[3:0] : gsq_head[7:4];
                    cur_hnib <= head_lo ? gsq_head[7:4] : 4'd0;
                    cur_w <= {gsq_head[15:8], !head_lo};
                    cur_last <= gsq_head[16];
                end else begin
                    cur_nib <= 0;
                end
            end
        end
    end

    // ---------------- operand select ----------------
    // Idle cycles and a missing lane feed zero x, so their products and row
    // sums are zero.
    reg signed [24:0] xa0 [0:7], xa1 [0:7];     // x[2p+1] * 2^16 + x[2p], per lane
    reg signed [7:0] wb0 [0:15], wb1 [0:15];
    reg signed [7:0] x3a [0:15], x3b [0:15], w3a [0:15], w3b [0:15];
    reg signed [8:0] x4 [0:15], w4 [0:15];      // both lanes
    wire [127:0] x_sel0 = x_rd[c2s];
    wire [127:0] x_sel1 = x_rd[c2s1];
    wire [127:0] w_sel0 = w_rd[{c2b, c2s}];
    wire [127:0] w_sel1 = w_rd[{c2b, c2s1}];
    // x_hi * 2^16 + x_lo: the low 16 bits are x_lo sign-extended and only the
    // top 9 bits need an add (x_hi - borrow), not a 25-bit carry chain.
    function [24:0] pack;
        input [15:0] x;            // {x_hi, x_lo}
        pack = {{x[15], x[15:8]} - {8'd0, x[7]}, {8{x[7]}}, x[7:0]};
    endfunction
    integer ri, ci;
    always @(posedge clk) begin
        for (ri = 0; ri < 8; ri = ri + 1) begin
            xa0[ri] <= c2v ? pack(x_sel0[16*ri +: 16]) : 25'sd0;
            xa1[ri] <= c2v1 ? pack(x_sel1[16*ri +: 16]) : 25'sd0;
        end
        for (ci = 0; ci < 16; ci = ci + 1) begin
            wb0[ci] <= w_sel0[8*ci +: 8];
            wb1[ci] <= w_sel1[8*ci +: 8];
            x3a[ci] <= c2v ? x_sel0[8*ci +: 8] : 8'd0;
            x3b[ci] <= c2v1 ? x_sel1[8*ci +: 8] : 8'd0;
            w3a[ci] <= c2v ? w_sel0[8*ci +: 8] : 8'd0;
            w3b[ci] <= c2v1 ? w_sel1[8*ci +: 8] : 8'd0;
            x4[ci] <= x3a[ci] + x3b[ci];
            w4[ci] <= w3a[ci] + w3b[ci];
        end
    end

    // ---------------- row and column sums ----------------
    // These finish two cycles before the accumulators, then hold: the next
    // tile's first issue waits for this tile's capture.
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
    // ph is the half of the clk cycle: 0 in the first, 1 in the second. t
    // toggles on clk and t1 is t one clk2x edge later, so they differ only
    // between a clk edge and the next clk2x edge.
    reg t = 1'b0;
    always @(posedge clk) t <= ~t;
    reg t1 = 1'b0;
    // ph drives every operand mux.
    (* max_fanout = 32 *) reg ph = 1'b0;
    // ph one cycle later, for the DSPs' accumulate select. ph repeats every
    // two cycles, so npu_mac's own register of ph_q equals ph again.
    (* max_fanout = 32 *) reg ph_q = 1'b0;
    always @(posedge clk2x) begin
        t1 <= t;
        ph <= t != t1;
        ph_q <= ph;
    end

    wire signed [32:0] p_dsp [0:127];
    wire signed [26:0] p_out [0:255];   // index = row*16 + column
    // The lane mux ends in its own registers, shared by a row's or a column's
    // DSPs: ph -> mux -> DSP input was the critical path of the clk2x half
    // cycle. keep stops synthesis from moving them into the DSPs.
    (* keep = "true" *) reg signed [24:0] mac_a [0:7];
    (* keep = "true" *) reg signed [7:0] mac_b [0:15];
    genvar r, c;
    generate
        for (r = 0; r < 8; r = r + 1) begin : amux
            always @(posedge clk2x) mac_a[r] <= ph ? xa1[r] : xa0[r];
        end
        for (c = 0; c < 16; c = c + 1) begin : bmux
            always @(posedge clk2x) mac_b[c] <= ph ? wb1[c] : wb0[c];
        end
        for (r = 0; r < 8; r = r + 1) begin : row
            for (c = 0; c < 16; c = c + 1) begin : col
                npu_mac mac (.clk2x(clk2x), .load_q(ph_q), .a(mac_a[r]), .b(mac_b[c]), .p(p_dsp[16*r + c]));
                npu_acc2 acc (.clk(clk), .p(p_dsp[16*r + c]), .clr(c6f),
                              .lo(p_out[32*r + c]), .hi(p_out[32*r + 16 + c]));
            end
        end
    endgenerate

    // ---------------- capture + drain ----------------
    reg signed [26:0] shadow [0:255];
    reg [31:0] bias_sh [0:15];
    reg signed [19:0] rx_sh [0:15];
    reg signed [19:0] cw_sh [0:15];
    reg [3:0] dr;
    reg [2:0] dp;              // column pair: columns 2 dp and 2 dp + 1
    reg [4:0] d_rows;
    reg [31:0] d_addr;
    reg [4:0] d_vc;
    reg [6:0] d_blk;
    reg [2:0] d_grp;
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

    // |S| * x_off * w_off per tile (|S| = K without group skip). x_off and
    // w_off change only while the core is idle; pend_cnt is set at the last
    // issue of a tile, at least seven cycles before the tile is captured.
    // The offsets are registered first: configuration -> multiplier -> DSP
    // input was one long path (95 MHz).
    reg signed [9:0] xo_q, wo_q;
    reg signed [19:0] xw;
    reg signed [31:0] kxw_p, kxw_sh;
    always @(posedge clk) begin
        xo_q <= x_off;
        wo_q <= w_off;
        xw <= xo_q * wo_q;
        kxw_p <= $signed({1'b0, pend_cnt}) * xw;
        if (capture) kxw_sh <= kxw_p;
    end

    localparam FD = 8;
    reg [3:0] f_count;
    reg [2:0] inflight;
    wire row_start_ok = {1'b0, f_count} + {2'd0, inflight} < FD;
    wire d_step = drain_busy && (dp != 3'd0 || row_start_ok);
    wire row_push;
    wire row_done;             // a drained row leaves the pipeline (pushed unless ffx)

    // drain pipeline: stage 1 reads the tile, stage 2 adds the bias, stages
    // 3-4 add the offset terms, stages 5-9 requantize (q2..q6 of the reference
    // sequence), stage 10 adds the zero point, stage 11 holds the clamped byte
    // (add and clamp in one cycle missed timing). Lane l of a step handles
    // column 2 dp + l. All reads of the captured tile happen in the d_step
    // cycle.
    localparam NS = 11;
    reg qv [1:NS];
    reg [2:0] qp [1:NS];
    reg qe [1:NS];
    reg [31:0] qa [1:NS];
    reg [4:0] qn [1:NS];
    reg [6:0] qb [1:NS];
    reg [3:0] qr [1:NS];       // row of the tile, group of the tile (ffx writes)
    reg [2:0] qg [1:NS];
    reg signed [26:0] s0 [0:1];
    reg signed [31:0] b0 [0:1];
    reg signed [19:0] cw0 [0:1];
    reg signed [19:0] rx0;
    reg signed [31:0] s1 [0:1], s2 [0:1], s3 [0:1];
    reg signed [19:0] cw1 [0:1];
    reg signed [19:0] rx1;
    reg signed [31:0] kx0, kx1, kx2;   // kxw_sh, carried along with the tile values
    reg signed [31:0] pa2 [0:1];
    reg signed [31:0] pb2;
    reg signed [31:0] q2x [0:1];
    reg signed [63:0] q3x [0:1], q4x [0:1];
    reg signed [31:0] q5x [0:1], q6x [0:1];
    reg signed [31:0] o7 [0:1];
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
                d_grp <= pend_grp;
            end else if (d_step) begin
                dp <= dp + 3'd1;
                if (dp == 3'd7) begin
                    dr <= dr + 4'd1;
                    d_addr <= d_addr + {16'd0, out_stride};
                    if ({1'b0, dr} == d_rows - 5'd1) drain_busy <= 0;
                end
            end
            inflight <= inflight + {2'd0, d_step && dp == 3'd0} - {2'd0, row_done};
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
    wire signed [31:0] c_res [0:1];
    // min(max(o, amin), amax) with both compares side by side (amin and amax
    // change only while the core is idle)
    reg signed [31:0] lo_val;
    always @(posedge clk) lo_val <= amin > amax ? amax : amin;
    genvar gq;
    generate
        for (gq = 0; gq < 2; gq = gq + 1) begin : rq
            wire signed [63:0] t = q4x[gq] + (q4x[gq] >= 0 ? 64'sd1073741824 : -64'sd1073741823);
            assign q4n_r[gq] = t + (t < 0 ? 64'sd2147483647 : 64'sd0);
            wire signed [31:0] rem = q5x[gq] & q5_mask;
            wire signed [31:0] thr = (q5_mask >>> 1) + $signed({31'd0, q5x[gq][31]});
            assign q5_res[gq] = (q5x[gq] >>> rs) + $signed({31'd0, rem > thr});
            assign c_res[gq] = o7[gq] < amin ? lo_val : o7[gq] > amax ? amax : o7[gq];
        end
    endgenerate

    integer qi;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (qi = 1; qi <= NS; qi = qi + 1) qv[qi] <= 0;
        end else begin
            qv[1] <= d_step;
            qp[1] <= dp; qe[1] <= dp == 3'd7; qa[1] <= d_addr; qn[1] <= d_vc; qb[1] <= d_blk;
            qr[1] <= dr; qg[1] <= d_grp;
            for (qi = 2; qi <= NS; qi = qi + 1) begin
                qv[qi] <= qv[qi - 1]; qp[qi] <= qp[qi - 1]; qe[qi] <= qe[qi - 1];
                qa[qi] <= qa[qi - 1]; qn[qi] <= qn[qi - 1]; qb[qi] <= qb[qi - 1];
                qr[qi] <= qr[qi - 1]; qg[qi] <= qg[qi - 1];
            end
        end
    end

    integer ql;
    always @(posedge clk) begin
        rx0 <= rx_sh[dr];
        rx1 <= rx0;
        kx0 <= kxw_sh;
        kx1 <= kx0;
        kx2 <= kx1;
        pb2 <= rx1 * w_off;
        for (ql = 0; ql < 2; ql = ql + 1) begin
            // 1: tile value, bias and the sums its offset terms need
            s0[ql] <= shadow[{dr, dp, ql[0]}];
            b0[ql] <= bias_sh[{dp, ql[0]}];
            cw0[ql] <= cw_sh[{dp, ql[0]}];
            // 2: tile value + bias
            s1[ql] <= {{5{s0[ql][26]}}, s0[ql]} + b0[ql];
            cw1[ql] <= cw0[ql];
            // 2: offset products
            s2[ql] <= s1[ql];
            pa2[ql] <= cw1[ql] * x_off;
            // 3: accumulator as the reference computes it
            s3[ql] <= s2[ql] + pa2[ql] + pb2 + kx2;
            // 4..8: requantize
            q2x[ql] <= s3[ql] <<< ls;
            q3x[ql] <= q2x[ql] * mult;
            q4x[ql] <= q3x[ql];
            q5x[ql] <= q4n_r[ql][62:31];
            q6x[ql] <= q5_res[ql];
            // 9: zero point; 10: activation clamp
            o7[ql] <= q6x[ql] + zp;
            c7[ql] <= c_res[ql][7:0];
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
    assign row_done = qv[NS] && qe[NS];
    assign row_push = row_done && !ffx;
    // ffx: one stage before the big X buffer and bitmap write ports; rec_blk and
    // rec_pair hold the address of the same values.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) dx_v <= 0;
        else dx_v <= ffx && qv[NS];
    end
    always @(posedge clk) begin
        dx_grp <= qg[NS];
        dx_row <= qr[NS];
        dx_byte <= {c7[1], c7[0]};
        dx_nz <= {c7[1] != zp[7:0], c7[0] != zp[7:0]};
    end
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
                  !c1v && !c2v && !c3v && !c4v && !c5v && !c6v && !c7v && f_count == 0 && !rec_we && !dx_v;
endmodule


// Two INT8 products that share a weight, m = (x_hi * 2^16 + x_lo) * w, summed
// over the two lanes of a clk cycle: p loads lane 0's m on the edge aligned
// with clk and adds lane 1's on the next, then holds it for the fabric.
// All registers are in the DSP48 (AREG, BREG, MREG, PREG).
(* use_dsp = "yes" *)
module npu_mac (
    input  wire               clk2x,
    input  wire               load_q,   // load, one cycle early
    input  wire signed [24:0] a,
    input  wire signed [7:0]  b,
    output reg  signed [32:0] p
);
    reg signed [24:0] a1;
    reg signed [7:0] b1;
    reg signed [32:0] m;
    // A register per DSP, placed beside it: the select's setup time (2.4 ns)
    // leaves little for routing in half a clk cycle. dont_touch keeps
    // synthesis from merging the copies.
    (* dont_touch = "true" *) reg load = 1'b0;
    always @(posedge clk2x) begin
        load <= load_q;
        a1 <= a;
        b1 <= b;
        m <= a1 * b1;
        p <= (load ? 33'sd0 : p) + m;
    end
endmodule

// Registers p on clk, splits it into the two halves' sums and accumulates them
// in fabric. x_lo * w lies in [-16256, 16384], so lo of the two lanes lies in
// [-32512, 32768]: the low 16 bits of p hold it as a signed value, except that
// 32768 (both lanes -128 * -128) reads as 0x8000. A negative lo is at least
// 0x8100, so it is negative when bit 15 and any of bits 14:8 are set. Then
// x_hi * w = p[32:16] + 1. An accumulator covers at most 2048 k (the W buffer
// depth), at most 2048 * 16384 = 2^25 in magnitude, so 27 bits are enough.
(* use_dsp = "no" *)
module npu_acc2 (
    input  wire               clk,
    input  wire        [32:0] p,
    input  wire               clr,
    output reg  signed [26:0] lo,
    output reg  signed [26:0] hi
);
    reg [32:0] pr;
    wire neg = pr[15] && |pr[14:8];
    wire signed [26:0] l = {{11{neg}}, pr[15:0]};
    wire signed [26:0] h = {{10{pr[32]}}, pr[32:16]};
    always @(posedge clk) begin
        pr <= p;
        lo <= (clr ? 27'sd0 : lo) + l;
        hi <= (clr ? 27'sd0 : hi) + h + {26'd0, neg};
    end
endmodule
