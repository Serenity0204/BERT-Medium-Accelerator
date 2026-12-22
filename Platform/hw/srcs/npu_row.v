// Row unit: runs whole row-wise jobs with DMA in and out, using the
// elementwise unit (npu_ew) as its arithmetic pipeline.
//
//   EW job : out[r] = slot(A[r], B[r])  for r < rows, rows of `words` words
//   LN job : LayerNorm of rows of `words` words, the same six quantized steps
//            as the software version (EW slots 0..5):
//              mean     = search(mean_thr, sum(x))
//              sum2     = sum(SQD(x, mean))                   slot 0
//              variance = search(var_thr, sum2), inv = inv_lut[variance]
//              gain     = MUL(inv, gamma)                     slot 1
//              off      = SUB(beta, MUL(mean, gain))          slots 2, 3
//              out      = ADD(MUL(x, gain), off)              slots 4, 5
//
// The mean and variance rules (float in software) are monotonic in the sum,
// so software stores, for each int8 result v, the smallest sum that maps to v
// or above; an 8-step binary search then gives the exact result. inv_lut holds
// the inverse root for each variance (bit 8 = entry valid). All three tables
// are indexed by the int8 value + 128.
//
//            With the fast flag (table 10), software having checked the
//            constants of this LayerNorm, the same results take fewer passes
//            (npu_mq): the MULs of slots 2 and 4 run in a unit M in front of the
//            EW unit, so offset = SUB(beta, M(mean, gain)) and
//            out = ADD(M(x, gain), off) are one pass each; and sum2 is one pass
//            of half the row (even words), words 0 .. words/2 - 1 through the
//            EW unit and the other half through squaring lanes Q, which read the
//            A buffer's second port.
//
//   ADD+LN job: LN job on rows slot(A[r], B[r]) (EW slot = slot_cfg), the sum
//            computed into the A buffer by a first pass and never written out
//   A rows of EW, LN and ADD+LN jobs come from a_base + a_stride * r, or with
//   a_stride = 0xFFFF from a_base + a_off[r] (table 9: byte offsets, rows <= 128).
//   SMX job: TFLite int8 softmax of rows of `words` bytes (<= 128, any
//            alignment), the steps of reference_ops::Softmax with the
//            score -> input scaling folded into a per-column lookup:
//              v[i]  = pre[class[i]][score[i] + 128]
//              sum   = sum(accum[max - v[i]])
//            With slot_cfg[0] set (software checked that every pre[c] is
//            non-decreasing), max = max over classes c of pre[c][largest score
//            of class c], the largest scores taken while the row loads, so the
//            max pass is skipped. A finished row is written out while the next
//            row is processed.
//              scale, nbu = GetReciprocal(sum, 12)        (gemmlowp, exact)
//              out[i] = clamp(RDBP(SRDHM(scale, exp0[max - v[i]]), nbu + 23) - 128)
//
// Rows are double-buffered: the loader fetches row r+1 while row r is processed.
// Buffers (128 x 32 bits each): 0,1 = X / A rows; 2,3 = B rows (EW and ADD+LN
// jobs) or LN temporaries; 4 = gamma; 5 = beta; 6 = gain; 7 = ADD+LN temporary
// (with the row's B buffer, free after the ADD pass).
module npu_row (
    input clk,
    input rst_n,
    input start,
    input [1:0] job,        // 0 EW, 1 LN, 2 SMX, 3 ADD+LN
    input [31:0] a_base,
    input [15:0] a_stride,
    input [31:0] b_base,
    input [15:0] b_stride,
    input [31:0] o_base,
    input [15:0] o_stride,
    input [7:0] rows,
    input [7:0] words,
    input [2:0] slot_cfg,
    input fwd,              // also write output rows into the GEMM X buffer
    output busy,
    output reg err_pulse,

    // tables: 0 mean_thr, 1 var_thr, 2 inv_lut, 3 column class, 4 gamma words,
    // 5 beta words, 6 pre (class * 256 + score + 128), 7 exp0, 8 accum,
    // 9 gathered A row offsets, 10 fast-path constants, 11 its sb table (npu_mq)
    input tab_we,
    input [3:0] tab_sel,
    input [9:0] tab_idx,
    input [31:0] tab_val,

    // loader (raw-row mode)
    output reg ld_start,
    output reg [31:0] ld_base,
    output reg [11:0] ld_len,
    input ld_busy,
    input rb_we,
    input [6:0] rb_addr,
    input [31:0] rb_data,

    // elementwise unit
    output ew_push,
    output [2:0] ew_slot,
    output [31:0] ew_a,
    output [31:0] ew_b,
    input ew_can_push,
    input ew_can_far,         // ew_can_push for a pass through unit M
    output ew_pop,
    input [31:0] ew_result,
    input [11:0] ew_sum,      // signed byte sum of ew_result
    input ew_has,

    // writer
    output row_valid,
    output [31:0] row_addr,
    output [127:0] row_data,
    output [4:0] row_vc,
    input row_ready,

    // X buffer (fwd): word w of output row r -> X word (r / 16) * words + w, lane r % 16
    (* max_fanout = 24 *) output reg fx_we,
    output reg [3:0] fx_lane,
    output reg [11:0] fx_addr,
    output reg [31:0] fx_data
);
    localparam SRC_SCALAR = 4'd8;
    localparam SINK_SUM = 4'd8, SINK_WR = 4'd9;

    reg active;
    reg [1:0] m_job;
    wire m_ln = m_job == 2'd1 || m_job == 2'd3;
    wire m_smx = m_job == 2'd2;
    wire m_fuse = m_job == 2'd3;
    wire m_twoin = m_job == 2'd0 || m_job == 2'd3;   // A and B rows per output row
    wire m_mono = m_smx && m_slot[0];                 // softmax: max from the load-time class maxima
    wire m_gath = !m_smx && m_as == 16'hFFFF;         // A rows from the offset table (word-aligned)
    reg [7:0] m_rows, m_words;
    reg [15:0] m_as, m_bs, m_os;
    reg [2:0] m_slot;
    reg m_fwd;
    reg [11:0] fx_grp;      // X word of the current row's group
    assign busy = active;

    // TFLite fixed-point helpers (same as npu_ew)
    function signed [31:0] srdhm_finish(input signed [63:0] p);
        reg signed [63:0] t, u;
        begin
            t = p + (p >= 0 ? 64'sd1073741824 : -64'sd1073741823);
            u = t + (t < 0 ? 64'sd2147483647 : 64'sd0);
            srdhm_finish = u[62:31];
        end
    endfunction

    function signed [31:0] rdbp(input signed [31:0] x, input [4:0] e);
        reg signed [31:0] mask, rem, thr, shr;
        begin
            mask = (32'sd1 <<< e) - 32'sd1;
            rem = x & mask;
            thr = (mask >>> 1) + $signed({31'd0, x[31]});
            shr = x >>> e;
            rdbp = shr + $signed({31'd0, rem > thr});
        end
    endfunction

    // rdbp with the mask (1 << e) - 1 already made
    function signed [31:0] rdbp_k(input signed [31:0] x, input [4:0] e, input signed [31:0] mask);
        reg signed [31:0] rem, thr, shr;
        begin
            rem = x & mask;
            thr = (mask >>> 1) + $signed({31'd0, x[31]});
            shr = x >>> e;
            rdbp_k = shr + $signed({31'd0, rem > thr});
        end
    endfunction

    function signed [11:0] bytesum(input [31:0] w);
        bytesum = $signed({{4{w[7]}}, w[7:0]}) + $signed({{4{w[15]}}, w[15:8]}) +
                  $signed({{4{w[23]}}, w[23:16]}) + $signed({{4{w[31]}}, w[31:24]});
    endfunction

    // ---------------- scalar tables ----------------
    reg signed [17:0] mean_thr [0:255];
    reg signed [17:0] var_thr [0:255];
    reg [8:0] inv_lut [0:255];
    always @(posedge clk) begin
        if (tab_we && tab_sel == 4'd0) mean_thr[tab_idx[7:0]] <= tab_val[17:0];
        if (tab_we && tab_sel == 4'd1) var_thr[tab_idx[7:0]] <= tab_val[17:0];
        if (tab_we && tab_sel == 4'd2) inv_lut[tab_idx[7:0]] <= tab_val[8:0];
    end

    // softmax tables
    reg [1:0] col_class [0:127];
    // gathered A rows (a_stride = 0xFFFF): row r starts at a_base + a_off[r]
    reg [23:0] a_off [0:127];
    always @(posedge clk) begin
        if (tab_we && tab_sel == 4'd3) col_class[tab_idx[6:0]] <= tab_val[1:0];
        if (tab_we && tab_sel == 4'd9) a_off[tab_idx[6:0]] <= tab_val[23:0];
    end
    // pre, exp0 and accum are block RAMs with two synchronous read ports, one
    // per softmax lane. A table write takes port A; tables are written only
    // while the row unit is idle. Declared after the softmax datapath.

    // ---------------- pass engine state ----------------
    reg p_run;
    reg [3:0] p_src_a, p_src_b, p_sink;
    reg [31:0] p_sc_a, p_sc_b;
    reg [2:0] p_slot;
    reg [7:0] p_push, p_pop;
    // A pass may start pushing once the previous one has pushed all its words
    // (start_pass with the previous still popping): its sink waits here, and
    // its word j is pushed only after the previous pass has popped word j.
    reg pn_valid;
    reg [3:0] pn_sink;
    reg p_fill, pn_fill;   // the pass's results also go to offset cache entry oc_fe
    reg signed [17:0] sum2;
    // fast path (npu_mq): the job runs it, and per pass: words to push and pop,
    // operands through M (register set p_mset), second half of the row in Q
    reg m_fast;
    reg [7:0] p_len;
    reg p_mpass, p_mset, p_q;
    wire sq_half = m_fast && !m_words[0] && m_words[7:1] != 0;

    // writer packing
    reg [127:0] pack;
    reg [1:0] pack_n;
    reg pack_valid;
    reg [31:0] pack_addr;
    reg [4:0] pack_vc;
    reg [31:0] o_row;

    // ---------------- loads ----------------
    reg [7:0] ld_row;
    reg ld_b;              // next load is the B row (EW job)
    reg ld_wait;
    reg [2:0] ld_target;
    reg ld_prev;
    reg [1:0] rdy_a, rdy_b, inuse;
    reg [31:0] a_row, b_row;
    reg signed [17:0] xsum [0:1];
    reg [1:0] mis [0:1];

    wire sink_we;

    // ---------------- LayerNorm offset cache ----------------
    // The offset row beta - mean * gain depends only on (inv, mean). Sixteen
    // entries of 128 words, filled by the pass that computes the offset and
    // replaced in order; valid for one job (the tables change between jobs).
    // On a hit the entry is copied into tmp1 while the gain and x * gain passes
    // run, which skips the two offset passes.
    (* ram_style = "block" *) reg [31:0] oc_mem [0:2047];
    reg [15:0] oc_tag [0:15];
    reg [15:0] oc_val;
    reg [3:0] oc_ptr, oc_fe;
    wire oc_we = sink_we && p_fill;
    always @(posedge clk) if (oc_we) oc_mem[{oc_fe, p_pop[6:0]}] <= ew_result;
    reg cp_active, cp_v;
    reg [3:0] cp_e;
    reg [7:0] cp_rd;
    reg [6:0] cp_wa;
    reg [3:0] cp_dst;
    reg [31:0] oc_q;
    always @(posedge clk) oc_q <= oc_mem[{cp_e, cp_rd[6:0]}];

    // ---------------- buffers ----------------
    wire [31:0] rd [0:7];
    wire [31:0] rd1 [0:1];  // A buffers, second port: the softmax reads two bytes per cycle
    wire [6:0] smx_raddr;   // softmax pass 1 reads bytes through this word address
    // second port of the A buffers: softmax lane 1 (word of its byte x_i + mis + 1),
    // or the second half of a row for Q (word p_push + words / 2). One adder
    // with the choice in its operands, so no mux follows it.
    wire [8:0] r1_a, r1_b;
    wire [8:0] r1 = r1_a + r1_b + {8'd0, m_smx};
    wire [6:0] raddr1 = r1[8:2];
    wire [6:0] buf_raddr = m_smx ? smx_raddr : p_push[6:0];
    genvar gk;
    generate
        for (gk = 0; gk < 8; gk = gk + 1) begin : bufs
            reg [31:0] mem [0:127];
            always @(posedge clk) begin
                if (rb_we && ld_target == gk)
                    mem[rb_addr] <= rb_data;
                else if (sink_we && p_sink == gk)
                    mem[p_pop[6:0]] <= ew_result;
                else if (tab_we && tab_sel == gk && (gk == 4 || gk == 5) && !active)
                    mem[tab_idx[6:0]] <= tab_val;
                else if ((gk == 2 || gk == 7) && cp_v && cp_dst == gk)
                    mem[cp_wa] <= oc_q;
            end
            assign rd[gk] = mem[buf_raddr];
            if (gk < 2) begin : second
                assign rd1[gk] = mem[raddr1];
            end
        end
    endgenerate

    // ---------------- pass engine ----------------
    // the writer takes a full pack in the cycle a pop refills it
    wire sink_ok = p_sink != SINK_WR || !pack_valid || row_ready;
    // A push of the row unit (issue) goes to the EW unit, or through M, which
    // pushes into the EW unit 10 cycles later. A direct pass never follows an M
    // pass before that has been popped (pass_done), so the order holds.
    // The fast output pass may run behind a cache copy into tmp1: word j only
    // once the copy has written it.
    wire cp_wait = p_mpass && p_mset && cp_active && !(cp_v && p_push[6:0] < cp_wa);
    wire issue = p_run && p_push != p_len && (p_mpass ? ew_can_far : ew_can_push) &&
                 (!pn_valid || p_push < p_pop) && !cp_wait;
    wire [31:0] src_a = p_src_a == SRC_SCALAR ? p_sc_a : rd[p_src_a[2:0]];
    wire [31:0] src_b = p_src_b == SRC_SCALAR ? p_sc_b : rd[p_src_b[2:0]];
    wire m_busy, mo_valid, mo_set, q_busy, fast_cfg;
    wire [31:0] mo_a, mo_b;
    wire signed [17:0] q_acc;
    reg q_clear;
    assign ew_push = (issue && !p_mpass) || mo_valid;
    assign ew_slot = mo_valid ? (mo_set ? 3'd5 : 3'd3) : p_slot;
    assign ew_a = mo_valid ? mo_a : src_a;
    assign ew_b = mo_valid ? mo_b : src_b;
    npu_mq mq (
        .clk(clk), .rst_n(rst_n), .tab_we(tab_we), .tab_sel(tab_sel), .tab_idx(tab_idx), .tab_val(tab_val),
        .fast(fast_cfg),
        // c: the offset (tmp1) for the output pass, beta for the offset pass
        .m_issue(issue && p_mpass), .m_set(p_mset), .m_a(src_a), .m_b(src_b),
        .m_c(p_mset ? (m_fuse ? rd[7] : rd[2]) : rd[5]),
        .m_busy(m_busy), .mo_valid(mo_valid), .mo_set(mo_set), .mo_a(mo_a), .mo_b(mo_b),
        .mean(mean), .q_clear(q_clear), .q_issue(issue && p_q), .q_x(rd1[s]),
        .q_busy(q_busy), .q_acc(q_acc)
    );
`ifndef SYNTHESIS
    always @(posedge clk)
        if (issue && !p_mpass && m_busy) $display("ERROR: row unit: direct push while M is busy");
`endif
    assign ew_pop = p_run && ew_has && p_pop != p_len && sink_ok;
    assign sink_we = ew_pop && p_sink < 4'd8;
    wire pass_done = p_run && p_pop == p_len && p_push == p_len && !pn_valid && !q_busy &&
                     !(p_sink == SINK_WR && pack_valid);
    // all words pushed: the next pass of the row may start (its reads wait as above)
    wire pass_go = p_run && p_push == p_len && !pn_valid;
    // the fast path's passes may also find no pass running
    wire fast_go = !p_run || pass_go;
    // the Q lanes' part of sum2, added as the SQD pass ends
    wire q_add = st == S_P1 && pass_done && p_q;

    assign row_valid = pack_valid;
    assign row_addr = pack_addr;
    assign row_data = pack;
    assign row_vc = pack_vc;

    // ---------------- row sequencer ----------------
    localparam S_IDLE = 5'd0, S_WAIT = 5'd1, S_MEAN = 5'd2, S_P1 = 5'd3, S_VAR = 5'd4,
               S_P2 = 5'd5, S_P3 = 5'd6, S_P4 = 5'd7, S_P5 = 5'd8, S_P6 = 5'd9,
               S_EW = 5'd10, S_NEXT = 5'd11, S_INV = 5'd12, S_X1 = 5'd13, S_X2 = 5'd14,
               S_X3 = 5'd15, S_XR = 5'd16, S_XM = 5'd17, S_ADD = 5'd18, S_OC = 5'd19,
               S_OCL = 5'd20;
    reg [4:0] st;
    reg [7:0] pr_row;
    wire s = pr_row[0];
    reg [7:0] mean;
    reg [7:0] lo;
    // gain (buffer 6) and offset (tmp1) of the previous row of this job: a row
    // with the same variance index reuses the gain, with the same mean too the offset
    reg prev_ok;
    reg [7:0] prev_inv, prev_mean;
    reg skip;
    reg [2:0] bitn;
    reg srch;   // binary search running
    wire [7:0] cand = lo | (8'd1 << bitn);
    wire signed [17:0] thr_c = st == S_MEAN ? mean_thr[cand] : var_thr[cand];
    // Each search step takes two cycles (timing): the threshold of cand is
    // registered in the first (srch_ph = 0), compared in the second.
    reg srch_ph;
    reg signed [17:0] thr;
    always @(posedge clk) thr <= thr_c;
    wire signed [17:0] key = st == S_MEAN ? xsum[s] : sum2;
    wire [8:0] inv_e = inv_lut[lo];   // tables are indexed by value + 128
    // lookup in S_OCL, used in S_OC (tags are unique: an entry is added only on
    // a miss). A cycle of its own: variance index -> inv table -> 16 tag
    // compares was one long path (95 MHz).
    wire [15:0] oc_key = {r_inv, mean};
    reg oc_hit_c;
    reg [3:0] oc_hit_ec;
    integer oi;
    always @* begin
        oc_hit_c = 1'b0;
        oc_hit_ec = 4'd0;
        for (oi = 0; oi < 16; oi = oi + 1)
            if (oc_val[oi] && oc_tag[oi] == oc_key) begin
                oc_hit_c = 1'b1;
                oc_hit_ec = oi[3:0];
            end
    end
    reg r_hit, r_gain_ok, r_same, oc_use;
    reg [3:0] r_hit_e;
    reg [7:0] r_inv;
    // LN temporaries: 2 and 3, or 7 and this row's B buffer in an ADD+LN job
    wire [3:0] tmp1 = m_fuse ? 4'd7 : 4'd2;
    wire [3:0] tmp2 = m_fuse ? {3'd1, s} : 4'd3;

    // ---------------- softmax datapath ----------------
    reg [7:0] x_i;                 // issue index of the current pass
    reg signed [7:0] x_max;
    reg [31:0] x_sum;
    reg [5:0] x_exp;               // RDBP exponent = num_bits_over_unit + 23
    reg signed [31:0] x_mask;
    reg signed [31:0] x_scale;
    // output flush, overlapped with the next row
    reg fl_active;
    reg [3:0] fl_j;                // next chunk
    reg [31:0] fl_addr;
    wire [7:0] fl_rem = m_words - {fl_j, 4'd0};   // bytes left to flush
    // load-time largest score per (buffer, class) and which classes occur
    reg signed [7:0] cmax [0:7];
    reg [7:0] cseen;
    reg [2:0] xm_c;                // class being looked up (4 = done)
    reg xm_pend;
    // The sum and output passes take two columns per cycle: lane 0 column
    // x_i (even there), lane 1 column x_i + 1. The max pass takes one.
    // mis[s], registered: s and the row's mis are settled from S_WAIT on, a
    // cycle before the first pass uses them (95 MHz)
    reg [1:0] mis_s;
    always @(posedge clk) mis_s <= mis[s];
    wire [8:0] x_byte = {1'b0, x_i} + {7'd0, mis_s};
    wire [8:0] x_byte1 = x_byte + 9'd1;
    assign r1_a = m_smx ? {1'b0, x_i} : {p_push[6:0], 2'b00};
    assign r1_b = m_smx ? {7'd0, mis_s} : {m_words[7:1], 2'b00};
    assign smx_raddr = x_byte[8:2];
    wire [31:0] x_word = rd[{2'b00, s}];
    wire [31:0] x_word1 = rd1[s];
    wire [7:0] x_b = x_word[8 * x_byte[1:0] +: 8];
    wire [7:0] x_b1 = x_word1[8 * x_byte1[1:0] +: 8];
    wire x_more = {1'b0, x_i} < {1'b0, m_words};           // lane 0 in range
    wire x_more1 = {1'b0, x_i} + 9'd1 < {1'b0, m_words};   // lane 1 in range

    // v per column: even columns in vbuf0, odd in vbuf1
    reg [7:0] vbuf0 [0:63];
    reg [7:0] vbuf1 [0:63];
    wire signed [7:0] v_rd = vbuf0[x_i[6:1]];
    wire signed [7:0] v_rd1 = vbuf1[x_i[6:1]];
    wire [8:0] d9 = {x_max[7], x_max} - {v_rd[7], v_rd};
    wire [7:0] d = d9[7:0];
    wire [8:0] d9_1 = {x_max[7], x_max} - {v_rd1[7], v_rd1};
    wire [7:0] d1 = d9_1[7:0];

    // pass 1 stage 2, pass 2 stage 2
    reg p1v, p1v1;
    reg [6:0] p1_i;
    // pre[class][byte], looked up from the issue stage: lane 0 takes the class
    // maximum in the max-lookup state
    wire [1:0] pa_cls = st == S_XM ? xm_c[1:0] : col_class[x_i[6:0]];
    wire [7:0] pa_byte = st == S_XM ? cmax[{s, xm_c[1:0]}] : x_b;
    wire pre_we = tab_we && tab_sel == 4'd6;
    wire [9:0] pre_a = pre_we ? tab_idx : {pa_cls, pa_byte ^ 8'h80};
    wire [9:0] pre_b = {col_class[x_i[6:0] + 7'd1], x_b1 ^ 8'h80};
    (* ram_style = "block" *) reg [7:0] pre [0:1023];
    reg signed [7:0] p1_val, p1_val1;
    always @(posedge clk) begin
        if (pre_we) pre[pre_a] <= tab_val[7:0];
        p1_val <= pre[pre_a];
    end
    always @(posedge clk) p1_val1 <= pre[pre_b];
    // max - v straight from the lookup (one-pass sum in the monotone mode)
    wire [8:0] d9b = {x_max[7], x_max} - {p1_val[7], p1_val};
    wire [7:0] db = d9b[7:0];
    wire [8:0] d9b1 = {x_max[7], x_max} - {p1_val1[7], p1_val1};
    wire [7:0] db1 = d9b1[7:0];

    // load-time class maxima: byte lane j of a loaded word is column 4 * addr + j - mis
    wire [1:0] lt_buf = ld_target[0];
    wire lt_we = rb_we && ld_target[2:1] == 2'b00 && m_mono;
    wire lt_ok [0:3];
    wire [1:0] lt_cls [0:3];
    wire signed [7:0] lt_byte [0:3];
    genvar gj;
    generate
        for (gj = 0; gj < 4; gj = gj + 1) begin : ltl
            wire [8:0] e = {rb_addr, 2'b00} + gj;
            wire [8:0] i = e - {7'd0, mis[lt_buf]};
            assign lt_ok[gj] = e >= {7'd0, mis[lt_buf]} && i < {1'b0, m_words};
            assign lt_cls[gj] = col_class[i[6:0]];
            assign lt_byte[gj] = rb_data[8 * gj +: 8];
        end
    endgenerate
    function signed [7:0] smax(input signed [7:0] a, input signed [7:0] b);
        smax = a > b ? a : b;
    endfunction
    // The class/lane decode is registered and the maxima update a cycle later
    // (timing). The row reads cmax/cseen at least two cycles after its last
    // word arrives (ld_busy falls, then rdy_a, then S_WAIT -> S_XM).
    reg lq_we, lq_buf;
    // Each class's candidate bytes are decoded before the register, so only
    // the max tree sits between it and cmax.
    reg signed [7:0] lq_v [0:15];   // [4 * class + byte]: the byte, or -128
    reg [3:0] lt_any;               // per class: any byte of this word
    integer lc, lk;
    always @(posedge clk) begin
        lq_buf <= lt_buf;
        for (lc = 0; lc < 4; lc = lc + 1) begin
            for (lk = 0; lk < 4; lk = lk + 1)
                lq_v[4 * lc + lk] <= lt_ok[lk] && lt_cls[lk] == lc ? lt_byte[lk] : -8'sd128;
            lt_any[lc] <= (lt_ok[0] && lt_cls[0] == lc) || (lt_ok[1] && lt_cls[1] == lc) ||
                          (lt_ok[2] && lt_cls[2] == lc) || (lt_ok[3] && lt_cls[3] == lc);
        end
    end
    wire signed [7:0] lt_m [0:3];   // per class: largest byte of this word (-128 if none)
    generate
        for (gj = 0; gj < 4; gj = gj + 1) begin : ltc
            assign lt_m[gj] = smax(smax(lq_v[4 * gj], lq_v[4 * gj + 1]),
                                   smax(lq_v[4 * gj + 2], lq_v[4 * gj + 3]));
        end
    endgenerate
    // The word maxima are registered once more before they update cmax
    // (timing). The last word's update lands at the end of the cycle after
    // next; the row reads cmax no earlier than three cycles after that word
    // (ld_busy falls a cycle after it, rdy_a is set from that, then S_WAIT
    // moves to S_XM).
    reg lm_we, lm_buf;
    reg signed [7:0] lm [0:3];
    always @(posedge clk) begin
        lm_buf <= lq_buf;
        lm[0] <= lt_m[0]; lm[1] <= lt_m[1]; lm[2] <= lt_m[2]; lm[3] <= lt_m[3];
    end
    reg p2v, p2v1;
    reg [31:0] p2_acc, p2_acc1;
    wire acc_we = tab_we && tab_sel == 4'd8;
    wire [7:0] acc_a = acc_we ? tab_idx[7:0] : st == S_X2 && m_mono ? db : d;
    wire [7:0] acc_b = st == S_X2 && m_mono ? db1 : d1;
    (* ram_style = "block" *) reg [31:0] accum [0:255];
    always @(posedge clk) begin
        if (acc_we) accum[acc_a] <= tab_val;
        p2_acc <= accum[acc_a];
    end
    always @(posedge clk) p2_acc1 <= accum[acc_b];
    // exp0[max - v] for pass 3; m_b/m_b1 take it a cycle later
    wire e0_we = tab_we && tab_sel == 4'd7;
    wire [7:0] e0_a = e0_we ? tab_idx[7:0] : d;
    (* ram_style = "block" *) reg [31:0] exp0 [0:255];
    reg [31:0] e0_q, e0_q1;
    always @(posedge clk) begin
        if (e0_we) exp0[e0_a] <= tab_val;
        e0_q <= exp0[e0_a];
    end
    always @(posedge clk) e0_q1 <= exp0[d1];

    // shared multiplier (reciprocal and pass 3 lane 0), pass 3 lane 1 multiplier
    reg signed [31:0] m_a, m_b, m_b1;
    reg m_x3;
    reg signed [63:0] m_p0, m_p1, m1_p0, m1_p1;
    always @(posedge clk) begin
        m_p0 <= m_a * m_b;
        m_p1 <= m_p0;
        m1_p0 <= m_a * m_b1;
        m1_p1 <= m1_p0;
    end
    wire signed [31:0] m_res = srdhm_finish(m_p1);
    wire signed [31:0] m_res1 = srdhm_finish(m1_p1);

    // pass 3 pipeline: 1 lookup, 2 operands, 3 product, 4 product, 5 srdhm, 6 rdbp
    reg [6:1] q_v, q_w;            // lane 0, lane 1 valid
    reg [6:0] q_i1, q_i2, q_i3, q_i4, q_i5, q_i6;
    reg signed [31:0] q4r, q5r, q4r1, q5r1;
    wire signed [31:0] q_out = q5r - 32'sd128;
    wire [7:0] q_byte = q_out < -32'sd128 ? 8'h80 : q_out > 32'sd127 ? 8'h7F : q_out[7:0];
    wire signed [31:0] q_out1 = q5r1 - 32'sd128;
    wire [7:0] q_byte1 = q_out1 < -32'sd128 ? 8'h80 : q_out1 > 32'sd127 ? 8'h7F : q_out1[7:0];
    reg [127:0] obuf [0:7];

    // reciprocal FSM
    reg [2:0] r_st, r_wait;
    reg [1:0] r_k;
    reg signed [31:0] r_hd, r_x;
    function [5:0] clz32(input [31:0] v);
        integer k;
        begin
            clz32 = 6'd32;
            for (k = 0; k < 32; k = k + 1)
                if (v[k]) clz32 = 6'd31 - k[5:0];
        end
    endfunction
    function signed [31:0] sat_shl(input signed [31:0] v, input [1:0] e);
        reg signed [31:0] th;
        begin
            th = (32'sd1 <<< (6'd31 - e)) - 32'sd1;
            if (v > th) sat_shl = 32'sh7FFFFFFF;
            else if (v < -th) sat_shl = 32'sh80000000;
            else sat_shl = v <<< e;
        end
    endfunction
    // registered (95 MHz): x_sum is complete in the cycle that enters S_XR, so
    // this is already right in S_XR's first cycle
    reg [5:0] sum_clz;
    always @(posedge clk) sum_clz <= clz32(x_sum);
    wire [31:0] sum_norm = x_sum << sum_clz;

    always @(posedge clk) begin
        p1_i <= x_i[6:0];
        if (lm_we) begin
            cmax[{lm_buf, 2'd0}] <= smax(cmax[{lm_buf, 2'd0}], lm[0]);
            cmax[{lm_buf, 2'd1}] <= smax(cmax[{lm_buf, 2'd1}], lm[1]);
            cmax[{lm_buf, 2'd2}] <= smax(cmax[{lm_buf, 2'd2}], lm[2]);
            cmax[{lm_buf, 2'd3}] <= smax(cmax[{lm_buf, 2'd3}], lm[3]);
        end
        if (ld_start && ld_target[2:1] == 2'b00) begin
            cmax[{ld_target[0], 2'd0}] <= -8'sd128;
            cmax[{ld_target[0], 2'd1}] <= -8'sd128;
            cmax[{ld_target[0], 2'd2}] <= -8'sd128;
            cmax[{ld_target[0], 2'd3}] <= -8'sd128;
        end
        q_i1 <= x_i[6:0];
        q_i2 <= q_i1;
        q_i3 <= q_i2;
        q_i4 <= q_i3;
        q_i5 <= q_i4;
        q_i6 <= q_i5;
        q4r <= m_res;
        // x_exp is set in S_XR, long before the output pass reads q5r
        x_mask <= (32'sd1 <<< x_exp[4:0]) - 32'sd1;
        q5r <= rdbp_k(q4r, x_exp[4:0], x_mask);
        q4r1 <= m_res1;
        q5r1 <= rdbp_k(q4r1, x_exp[4:0], x_mask);
        // lane 0 writes column p1_i (odd only in the one-wide max pass), lane 1 column p1_i + 1
        if (p1v && !p1_i[0]) vbuf0[p1_i[6:1]] <= p1_val;
        if (p1v1 || (p1v && p1_i[0])) vbuf1[p1_i[6:1]] <= p1v1 ? p1_val1 : p1_val;
        if (q_v[6]) obuf[q_i6[6:4]][8 * q_i6[3:0] +: 8] <= q_byte;
        if (q_w[6]) obuf[q_i6[6:4]][8 * (q_i6[3:0] + 4'd1) +: 8] <= q_byte1;
    end

    task start_pass(input [3:0] sa, input [31:0] ca, input [3:0] sb, input [31:0] cb,
                    input [2:0] sl, input [3:0] sk, input fl);
        begin
            p_run <= 1;
            p_src_a <= sa;
            p_sc_a <= ca;
            p_src_b <= sb;
            p_sc_b <= cb;
            p_slot <= sl;
            p_push <= 0;
            p_len <= m_words;
            p_mpass <= 0;
            p_q <= 0;
            if (p_run && p_pop != p_len) begin
                pn_valid <= 1;
                pn_sink <= sk;
                pn_fill <= fl;
            end else begin
                p_sink <= sk;
                p_fill <= fl;
                p_pop <= 0;
                pack_n <= 0;
            end
        end
    endtask

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active <= 0;
            st <= S_IDLE;
            p_run <= 0;
            pn_valid <= 0;
            p_fill <= 0;
            cp_active <= 0;
            cp_v <= 0;
            pack_valid <= 0;
            ld_start <= 0;
            ld_wait <= 0;
            ld_prev <= 0;
            lq_we <= 0;
            lm_we <= 0;
            rdy_a <= 0;
            rdy_b <= 0;
            inuse <= 0;
            err_pulse <= 0;
            srch <= 0;
            srch_ph <= 0;
            p1v <= 0;
            p1v1 <= 0;
            p2v <= 0;
            p2v1 <= 0;
            q_v <= 0;
            q_w <= 0;
            m_x3 <= 0;
            r_wait <= 0;
            fl_active <= 0;
            xm_pend <= 0;
            fx_we <= 0;
        end else begin
            ld_start <= 0;
            err_pulse <= 0;
            q_clear <= 0;
            fx_we <= ew_pop && p_sink == SINK_WR && m_fwd;
            ld_prev <= ld_busy;
            lq_we <= lt_we;
            lm_we <= lq_we;

            if (start && !active) begin
                active <= 1;
                m_job <= job;
                m_rows <= rows;
                m_words <= words;
                m_as <= a_stride;
                m_bs <= b_stride;
                m_os <= o_stride;
                m_slot <= slot_cfg;
                m_fast <= fast_cfg && (job == 2'd1 || job == 2'd3);
                p_q <= 0;
                p_mpass <= 0;
                m_fwd <= fwd;
                fx_grp <= 0;
                a_row <= a_base;
                b_row <= b_base;
                o_row <= o_base;
                ld_row <= 0;
                ld_b <= 0;
                pr_row <= 0;
                prev_ok <= 0;
                oc_val <= 0;
                oc_ptr <= 0;
                skip <= 0;
                fl_active <= 0;
                rdy_a <= 0;
                rdy_b <= 0;
                inuse <= 0;
                st <= S_WAIT;
            end

            // ---- loads: one at a time, A then (EW job) B for each row ----
            if (active && !ld_start && !ld_wait && !ld_busy && ld_row != m_rows &&
                (ld_b || !inuse[ld_row[0]])) begin
                ld_start <= 1;
                ld_wait <= 1;
                if (ld_b) begin
                    ld_base <= b_row;
                    ld_len <= {2'd0, m_words, 2'b00};
                    ld_target <= {2'b01, ld_row[0]};
                    b_row <= b_row + {16'd0, m_bs};
                    ld_b <= 0;
                    ld_row <= ld_row + 8'd1;
                end else begin
                    // softmax rows may start at any byte: load the covering words
                    ld_base <= m_gath ? a_row + {8'd0, a_off[ld_row[6:0]]} : {a_row[31:2], 2'b00};
                    ld_len <= m_smx ? ({2'd0, m_words, 2'b00} + {10'd0, a_row[1:0]} + 12'd3) & 12'hFFC
                                    : {2'd0, m_words, 2'b00};
                    mis[ld_row[0]] <= m_smx ? a_row[1:0] : 2'd0;
                    ld_target <= {2'b00, ld_row[0]};
                    if (!m_gath) a_row <= a_row + {16'd0, m_as};
                    inuse[ld_row[0]] <= 1;
                    xsum[ld_row[0]] <= 0;
                    if (m_twoin) ld_b <= 1;
                    else ld_row <= ld_row + 8'd1;
                end
            end
            if (rb_we && ld_target[2:1] == 2'b00)
                xsum[ld_target[0]] <= xsum[ld_target[0]] + bytesum(rb_data);
            if (ld_start && ld_target[2:1] == 2'b00) cseen[{ld_target[0], 2'd0} +: 4] <= 4'd0;
            else if (lq_we) cseen[{lq_buf, 2'd0} +: 4] <= cseen[{lq_buf, 2'd0} +: 4] | lt_any;

            // the writer takes the pack (a refill below may set it again)
            if (pack_valid && row_ready) pack_valid <= 0;

            // ---- softmax output flush (overlaps the next row's max and sum) ----
            if (fl_active && (!pack_valid || row_ready)) begin
                if ({fl_j, 4'd0} < m_words) begin
                    pack <= obuf[fl_j[2:0]];
                    pack_vc <= fl_rem >= 8'd16 ? 5'd16 : fl_rem[4:0];
                    pack_addr <= fl_addr + {24'd0, fl_j, 4'd0};
                    pack_valid <= 1;
                    fl_j <= fl_j + 4'd1;
                end else fl_active <= 0;
            end
            if (ld_wait && ld_prev && !ld_busy) begin
                ld_wait <= 0;
                if (ld_target[1]) rdy_b[ld_target[0]] <= 1;
                else rdy_a[ld_target[0]] <= 1;
            end

            // ---- pass engine ----
            if (issue) p_push <= p_push + 8'd1;
            if (ew_pop) begin
                p_pop <= p_pop + 8'd1;
                // ADD+LN: the row sum for the mean is taken from the ADD pass
                if (m_fuse && p_sink[3:1] == 3'd0) xsum[p_sink[0]] <= xsum[p_sink[0]] + $signed(ew_sum);
                if (p_sink == SINK_WR && m_fwd) begin
                    fx_lane <= pr_row[3:0];
                    fx_addr <= fx_grp + {5'd0, p_pop[6:0]};
                    fx_data <= ew_result;
                end
                if (p_sink == SINK_WR) begin
                    pack[32 * pack_n +: 32] <= ew_result;
                    if (pack_n == 2'd3 || p_pop == m_words - 8'd1) begin
                        pack_valid <= 1;
                        pack_vc <= {1'b0, pack_n, 2'b00} + 5'd4;
                        pack_addr <= o_row + {22'd0, p_pop[7:2], 4'd0};
                        pack_n <= 0;
                    end else begin
                        pack_n <= pack_n + 2'd1;
                    end
                end
            end
            if (q_add || (ew_pop && p_sink == SINK_SUM)) sum2 <= sum2 + (q_add ? q_acc : $signed(ew_sum));
            // a queued pass takes over the pop side once the previous one is popped
            if (pn_valid && p_pop == p_len) begin
                p_sink <= pn_sink;
                p_fill <= pn_fill;
                p_pop <= 0;
                pack_n <= 0;
                pn_valid <= 0;
            end
            if (pass_done) p_run <= 0;

            // pass 3 operands: exp0 lookups issued last cycle
            m_x3 <= st == S_X3 && x_more;
            if (m_x3) begin
                m_b <= e0_q;
                m_b1 <= e0_q1;
            end

            // ---- offset cache copy ----
            cp_v <= cp_active && cp_rd != m_words;
            cp_wa <= cp_rd[6:0];
            if (cp_active) begin
                if (cp_rd != m_words) cp_rd <= cp_rd + 8'd1;
                else if (!cp_v) cp_active <= 0;
            end

            // ---- row sequencer ----
            case (st)
                S_WAIT: if (rdy_a[s] && (!m_twoin || rdy_b[s])) begin
                    if (m_mono) begin
                        st <= S_XM;
                        xm_c <= 0;
                        xm_pend <= 0;
                        x_max <= -8'sd128;
                    end else if (m_fuse) begin
                        // sum = slot(A, B) into the A buffer, in place
                        st <= S_ADD;
                        xsum[s] <= 0;
                        start_pass({3'd0, s}, 0, {3'd1, s}, 0, m_slot, {3'd0, s}, 1'b0);
                    end else if (m_smx) begin
                        st <= S_X1;
                        x_i <= 0;
                        x_max <= -8'sd128;
                    end else if (m_ln) begin
                        st <= S_MEAN;
                        lo <= 0;
                        bitn <= 3'd7;
                        srch <= 1;
                    end else begin
                        st <= S_EW;
                        start_pass({3'd0, s}, 0, {3'd1, s}, 0, m_slot, SINK_WR, 1'b0);
                    end
                end
                S_ADD: if (pass_done) begin
                    st <= S_MEAN;
                    lo <= 0;
                    bitn <= 3'd7;
                    srch <= 1;
                end
                S_MEAN: if (!srch_ph) srch_ph <= 1; else begin
                    srch_ph <= 0;
                    if (key >= thr) lo <= cand;
                    if (bitn == 3'd0) begin
                        st <= S_P1;
                        mean <= (key >= thr ? cand : lo) ^ 8'h80;
                        sum2 <= 0;
                        start_pass({3'd0, s}, 0, SRC_SCALAR,
                                   {4{(key >= thr ? cand : lo) ^ 8'h80}}, 3'd0, SINK_SUM, 1'b0);
                        q_clear <= 1;
                        if (sq_half) begin
                            p_len <= {1'b0, m_words[7:1]};
                            p_q <= 1;
                        end
                    end else bitn <= bitn - 3'd1;
                end
                S_P1: if (pass_done) begin
                    st <= S_VAR;
                    lo <= 0;
                    bitn <= 3'd7;
                end
                S_VAR: if (!srch_ph) srch_ph <= 1; else begin
                    srch_ph <= 0;
                    if (key >= thr) lo <= cand;
                    if (bitn == 3'd0) st <= S_INV;   // lo now settles to the variance index
                    else bitn <= bitn - 3'd1;
                end
                S_INV: begin
                    if (!inv_e[8]) err_pulse <= 1;
                    // buffer 6 holds the gain of prev_inv, tmp1 the offset of (prev_inv, prev_mean)
                    r_inv <= inv_e[7:0];
                    r_gain_ok <= prev_ok && inv_e[7:0] == prev_inv;
                    r_same <= prev_ok && inv_e[7:0] == prev_inv && mean == prev_mean;
                    prev_ok <= 1;
                    prev_inv <= inv_e[7:0];
                    prev_mean <= mean;
                    st <= S_OCL;
                end
                S_OCL: begin
                    r_hit <= oc_hit_c;
                    r_hit_e <= oc_hit_ec;
                    st <= S_OC;
                end
                S_OC: begin
`ifdef NPU_ROW_TRACE
                    $display("row %0d: gain %s, offset %s", pr_row, r_gain_ok ? "kept" : "computed",
                             r_same ? "kept" : r_hit ? "cached" : "computed");
`endif
                    if (r_same) begin
                        oc_use <= 0;
                        skip <= 1;
                        st <= S_P4;
                    end else begin
                        if (r_hit) begin
                            // copy the cached offset into tmp1 (done before P6 starts)
                            cp_active <= 1;
                            cp_e <= r_hit_e;
                            cp_rd <= 0;
                            cp_dst <= tmp1;
                            oc_use <= 1;
                        end else begin
                            oc_tag[oc_ptr] <= {r_inv, mean};
                            oc_val[oc_ptr] <= 1'b1;
                            oc_fe <= oc_ptr;
                            oc_ptr <= oc_ptr + 4'd1;
                            oc_use <= 0;
                        end
                        if (r_gain_ok) begin
                            skip <= 1;
                            st <= r_hit ? S_P4 : S_P2;
                        end else begin
                            start_pass(SRC_SCALAR, {4{r_inv}}, 4'd4, 0, 3'd1, 4'd6, 1'b0);
                            st <= m_fast && r_hit ? S_P4 : S_P2;
                        end
                    end
                end
                // P2..P6 each start once the previous pass has pushed all its words
                // Fast path: S_P2 starts the offset pass, S_P4 the output pass
                // (which reads tmp1: cp_wait), then S_P6.
                S_P2: if (m_fast ? fast_go : pass_go || skip) begin
                    skip <= 0;
                    if (m_fast) begin
                        start_pass(SRC_SCALAR, {4{mean}}, 4'd6, 0, 3'd3, tmp1, 1'b1);
                        p_mpass <= 1;
                        p_mset <= 0;
                        st <= S_P4;
                    end else if (oc_use) begin
                        start_pass({3'd0, s}, 0, 4'd6, 0, 3'd4, tmp2, 1'b0);
                        st <= S_P5;
                    end else begin
                        start_pass(SRC_SCALAR, {4{mean}}, 4'd6, 0, 3'd2, tmp1, 1'b0);
                        st <= S_P3;
                    end
                end
                S_P3: if (pass_go) begin
                    start_pass(4'd5, 0, tmp1, 0, 3'd3, tmp1, 1'b1);
                    st <= S_P4;
                end
                S_P4: if (m_fast ? fast_go : pass_go || skip) begin
                    skip <= 0;
                    if (m_fast) begin
                        start_pass({3'd0, s}, 0, 4'd6, 0, 3'd5, SINK_WR, 1'b0);
                        p_mpass <= 1;
                        p_mset <= 1;
                        st <= S_P6;
                    end else begin
                        start_pass({3'd0, s}, 0, 4'd6, 0, 3'd4, tmp2, 1'b0);
                        st <= S_P5;
                    end
                end
                S_P5: if (pass_go && !cp_active) begin
                    start_pass(tmp2, 0, tmp1, 0, 3'd5, SINK_WR, 1'b0);
                    st <= S_P6;
                end
                S_P6: if (pass_done) st <= S_NEXT;
                S_EW: if (pass_done) st <= S_NEXT;
                S_X1: begin
                    p1v <= x_more;
                    p1v1 <= 1'b0;
                    if (x_more) x_i <= x_i + 8'd1;
                    if (p1v && p1_val > x_max) x_max <= p1_val;
                    if (!x_more && !p1v) begin
                        st <= S_X2;
                        x_i <= 0;
                        x_sum <= 0;
                    end
                end
                S_XM: begin
                    // max over the classes present of pre[c][largest score of c]
                    // (the lookup of class xm_c lands in p1_val a cycle later)
                    xm_pend <= xm_c != 3'd4 && cseen[{s, xm_c[1:0]}];
                    if (xm_pend && p1_val > x_max) x_max <= p1_val;
                    if (xm_c != 3'd4) xm_c <= xm_c + 3'd1;
                    else begin
                        st <= S_X2;
                        x_i <= 0;
                        x_sum <= 0;
                    end
                end
                S_X2: if (m_mono) begin
                    // v by lookup (kept for the output pass), sum of accum[max - v]
                    p1v <= x_more;
                    p1v1 <= x_more1;
                    if (x_more) x_i <= x_i + 8'd2;
                    p2v <= p1v;
                    p2v1 <= p1v1;
                    if (p2v) x_sum <= x_sum + p2_acc + (p2v1 ? p2_acc1 : 32'd0);
                    if (!x_more && !p1v && !p2v) begin
                        st <= S_XR;
                        r_st <= 0;
                    end
                end else begin
                    p2v <= x_more;
                    p2v1 <= x_more1;
                    if (x_more) x_i <= x_i + 8'd2;
                    if (p2v) x_sum <= x_sum + p2_acc + (p2v1 ? p2_acc1 : 32'd0);
                    if (!x_more && !p2v) begin
                        st <= S_XR;
                        r_st <= 0;
                    end
                end
                S_XR: begin
                    // A product is in m_p1 two cycles after m_a/m_b; q4r holds
                    // srdhm_finish of it one cycle later, when r_wait reaches 0.
                    // Reading q4r keeps the 64-bit rounding out of the r_x path.
                    if (r_wait != 0) r_wait <= r_wait - 3'd1;
                    case (r_st)
                        3'd0: begin
                            // headroom: x << clz has its top bit set; half of it is
                            // RoundingHalfSum(shifted_sum_minus_one, One)
                            r_hd <= {1'b0, sum_norm[31:1]};
                            x_exp <= 6'd35 - sum_clz;
                            m_a <= {1'b0, sum_norm[31:1]};
                            m_b <= -32'sd1010580540;
                            r_wait <= 3'd3;
                            r_st <= 3'd1;
                        end
                        3'd1: if (r_wait == 0) begin
                            r_x <= 32'sd1515870810 + q4r;
                            r_k <= 0;
                            r_st <= 3'd2;
                        end
                        3'd2: begin
                            m_a <= r_hd;
                            m_b <= r_x;
                            r_wait <= 3'd3;
                            r_st <= 3'd3;
                        end
                        3'd3: if (r_wait == 0) begin
                            m_a <= r_x;
                            m_b <= 32'sd536870912 - q4r;
                            r_wait <= 3'd3;
                            r_st <= 3'd4;
                        end
                        3'd4: if (r_wait == 0) begin
                            r_x <= r_x + sat_shl(q4r, 2'd2);
                            r_k <= r_k + 2'd1;
                            r_st <= r_k == 2'd2 ? 3'd5 : 3'd2;
                        end
                        default: if (!fl_active) begin   // the output buffer is free
                            x_scale <= sat_shl(r_x, 2'd1);
                            st <= S_X3;
                            x_i <= 0;
                        end
                    endcase
                end
                S_X3: begin
                    q_v <= {q_v[5:1], x_more};
                    q_w <= {q_w[5:1], x_more1};
                    if (x_more) begin
                        x_i <= x_i + 8'd2;
                        m_a <= x_scale;
                    end
                    if (!x_more && q_v == 6'd0) begin
                        fl_active <= 1;
                        fl_j <= 0;
                        fl_addr <= o_row;
                        st <= S_NEXT;
                    end
                end
                // the last row waits for its flush
                S_NEXT: if (!p_run && !(pr_row + 8'd1 == m_rows && (fl_active || pack_valid))) begin
                    rdy_a[s] <= 0;
                    rdy_b[s] <= 0;
                    inuse[s] <= 0;
                    o_row <= o_row + {16'd0, m_os};
                    pr_row <= pr_row + 8'd1;
                    if (pr_row[3:0] == 4'd15) fx_grp <= fx_grp + {4'd0, m_words};
                    if (pr_row + 8'd1 == m_rows) begin
                        st <= S_IDLE;
                        active <= 0;
                    end else st <= S_WAIT;
                end
                default: ;
            endcase
        end
    end
endmodule
