// Read DMA. Streams matrix rows from DDR and scatters their bytes into the
// on-chip operand buffers in the order the MAC array consumes them.
//
// Every buffer is split into four sub-banks by k mod 4, so the four bytes of
// one AXI beat always land in four different sub-banks. Rows may start at any
// byte address: each byte is placed by its own k.
//
//   mode 0, X rows : byte k of row r -> X bank k%4, word grp(r)+k/4, lane r%16
//   mode 1, W rows : byte k of row r -> W bank k%4, word k/4,        lane r
//   mode 2, W k-major: row k holds 16 bytes for lanes 0..15 -> bank k%4, word k/4
//   mode 3, raw row : word w of a word-aligned row -> rb port, address w (row unit)
//
// With skip set (modes 0 and 1, word-aligned rows), only the bytes whose k-mask
// bit is set are kept, packed in order: byte k goes to k' = number of kept
// bytes before it in the row, and k' takes the place of k above. In mode 2,
// skip fetches only the rows k whose bit is set (rows = full K) and stores
// them as rows k' (gather).
//
// Mode 2 with a row stride of 16 bytes and a 16-byte-aligned base (a block
// stored as [K][16], rows contiguous) merges consecutive rows into one burst
// of up to 64 rows (no 4 KB crossing); with skip, a single dropped row between
// kept rows is fetched too and discarded, longer gaps end the burst. Each
// burst then costs one AXI transaction instead of one per row.
//
// The walk decides from registers only (timing): the k-mask word of row ar_k is
// held shifted so that bit 0 is ar_k (mw), the next word is read ahead (mw_nx;
// every step that leaves a word lands on the first bit of the next one), and
// ar_left counts the rows down for the end tests.
//
// With full (CFG 15 bit 5; with skip, in a merged mode 2 load), a kept row is stored at its
// own k instead of k'. Rows that are not fetched keep stale W bytes. The result
// stays exact: the array uses these loads after ffx RUNs (npu_core), where the
// k-mask and the group-skip bitmap come from the same output bytes, so a k
// with a clear mask bit has x + x_off = 0 in every row of every group, and
// each product (x + x_off) * (w + w_off) there is zero for any w. The core
// still adds such a k (without group skip, or as k = 4 * (k4 - 1) of a group
// with nothing set in its last word), with the offset terms |S|, rx and cw
// summed over the same k and W bytes as the products.
//
// Mode 0 also reports, per X buffer write, whether the byte differs from
// -x_off (gs_*): the core keeps one bit per (16-row group, k) that is set
// when any row of the group has a nonzero x + x_off there.
//
// A W load may also fetch 16 INT32 bias words. Several bursts can be in flight;
// a descriptor FIFO tells the R side what each returning beat belongs to.
module npu_loader (
    input clk,
    input rst_n,
    input start,
    input [1:0] mode,
    input wbuf,
    input [31:0] base,
    input [11:0] rows,
    input [15:0] stride,
    input [11:0] rowlen,
    input [31:0] bias_addr,
    input [9:0] k4,
    input skip,
    input full,
    input signed [9:0] xoff,
    output [6:0] mask_addr,
    input [15:0] mask_data,
    output [6:0] mask_addr_b,
    input [15:0] mask_data_b,
    output busy,
    output reg err_pulse,

    output [31:0] araddr,
    output [7:0] arlen,
    output arvalid,
    input arready,
    input [31:0] rdata,
    input [1:0] rresp,
    input rlast,
    input rvalid,
    output rready,

    output reg [63:0] x_we,
    output reg [47:0] x_addr,
    output reg [31:0] x_data,         // byte b for sub-bank b (the core copies it to the lanes)
    output reg w_sel,
    output reg [63:0] w_we,
    output reg [35:0] w_addr,
    output reg [511:0] w_data,
    output reg bias_we,
    output reg bias_sel,
    output reg [3:0] bias_idx,
    output reg [31:0] bias_data,
    output reg bias_clear,
    output reg clear_sel,
    output reg rb_we,
    output reg [6:0] rb_addr,
    output reg [31:0] rb_data,
    output reg [3:0] gs_we,
    output reg [47:0] gs_addr,         // {group[2:0], k/4[8:0]} per sub-bank
    output reg [3:0] gs_data
);
    localparam PH_ROWS = 2'd0, PH_BIAS = 2'd1, PH_DONE = 2'd2;
    localparam FD = 8;

    reg active;
    reg [1:0] m_mode;
    reg m_buf;
    reg [15:0] m_stride;
    reg [11:0] m_len;
    reg [31:0] m_bias;
    reg [9:0] m_k4;
    reg m_skip;
    reg m_gather;
    reg m_merge;                     // mode 2, contiguous 16-byte rows: merged bursts
    reg m_full;                      // merged gather: rows stay at their own k
    reg [7:0] m_zero;                // x byte equal to -x_off
    reg m_zero_ok;                   // -x_off is an INT8 value

    // ---------------- AR side ----------------
    reg [1:0] phase;
    reg [11:0] ar_row;               // rows fetched (k' in gather mode)
    reg [11:0] ar_k;                 // row index in memory
    reg [31:0] ar_row_addr;
    reg [10:0] ar_word;
    reg [11:0] ar_grp;
    reg arvalid_r;
    reg [31:0] araddr_r;
    reg [8:0] arlen_r;           // beats (1..256)

    wire [11:0] cur_len = phase == PH_BIAS ? 12'd64 : m_len;
    wire [1:0] cur_mis = ar_row_addr[1:0];
    wire [12:0] row_bytes = {11'd0, cur_mis} + {1'b0, cur_len} + 13'd3;
    wire [10:0] row_words = row_bytes[12:2];
    wire [29:0] cur_wa = ar_row_addr[31:2] + {19'd0, ar_word};
    wire [10:0] remaining = row_words - ar_word;
    wire [10:0] to_page = 11'd1024 - {1'b0, cur_wa[9:0]};
    wire [10:0] len_a = remaining < 11'd256 ? remaining : 11'd256;
    wire [10:0] burst = len_a < to_page ? len_a : to_page;
    // ar_word + burst == row_words, i.e. burst == remaining. burst is the
    // smallest of remaining, 256 and to_page, so this holds exactly when
    // remaining is at most both (no adder behind the burst compares).
    wire row_last_burst = remaining <= 11'd256 && remaining <= to_page;

    // The burst arithmetic above is four adders deep. Its result is
    // registered (q_*) and used one cycle later; calc_ok says the registered
    // copy reflects the current AR state, i.e. that state did not change in
    // the previous cycle. An issue leaves arvalid_r high for at least one
    // cycle, which is the cycle the next copy is computed in, so steady-state
    // AR issue is no slower.
    reg [29:0] q_wa;
    reg [8:0] q_burst;
    reg q_last;
    reg calc_ok;
    always @(posedge clk) begin
        q_wa <= cur_wa;
        q_burst <= burst[8:0];
        q_last <= row_last_burst;
    end

    // gather: is row ar_k kept, and are ar_k..ar_k+3 all dropped
    reg [15:0] mw, mw_nx;            // mask bits from ar_k up, and the next word
    reg prime;                       // first cycle of a gather: fetch word 0
    reg [11:0] ar_left;              // m_rows - ar_k
    assign mask_addr_b = ar_k[10:4] + {6'd0, !prime};
    wire g_bit = mw[0];
    wire end1_eq = ar_left == 12'd1;
    wire end1_ge = ar_left[11:1] == 11'd0;
    wire end4_ge = ar_left[11:2] == 10'd0 || ar_left == 12'd4;
    wire g_quad_clear = ar_k[1:0] == 2'd0 && mw[3:0] == 4'd0 && (ar_left[11:2] != 10'd0);
    wire [11:0] g_step = g_quad_clear ? 12'd4 : 12'd1;
    // mw and ar_left after a step of 1, 2 or 4 rows
    wire [15:0] mw1 = ar_k[3:0] == 4'd15 ? mw_nx : {1'b0, mw[15:1]};
    wire [15:0] mw2 = ar_k[3:0] == 4'd14 ? mw_nx : {2'b0, mw[15:2]};
    wire [15:0] mw4 = ar_k[3:0] == 4'd12 ? mw_nx : {4'b0, mw[15:4]};
    wire [11:0] left1 = ar_left - 12'd1;
    wire [11:0] left2 = ar_left - 12'd2;
    wire [11:0] left4 = ar_left - 12'd4;
    // Both next row addresses are added in parallel with the mask test.
    wire [31:0] ar_addr_p1 = ar_row_addr + {16'd0, m_stride};
    wire [31:0] ar_addr_p4 = ar_row_addr + {14'd0, m_stride, 2'b00};
    wire g_skip_now = m_gather && phase == PH_ROWS && !g_bit;
    wire rows_end = g_skip_now ? (g_quad_clear ? end4_ge : end1_ge) : end1_eq;
    always @(posedge clk) mw_nx <= mask_data_b;

    // Merged walk (m_merge). A run of rows [r_k0, ar_k) is open; it grows by
    // one kept row, or by a dropped row and the kept row after it (same mask
    // word), while it stays within 64 rows and one 4 KB page. ar_pg is the
    // 16-byte row index of ar_k within its page (0: row ar_k starts a page).
    reg r_open;
    reg [11:0] r_k0, r_kp0;
    reg [6:0] r_n;
    reg [7:0] ar_pg;
    wire mg_keep = !m_gather || g_bit;
    wire mg_keep1 = !m_gather || (ar_k[3:0] != 4'hF && mw[1]);
    wire mg_end = ar_left == 12'd0;
    wire mg_ext1 = mg_keep && r_n != 7'd64 && ar_pg != 8'd0;
    wire mg_ext2 = !mg_keep && mg_keep1 && !end1_ge && r_n < 7'd63 && ar_pg != 8'd0 && ar_pg != 8'hFF;
    wire mg_slot = !arvalid_r && count < FD - 1;

    // Descriptor FIFO: {is_bias, row[11:0], word0[10:0], len[8:0], mis[1:0], grp[11:0]} = 47 bits
    reg [46:0] fifo [0:FD-1];
    reg [2:0] wr_ptr, rd_ptr;
    reg [3:0] count;
    wire push = arvalid_r && arready;
    wire [46:0] head = fifo[rd_ptr];
    wire h_bias = head[46];
    wire [11:0] h_row = head[45:34];
    wire [10:0] h_word0 = head[33:23];
    wire [8:0] h_len = head[22:14];
    wire [1:0] h_mis = head[13:12];
    wire [11:0] h_grp = head[11:0];

    reg [8:0] beat;
    assign rready = count != 0;
    wire beat_fire = rvalid && rready;
    wire pop = beat_fire && beat == h_len - 9'd1;

    assign arvalid = arvalid_r;
    assign araddr = araddr_r;
    assign arlen = arlen_r[7:0] - 8'd1;
    assign busy = active;

    reg [46:0] stage_full;
    reg s_fire;                      // R side stage 1 holds a beat (see below)
    reg t_fire;                      // R side stage 2 holds a beat
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active <= 0;
            phase <= PH_DONE;
            arvalid_r <= 0;
            calc_ok <= 0;
            wr_ptr <= 0;
            rd_ptr <= 0;
            count <= 0;
            beat <= 0;
            bias_clear <= 0;
        end else begin
            bias_clear <= 0;
            calc_ok <= 1;
            if (start && !active) begin
                calc_ok <= 0;
                active <= 1;
                m_mode <= mode;
                m_buf <= wbuf;
                m_stride <= stride;
                m_len <= rowlen;
                m_bias <= bias_addr;
                m_k4 <= k4;
                m_skip <= skip && (mode == 2'd0 || mode == 2'd1);
                m_gather <= skip && mode == 2'd2;
                m_merge <= mode == 2'd2 && stride == 16'd16 && base[3:0] == 4'd0;
                m_full <= full && skip && mode == 2'd2 && stride == 16'd16 && base[3:0] == 4'd0;
                m_zero <= 8'd0 - xoff[7:0];
                m_zero_ok <= xoff >= -10'sd127 && xoff <= 10'sd128;
                r_open <= 0;
                prime <= skip && mode == 2'd2;
                ar_left <= rows;
                ar_pg <= base[11:4];
                phase <= PH_ROWS;
                ar_row <= 0;
                ar_k <= 0;
                ar_row_addr <= base;
                ar_word <= 0;
                ar_grp <= 0;
                if ((mode == 2'd1 || mode == 2'd2) && bias_addr == 32'd0) bias_clear <= 1;
                clear_sel <= wbuf;
            end else if (active) begin
                // Drop rows whose mask bit is clear (gather), or stage the next burst.
                // Dropping does not wait for the AR handshake: the staged
                // burst's address, length and descriptor are already in
                // araddr_r/arlen_r/stage_full, so the walk can move on while
                // arvalid_r is high, and calc_ok is set again by the time the
                // handshake completes.
                if (prime) begin
                    prime <= 0;
                    mw <= mask_data_b;
                end else if (m_merge && phase == PH_ROWS) begin
                    if (mg_end || (r_open && !mg_ext1 && !mg_ext2)) begin
                        // close the open run (one burst), or finish the rows
                        if (r_open) begin
                            if (mg_slot) begin
                                arvalid_r <= 1;
                                araddr_r <= ar_row_addr + {16'd0, r_k0, 4'd0};
                                arlen_r <= {r_n, 2'b00};
                                stage_full <= {1'b0, r_kp0, 11'd0, r_n, 2'b00, 2'b00, r_k0};
                                r_open <= 0;
                            end
                        end else begin
                            calc_ok <= 0;
                            ar_word <= 0;
                            if (m_bias != 32'd0) begin
                                phase <= PH_BIAS;
                                ar_row_addr <= m_bias;
                            end else begin
                                phase <= PH_DONE;
                            end
                        end
                    end else if (r_open) begin
                        ar_row <= ar_row + 12'd1;
                        if (mg_ext1) begin
                            r_n <= r_n + 7'd1;
                            ar_k <= ar_k + 12'd1;
                            mw <= mw1;
                            ar_left <= left1;
                            ar_pg <= ar_pg + 8'd1;
                        end else begin
                            r_n <= r_n + 7'd2;
                            ar_k <= ar_k + 12'd2;
                            mw <= mw2;
                            ar_left <= left2;
                            ar_pg <= ar_pg + 8'd2;
                        end
                    end else if (mg_keep) begin
                        r_open <= 1;
                        r_k0 <= ar_k;
                        r_kp0 <= ar_row;
                        r_n <= 7'd1;
                        ar_row <= ar_row + 12'd1;
                        ar_k <= ar_k + 12'd1;
                        mw <= mw1;
                        ar_left <= left1;
                        ar_pg <= ar_pg + 8'd1;
                    end else begin
                        ar_k <= ar_k + g_step;
                        mw <= g_quad_clear ? mw4 : mw1;
                        ar_left <= g_quad_clear ? left4 : left1;
                        ar_pg <= ar_pg + g_step[7:0];
                    end
                end else if (phase != PH_DONE && g_skip_now) begin
                    calc_ok <= 0;
                    if (rows_end) begin
                        if (m_bias != 32'd0) begin
                            phase <= PH_BIAS;
                            ar_row_addr <= m_bias;
                        end else begin
                            phase <= PH_DONE;
                        end
                    end else begin
                        ar_k <= ar_k + g_step;
                        mw <= g_quad_clear ? mw4 : mw1;
                        ar_left <= g_quad_clear ? left4 : left1;
                        ar_row_addr <= g_quad_clear ? ar_addr_p4 : ar_addr_p1;
                    end
                end else if (!arvalid_r && phase != PH_DONE && count < FD - 1 && calc_ok) begin
                    calc_ok <= 0;
                    arvalid_r <= 1;
                    araddr_r <= {q_wa, 2'b00};
                    arlen_r <= q_burst;
                    stage_full <= {phase == PH_BIAS, ar_row, ar_word, q_burst, cur_mis, ar_grp};
                    if (q_last) begin
                        ar_word <= 0;
                        if (phase == PH_BIAS || rows_end) begin
                            if (phase == PH_ROWS && m_mode != 2'd0 && m_bias != 32'd0) begin
                                phase <= PH_BIAS;
                                ar_row_addr <= m_bias;
                            end else begin
                                phase <= PH_DONE;
                            end
                        end else begin
                            ar_row <= ar_row + 12'd1;
                            ar_k <= ar_k + 12'd1;
                            mw <= mw1;
                            ar_left <= left1;
                            ar_row_addr <= ar_addr_p1;
                            if (ar_row[3:0] == 4'd15) ar_grp <= ar_grp + {2'd0, m_k4};
                        end
                    end else begin
                        ar_word <= ar_word + {2'd0, q_burst};
                    end
                end
                if (push) arvalid_r <= 0;
                if (phase == PH_DONE && !arvalid_r && count == 0 && !s_fire && !t_fire && u_ok == 4'd0) active <= 0;
            end

            if (push) begin
                fifo[wr_ptr] <= stage_full;
                wr_ptr <= wr_ptr + 3'd1;
            end
            if (beat_fire) beat <= pop ? 9'd0 : beat + 9'd1;
            if (pop) rd_ptr <= rd_ptr + 3'd1;
            count <= count + {3'd0, push} - {3'd0, pop};
        end
    end

    // ---------------- R side: scatter ----------------
    // Stage 1 registers the beat with its descriptor fields; the scatter
    // below (mask lookup, kept-byte ranks, lane select) runs on that copy one
    // cycle later. busy stays high until stages 1 and 2 are empty, so every
    // buffer write still lands before busy falls.
    reg [31:0] s_rdata;
    reg [1:0] s_rresp;
    reg s_bias;
    reg [11:0] s_row, s_grp;
    reg [1:0] s_mis;
    reg [10:0] s_widx;
    reg [11:0] s_korig;              // merged mode: memory row of this beat
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) s_fire <= 0;
        else s_fire <= beat_fire;
    end
    always @(posedge clk) begin
        s_korig <= h_grp + {6'd0, beat[7:2]};
        s_rdata <= rdata;
        s_rresp <= rresp;
        s_bias <= h_bias;
        s_row <= h_row;
        s_grp <= h_grp;
        s_mis <= h_mis;
        s_widx <= h_word0 + {2'd0, beat};
    end

    // Stage 2 (t): the beat once more, with its four mask bits. The mask
    // lookup runs on stage 1; the scatter below runs on this copy (timing).
    // busy also waits for this stage.
    reg [31:0] t_rdata;
    reg [1:0] t_rresp;
    reg t_bias;
    reg [11:0] t_row, t_grp;
    reg [1:0] t_mis;
    reg [10:0] t_widx;
    reg t_first;                     // t_widx == 0, registered (95 MHz)
    reg [3:0] t_mk;
    reg t_keep;                      // merged mode: this row is kept
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) t_fire <= 0;
        else t_fire <= s_fire;
    end
    always @(posedge clk) begin
        t_rdata <= s_rdata;
        t_rresp <= s_rresp;
        t_bias <= s_bias;
        t_row <= m_full ? s_korig : s_row;
        t_grp <= s_grp;
        t_mis <= s_mis;
        t_widx <= s_widx;
        t_first <= s_widx == 11'd0;
        t_mk <= mask_data[4 * s_widx[1:0] +: 4];
        t_keep <= !m_gather || mask_data[s_korig[3:0]];
    end

    // Byte lane j of this beat holds row byte k = 4*t_widx + j - mis. Sub-bank b
    // takes the byte with k % 4 == b, which sits in lane (b + mis) % 4.
    // Unsigned arithmetic only: a signed form of this mapping simulated
    // correctly but synthesized differently.
    wire [1:0] lane_j [0:3];
    wire [12:0] lane_k [0:3];
    wire lane_ok [0:3];
    genvar gl;
    generate
        for (gl = 0; gl < 4; gl = gl + 1) begin : lanes
            wire [1:0] j = gl[1:0] + t_mis;
            wire [12:0] e = {t_widx, 2'b00} + {11'd0, j};
            assign lane_j[gl] = j;
            assign lane_k[gl] = e - {11'd0, t_mis};
            assign lane_ok[gl] = e >= {11'd0, t_mis} && lane_k[gl] < {1'b0, m_len};
        end
    endgenerate
    // Kept-byte packing (skip mode): mask bits of this beat's four bytes.
    assign mask_addr = m_merge ? s_korig[10:4] : s_widx[8:2];
    // merged mode: kept rows of this burst before the current one
    reg [11:0] kc;
    wire [11:0] kc_cur = t_first ? 12'd0 : kc;
    wire [11:0] t_prow = t_row + kc_cur;
    wire [11:0] w_row = (m_merge && !m_full) ? t_prow : t_row;
    wire w_ok = !m_merge || t_keep;
    // group-skip bits: one more stage behind the X write (x_data holds the bytes)
    reg [3:0] u_ok;
    reg [6:0] u_row;
    reg [35:0] u_k4;
    wire [3:0] mk = t_mk;
    reg [11:0] rank;                 // kept bytes before this beat in the row
    wire [11:0] rbase = t_first ? 12'd0 : rank;
    wire [2:0] pre [0:3];
    assign pre[0] = 3'd0;
    assign pre[1] = {2'd0, mk[0]};
    assign pre[2] = {2'd0, mk[0]} + {2'd0, mk[1]};
    assign pre[3] = {2'd0, mk[0]} + {2'd0, mk[1]} + {2'd0, mk[2]};
    wire [2:0] kept = pre[3] + {2'd0, mk[3]};

    // Per sub-bank b: which beat lane feeds it, its (packed) k, and whether it writes.
    reg [1:0] bl [0:3];
    reg [12:0] bk [0:3];
    reg bok [0:3];
    integer b, j;
    always @* begin
        for (b = 0; b < 4; b = b + 1) begin
            if (m_skip) begin
                bl[b] = 2'd0;
                bk[b] = 13'd0;
                bok[b] = 1'b0;
                // At most one kept lane matches a sub-bank. The row-length
                // test only gates the write (bok), so the data select does
                // not wait for it (95 MHz); without a write, bl and bk are
                // not used.
                for (j = 0; j < 4; j = j + 1) begin
                    if (mk[j] && ((rbase[1:0] + pre[j][1:0]) == b[1:0])) begin
                        bl[b] = j[1:0];
                        bk[b] = {1'b0, rbase} + {10'd0, pre[j]};
                        bok[b] = {t_widx, 2'b00} + j < {2'd0, m_len};
                    end
                end
            end else begin
                bl[b] = lane_j[b];
                bk[b] = lane_k[b];
                bok[b] = lane_ok[b];
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_we <= 0;
            w_we <= 0;
            bias_we <= 0;
            err_pulse <= 0;
            rb_we <= 0;
            rank <= 0;
            u_ok <= 0;
            gs_we <= 0;
        end else begin
            rb_we <= 0;
            x_we <= 0;
            w_we <= 0;
            bias_we <= 0;
            err_pulse <= t_fire && t_rresp != 2'b00;
            w_sel <= m_buf;
            bias_sel <= m_buf;
            if (t_fire && !t_bias) rank <= rbase + {9'd0, kept};
            if (t_fire && !t_bias) kc <= t_widx[1:0] == 2'd3 && t_keep ? kc_cur + 12'd1 : kc_cur;
            u_ok <= 0;
            for (b = 0; b < 4; b = b + 1) begin
                gs_we[b] <= u_ok[b] && (u_row[3:0] == 4'd0 || !m_zero_ok || x_data[8*b +: 8] != m_zero);
                gs_data[b] <= !m_zero_ok || x_data[8*b +: 8] != m_zero;
                gs_addr[12*b +: 12] <= {u_row[6:4], u_k4[9*b +: 9]};
            end
            if (t_fire) begin
                if (m_mode == 2'd3) begin
                    rb_we <= 1;
                    rb_addr <= t_widx[6:0];
                    rb_data <= t_rdata;
                end else if (t_bias) begin
                    bias_we <= 1;
                    bias_idx <= t_widx[3:0];
                    bias_data <= t_rdata;
                end else if (m_mode == 2'd2) begin
                    for (b = 0; b < 4; b = b + 1) begin
                        w_we[16*b +: 16] <= (w_ok && w_row[1:0] == b) ? (16'h000F << (4 * t_widx[1:0])) : 16'h0000;
                        w_addr[9*b +: 9] <= w_row[10:2];
                        w_data[128*b +: 128] <= {4{t_rdata}};
                    end
                end else begin
                    u_row <= t_row[6:0];
                    for (b = 0; b < 4; b = b + 1) begin
                        if (m_mode == 2'd0) begin
                            u_ok[b] <= bok[b];
                            u_k4[9*b +: 9] <= bk[b][10:2];
                            x_we[16*b +: 16] <= bok[b] ? (16'd1 << t_row[3:0]) : 16'd0;
                            x_addr[12*b +: 12] <= t_grp + {1'b0, bk[b][12:2]};
                            x_data[8*b +: 8] <= t_rdata[8*bl[b] +: 8];
                        end else begin
                            w_we[16*b +: 16] <= bok[b] ? (16'd1 << t_row[3:0]) : 16'd0;
                            w_addr[9*b +: 9] <= bk[b][10:2];
                            w_data[128*b +: 128] <= {16{t_rdata[8*bl[b] +: 8]}};
                        end
                    end
                end
            end
        end
    end
endmodule
