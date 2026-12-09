// GEMM core: operand buffers, an 8 x 16 output-stationary MAC array, and the
// requantization pipeline that turns finished tiles into INT8 output rows.
//
// One RUN computes, for every group g of 8 tokens held in the X buffer,
//   out[8g + r][c] = requant(bias[c] + sum_k (X[8g + r][k] + x_off) * (W[c][k] + w_off))
// with the 16 output channels c held in W buffer `sbuf`. Each finished tile is
// copied into a shadow bank, so the array starts the next tile while the
// previous one drains through the requantizer one value per cycle.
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

    input [31:0] x_we,
    input [47:0] x_waddr,
    input [255:0] x_wdata,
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
    input row_ready
);
    // ---------------- operand buffers ----------------
    reg [11:0] xr_addr;
    reg [8:0] wr_addr;
    wire [63:0] x_rd [0:3];
    wire [127:0] w_rd [0:7];   // index = buf*4 + bank
    genvar gb, gw;
    generate
        for (gb = 0; gb < 4; gb = gb + 1) begin : xbank
            npu_ram #(.NB(8), .DEPTH(4096), .AW(12)) ram (
                .clk(clk), .we(x_we[8*gb +: 8]), .waddr(x_waddr[12*gb +: 12]),
                .wdata(x_wdata[64*gb +: 64]), .re(1'b1), .raddr(xr_addr), .rdata(x_rd[gb])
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
    integer bi;
    always @(posedge clk) begin
        if (bias_clear) begin
            for (bi = 0; bi < 16; bi = bi + 1) bias[{clear_sel, bi[3:0]}] <= 32'd0;
        end else if (bias_we) begin
            bias[{bias_sel, bias_idx}] <= bias_data;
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
    reg [3:0] pend_rows;
    reg [4:0] pend_vc;
    reg pend_buf;
    reg pend_last;
    wire issue = run && !(k == 12'd0 && cap_pending);
    wire k_last = k == K - 12'd1;

    // control pipeline: valid, first, last, sel[1:0], buf
    reg c1v, c1f, c1l, c1b; reg [1:0] c1s;
    reg c2v, c2f, c2l, c2b; reg [1:0] c2s;
    reg c3v, c3f, c3l;
    reg c4v, c4f, c4l;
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
        end else begin
            run_done <= 0;
            if (start && !run) begin
                run <= 1;
                rbuf <= sbuf;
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
                xr_addr <= xbase + {2'd0, k[11:2]};
                wr_addr <= k[10:2];
                if (k_last) begin
                    k <= 0;
                    xbase <= xbase + {2'd0, k4};
                    tile_addr <= tile_addr + {13'd0, out_stride, 3'd0};
                    rem_t <= rem_t > 8'd8 ? rem_t - 8'd8 : 8'd0;
                    cap_pending <= 1;
                    pend_addr <= tile_addr;
                    pend_rows <= rem_t > 8'd8 ? 4'd8 : rem_t[3:0];
                    pend_vc <= rvc;
                    pend_buf <= rbuf;
                    pend_last <= rem_t <= 8'd8;
                    if (rem_t <= 8'd8) run <= 0;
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

    // ---------------- operand select + offset ----------------
    // Idle cycles feed zeros, so the accumulators need no clock enable and
    // each multiply-accumulate maps onto one DSP48 (MREG + PREG, dynamic Z mux).
    reg signed [9:0] xa [0:7];
    reg signed [9:0] wb [0:15];
    wire [63:0] x_sel = x_rd[c2s];
    wire [127:0] w_selw = w_rd[{c2b, c2s}];
    integer ri, ci;
    always @(posedge clk) begin
        for (ri = 0; ri < 8; ri = ri + 1)
            xa[ri] <= c2v ? $signed({{2{x_sel[8*ri + 7]}}, x_sel[8*ri +: 8]}) + x_off : 10'sd0;
        for (ci = 0; ci < 16; ci = ci + 1)
            wb[ci] <= $signed({{2{w_selw[8*ci + 7]}}, w_selw[8*ci +: 8]}) + w_off;
    end

    // ---------------- MAC array ----------------
    wire [31:0] p_out [0:127];
    genvar r, c;
    generate
        for (r = 0; r < 8; r = r + 1) begin : row
            for (c = 0; c < 16; c = c + 1) begin : col
                npu_pe pe (.clk(clk), .a(xa[r]), .b(wb[c]), .clr(c4f), .p(p_out[16*r + c]));
            end
        end
    endgenerate

    // ---------------- capture + drain ----------------
    reg [31:0] shadow [0:127];
    reg [31:0] bias_sh [0:15];
    reg [2:0] dr;
    reg [3:0] dc;
    reg [3:0] d_rows;
    reg [31:0] d_addr;
    reg [4:0] d_vc;
    integer si;
    always @(posedge clk) begin
        if (capture) begin
            for (si = 0; si < 128; si = si + 1) shadow[si] <= p_out[si];
            for (si = 0; si < 16; si = si + 1) bias_sh[si] <= bias[{pend_buf, si[3:0]}];
        end
    end

    localparam FD = 8;
    reg [3:0] f_count;
    reg [2:0] inflight;
    wire row_start_ok = {1'b0, f_count} + {2'd0, inflight} < FD;
    wire d_step = drain_busy && (dc != 4'd0 || row_start_ok);
    wire row_push;

    // requant pipeline registers
    reg q1v, q2v, q3v, q4v, q5v, q6v;
    reg [3:0] q1c, q2c, q3c, q4c, q5c, q6c;
    reg q1e, q2e, q3e, q4e, q5e, q6e;
    reg [31:0] q1a, q2a, q3a, q4a, q5a, q6a;
    reg [4:0] q1n, q2n, q3n, q4n, q5n, q6n;
    reg signed [31:0] q1x, q2x;
    reg signed [63:0] q3x, q4x;
    reg signed [31:0] q5x, q6x;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            drain_busy <= 0;
            inflight <= 0;
        end else begin
            if (capture) begin
                drain_busy <= 1;
                dr <= 0;
                dc <= 0;
                d_rows <= pend_rows;
                d_addr <= pend_addr;
                d_vc <= pend_vc;
            end else if (d_step) begin
                dc <= dc + 4'd1;
                if (dc == 4'd15) begin
                    dr <= dr + 3'd1;
                    d_addr <= d_addr + {16'd0, out_stride};
                    if ({1'b0, dr} == d_rows - 4'd1) drain_busy <= 0;
                end
            end
            inflight <= inflight + {2'd0, d_step && dc == 4'd0} - {2'd0, row_push};
        end
    end

    wire [5:0] ls = shift > 0 ? shift[5:0] : 6'd0;
    wire [5:0] rs = shift < 0 ? 6'd0 - shift[5:0] : 6'd0;
    wire signed [63:0] q4n_t = q4x + (q4x >= 0 ? 64'sd1073741824 : -64'sd1073741823);
    wire signed [63:0] q4n_r = q4n_t + (q4n_t < 0 ? 64'sd2147483647 : 64'sd0);
    wire signed [31:0] q5_mask = (32'sd1 <<< rs) - 32'sd1;
    wire signed [31:0] q5_rem = q5x & q5_mask;
    wire signed [31:0] q5_thr = (q5_mask >>> 1) + $signed({31'd0, q5x[31]});
    wire signed [31:0] q5_shr = q5x >>> rs;
    wire signed [31:0] q5_res = q5_shr + $signed({31'd0, q5_rem > q5_thr});
    wire signed [31:0] q6_o = q6x + zp;
    wire signed [31:0] q6_lo = q6_o < amin ? amin : q6_o;
    wire signed [31:0] q6_c = q6_lo > amax ? amax : q6_lo;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q1v <= 0; q2v <= 0; q3v <= 0; q4v <= 0; q5v <= 0; q6v <= 0;
        end else begin
            q1v <= d_step;
            q1c <= dc; q1e <= dc == 4'd15; q1a <= d_addr; q1n <= d_vc;
            q1x <= shadow[{dr, dc}] + bias_sh[dc];

            q2v <= q1v; q2c <= q1c; q2e <= q1e; q2a <= q1a; q2n <= q1n;
            q2x <= q1x <<< ls;

            q3v <= q2v; q3c <= q2c; q3e <= q2e; q3a <= q2a; q3n <= q2n;
            q3x <= q2x * mult;

            q4v <= q3v; q4c <= q3c; q4e <= q3e; q4a <= q3a; q4n <= q3n;
            q4x <= q3x;

            q5v <= q4v; q5c <= q4c; q5e <= q4e; q5a <= q4a; q5n <= q4n;
            q5x <= q4n_r[62:31];

            q6v <= q5v; q6c <= q5c; q6e <= q5e; q6a <= q5a; q6n <= q5n;
            q6x <= q5_res;
        end
    end

    // ---------------- row assembly + FIFO ----------------
    reg [127:0] rowbuf;
    reg [127:0] row_next;
    always @* begin
        row_next = rowbuf;
        row_next[8*q6c +: 8] = q6_c[7:0];
    end
    always @(posedge clk) if (q6v) rowbuf <= row_next;
    assign row_push = q6v && q6e;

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
                fifo[f_wr] <= {q6n, q6a, row_next};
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
                  !c1v && !c2v && !c3v && !c4v && !c5v && f_count == 0;
endmodule


// One multiply-accumulate. use_dsp forces it into a DSP48: Vivado would
// otherwise build a 10x10 multiplier from LUTs.
(* use_dsp = "yes" *)
module npu_pe (
    input  wire               clk,
    input  wire signed [9:0]  a,
    input  wire signed [9:0]  b,
    input  wire               clr,
    output wire        [31:0] p
);
    reg signed [19:0] m;
    reg signed [31:0] acc;
    always @(posedge clk) begin
        m   <= a * b;
        acc <= (clr ? 32'sd0 : acc) + m;
    end
    assign p = acc;
endmodule
