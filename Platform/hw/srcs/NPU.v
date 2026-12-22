`timescale 1ns / 1ps
// INT8 GEMM accelerator for BERT FULLY_CONNECTED and BATCH_MATMUL.
//
// The CPU issues CUSTOM-0 instructions with funct3 = 4. funct7[6:4] selects the
// operation; funct7[0] picks one of the two W buffers and funct7[1] selects the
// k-major W layout.
//
//   0 CFG    rs1 = value, rs2[3:0] = register       (queued, waits until idle)
//   1 LOAD_X rs1 = address, rs2 = {rows[23:16], row stride[15:0]}       (queued)
//   2 LOAD_W rs1 = address, rs2 = bias address or 0                     (queued)
//   3 RUN    rs1 = output address, rs2[4:0] = valid output columns       (queued)
//   4 WAIT   returns error flags once the queue is empty and all units idle
//   5 STATUS returns {queue count, busy flags} at once; with funct7[3], the
//            number of set k-mask bits
//
// CFG register 15 controls k-skipping: bit 0 records the k-mask from the
// following RUNs (column 16i + c of RUN i is set when any value differs from the
// output zero point), bit 1 clears the mask, bit 2 makes X and row-major W loads
// keep only the bytes whose bit is set (rows of bits[27:16] bytes are read) and
// k-major W loads fetch only the rows whose bit is set (of bits[27:16] rows). A
// write also restarts the RUN count of the recording. Bit 3 makes each RUN skip,
// per group of 16 rows, the k where x + x_off is zero in every row of the group
// (from the bitmap the last LOAD_X or ffx RUNs wrote; not for X rows a row job
// forwarded). Bit 4 (ffx): RUNs read X from the small buffer (rows a row job
// forwarded there) and write their results into the X buffer and that bitmap,
// as X rows of K = 2048 (output column 16i + c of RUN i since the write), not
// to memory; the next RUNs, after another CFG 15 write, use them as X with
// x_off = -(output zero point). See npu_core. Bit 5 (full): a k-major LOAD_W
// that gathers (bit 2) stores each kept row at its own k, not packed, so W
// loads with K = kfull can follow an ffx RUN without knowing the kept count.
// It needs the merged bursts (stride 16, aligned address).
// A k-major LOAD_W with W stride 16 (and a 16-byte-aligned address) fetches
// runs of rows in single bursts.
//
// CFG register 14 holds {small[20], fwd[19], slot[18:16], words[15:8], rows[7:0]}
// for row-unit jobs. With fwd set, an EW, LN or ADD+LN job also writes each
// output row r into the X buffer as a GEMM X row of K = 4 * words (group
// r / 16, lane r % 16), and marks X ready: the next RUN may use it without a
// LOAD_X. Needs rows <= 128 and words <= 128. With small also set, the rows go
// to the small X buffer (64 KB, 8 groups x 128 words) instead, for ffx RUNs.
//   6 EW_CFG rs1 = value, rs2 = {slot[6:4], field[3:0]}
//   7 EW     funct7[3] = 0: push four INT8 pairs rs1, rs2 into slot funct7[2:0]
//            funct7[3] = 1: pop the oldest four INT8 results
//
// Queued commands return as soon as they enter the 16-entry queue, so the CPU
// only stalls on WAIT or a full queue. The dispatcher starts the head command
// when its unit is free: W loads alternate between two buffers, so the DMA
// fills one buffer while the MAC array reads the other.
module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    output wire [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output wire M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output wire [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output wire M_AXI_WLAST,
    output wire M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    output wire [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output wire M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    localparam OP_CFG = 3'd0, OP_LX = 3'd1, OP_LW = 3'd2, OP_RUN = 3'd3,
               OP_WAIT = 3'd4, OP_STATUS = 3'd5, OP_EWCFG = 3'd6, OP_EW = 3'd7;

    // ---------------- configuration ----------------
    reg [11:0] cfg_k;
    reg [7:0] cfg_t;
    reg [15:0] cfg_wstride;
    reg [15:0] cfg_ostride;
    reg signed [9:0] cfg_xoff, cfg_woff;
    reg signed [31:0] cfg_mult;
    reg signed [7:0] cfg_shift;
    reg signed [31:0] cfg_zp, cfg_amin, cfg_amax;
    reg [31:0] cfg_row_o;          // row unit: output base
    reg [15:0] cfg_row_as, cfg_row_bs, cfg_row_os;
    reg [7:0] cfg_row_rows, cfg_row_words;
    reg [2:0] cfg_row_slot;
    reg cfg_row_fwd;               // row unit: also write output rows into the X buffer
    reg cfg_row_sm;                // ... the small one
    reg sk_rec, sk_apply, sk_gs, sk_ffx, sk_full;
    reg [11:0] cfg_kfull;
    reg sk_clear, sk_reset;
    wire [6:0] km_addr, km_addr_b;
    wire [15:0] km_data, km_data_b;
    wire [11:0] km_count;
    wire rec_we;
    wire [6:0] rec_blk;
    wire [2:0] rec_pair;
    wire [1:0] rec_v;
    wire [13:0] k_plus = {2'd0, cfg_k} + 14'd3;
    wire [9:0] cfg_k4 = k_plus[11:2];

    // ---------------- command queue ----------------
    localparam QD = 16;
    // distributed RAM (written in its own block below): the command registers
    // then feed one write port instead of 16 entries of flip-flops (95 MHz)
    (* ram_style = "distributed" *) reg [70:0] queue [0:QD-1];
    reg [3:0] q_wr;
    (* max_fanout = 24 *) reg [3:0] q_rd;
    reg [4:0] q_count;
    wire q_full = q_count == QD;
    wire q_empty = q_count == 0;
    wire [70:0] head = queue[q_rd];
    wire [6:0] h_f7 = head[70:64];
    wire [31:0] h_rs1 = head[63:32];
    wire [31:0] h_rs2 = head[31:0];
    wire [2:0] h_op = h_f7[6:4];
    wire h_buf = h_f7[0];
    wire h_km = h_f7[1];
    wire h_row = h_op == OP_LX && h_f7[3];   // row-unit job; h_f7[1:0] = 0 EW, 1 LN, 2 softmax

    // ---------------- MAC clock ----------------
    wire clk2x, clk2x_locked;
    npu_clk2x clkgen (.clk(clk), .rst_n(rst_n), .clk2x(clk2x), .locked(clk2x_locked));
    (* ASYNC_REG = "TRUE" *) reg lock_meta, lock_ok;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) {lock_ok, lock_meta} <= 2'b00;
        else {lock_ok, lock_meta} <= {lock_meta, clk2x_locked};
    end

    // ---------------- units ----------------
    wire ld_busy, ld_err;
    wire core_running, core_idle, run_done, done_buf;
    wire wr_idle, wr_err;
    reg ld_start, core_start;
    reg [1:0] ld_mode;
    reg ld_buf;
    reg [31:0] ld_base, ld_bias;
    reg [11:0] ld_rows, ld_len;
    reg [15:0] ld_stride;
    reg core_buf;
    reg [31:0] core_out;
    reg [4:0] core_vc;

    // X buffer writes come from the loader (X loads), the row unit (forwarded
    // output rows) or, inside the core, the drain of an ffx RUN; no two write in
    // the same cycle. Forwarded rows go to the small buffer with cfg_row_sm.
    wire [63:0] ld_x_we;
    wire [47:0] ld_x_waddr;
    wire [31:0] ld_x_wdata;
    wire fx_we;
    wire [3:0] fx_lane;
    wire [11:0] fx_addr;
    wire [31:0] fx_data;
    wire [15:0] fx_lane_we = (fx_we && !cfg_row_sm) ? (16'd1 << fx_lane) : 16'd0;
    wire [15:0] xs_we = (fx_we && cfg_row_sm) ? (16'd1 << fx_lane) : 16'd0;
    wire [63:0] x_we = ld_x_we | {4{fx_lane_we}};
    wire [47:0] x_waddr = fx_we ? {4{fx_addr}} : ld_x_waddr;
    wire [31:0] x_wdata = fx_we ? fx_data : ld_x_wdata;
    wire w_sel;
    wire [63:0] w_we;
    wire [35:0] w_waddr;
    wire [511:0] w_wdata;
    wire bias_we, bias_sel, bias_clear, clear_sel;
    wire [3:0] bias_idx;
    wire [31:0] bias_data;
    wire row_valid, row_ready;
    wire [31:0] row_addr;
    wire [127:0] row_data;
    wire [4:0] row_vc;
    wire [3:0] gs_we, gs_wdata;
    wire [47:0] gs_waddr;

    // ---------------- row unit ----------------
    wire row_busy, row_err, rowu_ld_start, rb_we;
    wire [31:0] rowu_ld_base, rb_data;
    wire [11:0] rowu_ld_len;
    wire [6:0] rb_addr;
    reg row_start;
    reg [1:0] row_job;
    reg [31:0] row_a, row_b;
    wire rowu_push, rowu_pop;
    wire [2:0] rowu_slot;
    wire [31:0] rowu_a, rowu_b;
    wire rowu_valid;
    wire [31:0] rowu_addr;
    wire [127:0] rowu_data;
    wire [4:0] rowu_vc;
    wire row_mode = row_busy;

    wire core_row_valid, core_row_ready;
    wire [31:0] core_row_addr;
    wire [127:0] core_row_data;
    wire [4:0] core_row_vc;
    assign row_valid = row_mode ? rowu_valid : core_row_valid;
    assign row_addr = row_mode ? rowu_addr : core_row_addr;
    assign row_data = row_mode ? rowu_data : core_row_data;
    assign row_vc = row_mode ? rowu_vc : core_row_vc;
    assign core_row_ready = row_ready && !row_mode;

    npu_loader loader (
        .clk(clk), .rst_n(rst_n), .start(ld_start || rowu_ld_start),
        .mode(row_mode ? 2'd3 : ld_mode), .wbuf(ld_buf),
        .base(row_mode ? rowu_ld_base : ld_base), .rows(row_mode ? 12'd1 : ld_rows),
        .stride(row_mode ? 16'd0 : ld_stride),
        .rowlen(row_mode ? rowu_ld_len : ld_len),
        .bias_addr(row_mode ? 32'd0 : ld_bias), .k4(cfg_k4),
        .skip(sk_apply && !row_mode), .full(sk_full), .xoff(cfg_xoff), .mask_addr(km_addr), .mask_data(km_data),
        .mask_addr_b(km_addr_b), .mask_data_b(km_data_b),
        .busy(ld_busy), .err_pulse(ld_err),
        .araddr(M_AXI_ARADDR), .arlen(M_AXI_ARLEN), .arvalid(M_AXI_ARVALID),
        .arready(M_AXI_ARREADY), .rdata(M_AXI_RDATA), .rresp(M_AXI_RRESP),
        .rlast(M_AXI_RLAST), .rvalid(M_AXI_RVALID), .rready(M_AXI_RREADY),
        .x_we(ld_x_we), .x_addr(ld_x_waddr), .x_data(ld_x_wdata),
        .w_sel(w_sel), .w_we(w_we), .w_addr(w_waddr), .w_data(w_wdata),
        .bias_we(bias_we), .bias_sel(bias_sel), .bias_idx(bias_idx), .bias_data(bias_data),
        .bias_clear(bias_clear), .clear_sel(clear_sel),
        .rb_we(rb_we), .rb_addr(rb_addr), .rb_data(rb_data),
        .gs_we(gs_we), .gs_addr(gs_waddr), .gs_data(gs_wdata)
    );

    npu_core core (
        .clk(clk), .clk2x(clk2x), .rst_n(rst_n), .start(core_start), .sbuf(core_buf),
        .out_base(core_out), .vcols(core_vc),
        .K(cfg_k), .k4(cfg_k4), .T(cfg_t), .out_stride(cfg_ostride),
        .x_off(cfg_xoff), .w_off(cfg_woff), .mult(cfg_mult), .shift(cfg_shift),
        .zp(cfg_zp), .amin(cfg_amin), .amax(cfg_amax),
        .running(core_running), .run_done(run_done), .done_buf(done_buf), .idle(core_idle),
        .x_we(x_we), .x_waddr(x_waddr), .x_wdata(x_wdata),
        .ffx(sk_ffx), .xs_we(xs_we), .xs_waddr(fx_addr[9:0]), .xs_wdata(fx_data),
        .w_sel(w_sel), .w_we(w_we), .w_waddr(w_waddr), .w_wdata(w_wdata),
        .bias_we(bias_we), .bias_sel(bias_sel), .bias_idx(bias_idx), .bias_data(bias_data),
        .bias_clear(bias_clear), .clear_sel(clear_sel),
        .gs_en(sk_gs), .gs_we(gs_we), .gs_waddr(gs_waddr), .gs_wdata(gs_wdata),
        .row_valid(core_row_valid), .row_addr(core_row_addr), .row_data(core_row_data),
        .row_vc(core_row_vc), .row_ready(core_row_ready),
        .rec_en(sk_rec), .rec_reset(sk_reset), .rec_we(rec_we), .rec_blk(rec_blk), .rec_pair(rec_pair), .rec_v(rec_v)
    );

    npu_kmask kmask (
        .clk(clk), .rst_n(rst_n), .clear(sk_clear), .set_we(rec_we), .set_blk(rec_blk),
        .set_pair(rec_pair), .set_v(rec_v), .addr_a(km_addr), .data_a(km_data), .addr_b(km_addr_b), .data_b(km_data_b),
        .count(km_count)
    );

    npu_writer writer (
        .clk(clk), .rst_n(rst_n), .row_valid(row_valid), .row_addr(row_addr),
        .row_data(row_data), .row_vc(row_vc), .row_ready(row_ready),
        .awaddr(M_AXI_AWADDR), .awlen(M_AXI_AWLEN), .awvalid(M_AXI_AWVALID),
        .awready(M_AXI_AWREADY), .wdata(M_AXI_WDATA), .wstrb(M_AXI_WSTRB),
        .wlast(M_AXI_WLAST), .wvalid(M_AXI_WVALID), .wready(M_AXI_WREADY),
        .bresp(M_AXI_BRESP), .bvalid(M_AXI_BVALID), .bready(M_AXI_BREADY),
        .idle(wr_idle), .err_pulse(wr_err)
    );

    reg req;
    reg [2:0] r_f3;
    reg [6:0] r_f7;
    reg [31:0] r_rs1, r_rs2;

    // ---------------- elementwise unit ----------------
    reg ew_cfg_we, ew_push, ew_pop;
    wire ew_can_push, ew_can_far, ew_has;
    wire [31:0] ew_result;
    wire [11:0] ew_sum;
    reg tab_we;
    // The row unit's table write port, one cycle behind the command registers,
    // which are far from the tables (95 MHz). Tables are only read by row jobs
    // started later: a job is queued and dispatched, so it cannot start in the
    // cycle of a write.
    reg tab_we_q;
    reg [3:0] tab_sel_q;
    reg [9:0] tab_idx_q;
    reg [31:0] tab_val_q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) tab_we_q <= 1'b0;
        else tab_we_q <= tab_we;
    end
    always @(posedge clk) begin
        tab_sel_q <= r_rs2[19:16];
        tab_idx_q <= r_rs2[9:0];
        tab_val_q <= r_rs1;
    end
    npu_ew ew (
        .clk(clk), .rst_n(rst_n), .cfg_we(ew_cfg_we), .cfg_slot(r_rs2[6:4]),
        .cfg_field(r_rs2[3:0]), .cfg_value(r_rs1),
        .push(row_mode ? rowu_push : ew_push), .slot(row_mode ? rowu_slot : r_f7[2:0]),
        .a4(row_mode ? rowu_a : r_rs1), .b4(row_mode ? rowu_b : r_rs2),
        .can_push(ew_can_push), .can_push_far(ew_can_far), .pop(row_mode ? rowu_pop : ew_pop), .result(ew_result), .result_sum(ew_sum),
        .has_result(ew_has)
    );

    npu_row rowu (
        .clk(clk), .rst_n(rst_n), .start(row_start), .job(row_job),
        .a_base(row_a), .a_stride(cfg_row_as), .b_base(row_b), .b_stride(cfg_row_bs),
        .o_base(cfg_row_o), .o_stride(cfg_row_os), .rows(cfg_row_rows), .words(cfg_row_words),
        .slot_cfg(cfg_row_slot), .fwd(cfg_row_fwd), .busy(row_busy), .err_pulse(row_err),
        .tab_we(tab_we_q), .tab_sel(tab_sel_q), .tab_idx(tab_idx_q), .tab_val(tab_val_q),
        .ld_start(rowu_ld_start), .ld_base(rowu_ld_base), .ld_len(rowu_ld_len), .ld_busy(ld_busy),
        .rb_we(rb_we), .rb_addr(rb_addr), .rb_data(rb_data),
        .ew_push(rowu_push), .ew_slot(rowu_slot), .ew_a(rowu_a), .ew_b(rowu_b),
        .ew_can_push(ew_can_push), .ew_can_far(ew_can_far), .ew_pop(rowu_pop), .ew_result(ew_result), .ew_sum(ew_sum), .ew_has(ew_has),
        .row_valid(rowu_valid), .row_addr(rowu_addr), .row_data(rowu_data), .row_vc(rowu_vc),
        .row_ready(row_ready),
        .fx_we(fx_we), .fx_lane(fx_lane), .fx_addr(fx_addr), .fx_data(fx_data)
    );

    // ---------------- dispatcher ----------------
    reg [1:0] wbusy, wready;
    reg x_ready;
    reg ld_is_w, ld_wbuf, ld_prev;
    wire row_idle = !row_busy && !row_start;
    wire units_idle = !ld_busy && !ld_start && core_idle && !core_start && wr_idle && row_idle;
    reg can_go;
    always @* begin
        case (h_op)
            OP_CFG: can_go = units_idle;
            // (an ffx RUN's drain also writes the X buffer)
            OP_LX: can_go = h_row ? units_idle
                              : !ld_busy && !ld_start && !core_running && !core_start && row_idle &&
                                (!sk_ffx || core_idle);
            OP_LW: can_go = !ld_busy && !ld_start && !wbusy[h_buf] && row_idle;
            OP_RUN: can_go = !core_running && !core_start && wready[h_buf] && x_ready && !ld_start &&
                             row_idle;
            default: can_go = 1'b1;
        endcase
    end
    // Nothing is dispatched until clk2x runs; commands still enter the queue.
    wire dispatch = !q_empty && can_go && lock_ok;

    // ---------------- CPU request ----------------
    // (NPU_start never comes while a request is pending)
    reg [2:0] err;
    wire r_npu = r_f3 == 3'd4;
    wire r_queued = r_npu && r_f7[6:4] <= OP_RUN;
    wire push = req && r_queued && !q_full;
    always @(posedge clk) if (push && !NPU_start) queue[q_wr] <= {r_f7, r_rs1, r_rs2};
    wire all_idle = q_empty && units_idle;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            req <= 0;
            NPU_done <= 0;
            NPU_out <= 0;
            ew_cfg_we <= 0;
            ew_push <= 0;
            ew_pop <= 0;
            q_wr <= 0;
            q_rd <= 0;
            q_count <= 0;
            err <= 0;
            ld_start <= 0;
            core_start <= 0;
            wbusy <= 0;
            wready <= 0;
            x_ready <= 0;
            ld_prev <= 0;
            cfg_k <= 12'd1;
            cfg_t <= 8'd1;
            cfg_wstride <= 0;
            cfg_ostride <= 0;
            cfg_xoff <= 0;
            cfg_woff <= 0;
            cfg_mult <= 32'h40000000;
            cfg_shift <= 0;
            cfg_zp <= 0;
            cfg_amin <= -32'sd128;
            cfg_amax <= 32'sd127;
            row_start <= 0;
            tab_we <= 0;
            cfg_row_rows <= 8'd1;
            cfg_row_words <= 8'd1;
            cfg_row_fwd <= 1'b0;
            cfg_row_sm <= 1'b0;
            sk_ffx <= 0;
            sk_full <= 0;
            sk_rec <= 0;
            sk_apply <= 0;
            sk_gs <= 0;
            sk_clear <= 0;
            sk_reset <= 0;
            cfg_kfull <= 12'd0;
        end else begin
            sk_clear <= 0;
            sk_reset <= 0;
            NPU_done <= 0;
            ew_cfg_we <= 0;
            ew_push <= 0;
            ew_pop <= 0;
            ld_start <= 0;
            core_start <= 0;
            err <= err | {row_err, wr_err, ld_err};
            row_start <= 0;
            tab_we <= 0;

            // CPU side
            if (NPU_start) begin
                req <= 1;
                r_f3 <= funct3_i[2:0];
                r_f7 <= funct7_i[6:0];
                r_rs1 <= rs1_i;
                r_rs2 <= rs2_i;
            end else if (req) begin
                if (!r_npu) begin
                    NPU_out <= r_f3 == 3'd0 ? r_rs1 + r_rs2 + {25'd0, r_f7} : 32'd0;
                    NPU_done <= 1;
                    req <= 0;
                end else if (r_queued) begin
                    if (!q_full) begin
                        q_wr <= q_wr + 4'd1;
                        NPU_out <= 0;
                        NPU_done <= 1;
                        req <= 0;
                    end
                end else if (r_f7[6:4] == OP_EWCFG) begin
                    if (r_rs2[31]) tab_we <= 1;
                    else ew_cfg_we <= 1;
                    NPU_out <= 0;
                    NPU_done <= 1;
                    req <= 0;
                end else if (r_f7[6:4] == OP_EW && !r_f7[3]) begin
                    if (ew_can_push && !ew_push) begin
                        ew_push <= 1;
                        NPU_out <= 0;
                        NPU_done <= 1;
                        req <= 0;
                    end
                end else if (r_f7[6:4] == OP_EW) begin
                    if (ew_has && !ew_pop) begin
                        ew_pop <= 1;
                        NPU_out <= ew_result;
                        NPU_done <= 1;
                        req <= 0;
                    end
                end else if (r_f7[6:4] == OP_WAIT) begin
                    if (all_idle) begin
                        NPU_out <= {29'd0, err};
                        err <= 0;
                        NPU_done <= 1;
                        req <= 0;
                    end
                end else if (r_f7[6:4] == OP_STATUS && r_f7[3]) begin
                    NPU_out <= {20'd0, km_count};
                    NPU_done <= 1;
                    req <= 0;
                end else begin
                    NPU_out <= {q_count, 8'd0, ld_busy, core_running, !core_idle, !wr_idle,
                                wbusy, wready, x_ready, 2'd0, err};
                    NPU_done <= 1;
                    req <= 0;
                end
            end
            q_count <= q_count + {4'd0, push} - {4'd0, dispatch};

            // dispatch the head command
            if (dispatch) begin
                q_rd <= q_rd + 4'd1;
                case (h_op)
                    OP_CFG: case (h_rs2[3:0])
                        4'd0: cfg_k <= h_rs1[11:0];
                        4'd1: cfg_t <= h_rs1[7:0];
                        4'd2: cfg_wstride <= h_rs1[15:0];
                        4'd3: cfg_ostride <= h_rs1[15:0];
                        4'd4: cfg_xoff <= h_rs1[9:0];
                        4'd5: cfg_woff <= h_rs1[9:0];
                        4'd6: cfg_mult <= h_rs1;
                        4'd7: cfg_shift <= h_rs1[7:0];
                        4'd8: cfg_zp <= h_rs1;
                        4'd9: cfg_amin <= h_rs1;
                        4'd10: cfg_amax <= h_rs1;
                        4'd11: cfg_row_o <= h_rs1;
                        4'd12: {cfg_row_bs, cfg_row_as} <= h_rs1;
                        4'd13: cfg_row_os <= h_rs1[15:0];
                        4'd14: {cfg_row_sm, cfg_row_fwd, cfg_row_slot, cfg_row_words, cfg_row_rows} <= h_rs1[20:0];
                        4'd15: begin
                            sk_rec <= h_rs1[0];
                            sk_clear <= h_rs1[1];
                            sk_apply <= h_rs1[2];
                            sk_gs <= h_rs1[3];
                            sk_ffx <= h_rs1[4];
                            sk_full <= h_rs1[5];
                            cfg_kfull <= h_rs1[27:16];
                            sk_reset <= 1;
                        end
                        default: ;
                    endcase
                    OP_LX: if (h_row) begin
                        row_start <= 1;
                        // forwarded rows are the X operand of the next RUN
                        if (cfg_row_fwd) x_ready <= 1;
                        row_job <= h_f7[1:0];
                        row_a <= h_rs1;
                        row_b <= h_rs2;
                    end else begin
                        ld_start <= 1;
                        ld_mode <= 2'd0;
                        ld_base <= h_rs1;
                        ld_rows <= {4'd0, h_rs2[23:16]};
                        ld_stride <= h_rs2[15:0];
                        ld_len <= sk_apply ? cfg_kfull : cfg_k;
                        ld_bias <= 0;
                        ld_is_w <= 0;
                        x_ready <= 0;
                    end
                    OP_LW: begin
                        ld_start <= 1;
                        ld_mode <= h_km ? 2'd2 : 2'd1;
                        ld_buf <= h_buf;
                        ld_base <= h_rs1;
                        ld_rows <= h_km ? (sk_apply ? cfg_kfull : cfg_k) : 12'd16;
                        ld_stride <= cfg_wstride;
                        ld_len <= h_km ? 12'd16 : (sk_apply ? cfg_kfull : cfg_k);
                        ld_bias <= h_rs2;
                        ld_is_w <= 1;
                        ld_wbuf <= h_buf;
                        wbusy[h_buf] <= 1;
                        wready[h_buf] <= 0;
                    end
                    OP_RUN: begin
                        core_start <= 1;
                        core_buf <= h_buf;
                        core_out <= h_rs1;
                        core_vc <= h_rs2[4:0];
                    end
                    default: ;
                endcase
            end

            // unit completion
            ld_prev <= ld_busy;
            if (ld_prev && !ld_busy) begin
                if (ld_is_w) wready[ld_wbuf] <= 1;
                else x_ready <= 1;
            end
            if (run_done) begin
                wbusy[done_buf] <= 0;
                wready[done_buf] <= 0;
            end
        end
    end
endmodule
