`timescale 1ns/1ps
// Random test of dcache_pro against a flat reference memory.
// CPU side mimics MEM.v's fast path: one-cycle rd/wr pulse, address/data/mask
// held until dcache_data_vld_o. Memory side mimics dcache_axiBus_bridge:
// rm_rdy/wm_rdy, wm_data taken while wm_vld, rm_complete/wm_complete pulses.
// Also: fence.i clean_all walks (memory must then equal the reference) and
// invalidates after an "NPU" writes a line behind the cache.
module tb;
    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    reg [31:0] addr, wdata;
    reg [3:0] mask;
    reg req_rd, req_wr, inval, clean_all;
    wire [31:0] data0, data1;
    wire sel;
    wire [31:0] rdata = sel ? data1 : data0;
    wire rdy, dvld, hit, clean_done;
    wire [1:0] exc;
    wire [31:0] mem_addr;
    reg rm_rdy, wm_rdy, rm_complete, wm_complete;
    reg [255:0] rm_data;
    wire rm_vld, wm_vld;
    wire [255:0] wm_data;

    dcache_pro dut (
        .clk(clk), .rst_n(rst_n),
        .cpu_daddr_i(addr), .cpu_idx_fast_i(addr[13:5]), .cpu_idx_slow_i(9'd0), .cpu_idx_sel_i(1'b0),
        .cpu_data_i(wdata), .mask_i(mask),
        .cpu_req_wr(req_wr), .cpu_req_rd(req_rd),
        .cpu_data0_o(data0), .cpu_data1_o(data1), .cpu_data_sel_o(sel), .dcache_rdy_o(rdy), .dcache_data_vld_o(dvld), .d_exception(exc), .hit_o(hit),
        .invalidate_i(inval), .flush_i(1'b0), .writeback_i(1'b0),
        .clean_all_i(clean_all), .clean_done_o(clean_done),
        .mem_addr(mem_addr),
        .rm_rdy(rm_rdy), .rm_data(rm_data), .rm_success(1'b1), .rm_complete(rm_complete), .rm_vld(rm_vld),
        .wm_rdy(wm_rdy), .wm_data(wm_data), .wm_vld(wm_vld), .wm_success(1'b1), .wm_complete(wm_complete)
    );

    // 4 tags x 4 sets = 16 lines
    function [31:0] line_addr(input [1:0] t, input [1:0] s);
        reg [8:0] idx;
        begin
            idx = (s == 2'd3) ? 9'd511 : {7'd0, s};
            line_addr = {14'd0, 2'b01, t, idx, 5'd0};
        end
    endfunction
    function [3:0] line_of(input [31:0] a);
        reg [1:0] t, s;
        begin
            t = a[15:14];
            s = (a[13:5] == 9'd511) ? 2'd3 : a[6:5];
            line_of = {t, s};
        end
    endfunction

    reg [255:0] mem [0:15];
    reg [31:0] refm [0:127];
    integer i, j, errors, n_ops, n_rd, n_wr, n_miss, n_clean, n_inv, seed;

    // ---------------- memory model ----------------
    reg r_busy, w_busy;
    reg [3:0] r_line, w_line;
    reg [255:0] w_buf;
    integer r_cnt, w_cnt;
    always @(posedge clk) begin
        rm_complete <= 0;
        wm_complete <= 0;
        rm_rdy <= !r_busy && ($random(seed) & 1);
        wm_rdy <= !w_busy && ($random(seed) & 1);
        if (rm_vld && rm_rdy && !r_busy) begin
            r_busy <= 1; rm_rdy <= 0;
            r_line <= line_of(mem_addr);
            r_cnt <= 1 + ($random(seed) & 7);
        end
        if (r_busy) begin
            if (r_cnt == 0) begin
                rm_complete <= 1;
                rm_data <= mem[r_line];
                r_busy <= 0;
            end else r_cnt <= r_cnt - 1;
        end
        if (wm_vld && wm_rdy && !w_busy) begin
            w_busy <= 1; wm_rdy <= 0;
            w_line <= line_of(mem_addr);
            w_buf <= wm_data;
            w_cnt <= 1 + ($random(seed) & 7);
        end
        if (w_busy) begin
            if (w_cnt == 0) begin
                wm_complete <= 1;
                mem[w_line] <= w_buf;
                w_busy <= 0;
            end else w_cnt <= w_cnt - 1;
        end
    end

    task gap;
        integer g;
        begin
            g = $random(seed) & 3;
            repeat (g) @(posedge clk);
        end
    endtask

    task do_op(input is_wr, input [3:0] ln, input [2:0] w, input [3:0] m, input [31:0] d);
        reg [31:0] exp, cur;
        integer k, wi, cyc;
        begin
            // b2b: issue in the cycle the previous op's dvld is high (tighter
            // than MEM.v ever does, to exercise the BRAM same-address bypass)
            if (!b2b) @(negedge clk);
            addr = line_addr(ln[3:2], ln[1:0]) | {27'd0, w, 2'b00};
            wdata = d; mask = m;
            req_rd = !is_wr; req_wr = is_wr;
            @(negedge clk);
            req_rd = 0; req_wr = 0;
            cyc = 0;
            while (!dvld) begin @(negedge clk); cyc = cyc + 1; end
            if (cyc > 1) n_miss = n_miss + 1;
            wi = ln * 8 + w;
            if (is_wr) begin
                cur = refm[wi];
                for (k = 0; k < 4; k = k + 1) if (m[k]) cur[8*k +: 8] = d[8*k +: 8];
                refm[wi] = cur;
                n_wr = n_wr + 1;
            end else begin
                exp = refm[wi];
                if (rdata !== exp) begin
                    errors = errors + 1;
                    if (errors < 10) $display("ERROR rd line %0d word %0d: got %h exp %h (t=%0t)", ln, w, rdata, exp, $time);
                end
                n_rd = n_rd + 1;
            end
            n_ops = n_ops + 1;
        end
    endtask

    task do_clean;
        integer k;
        begin
            @(negedge clk);
            clean_all = 1;
            while (!clean_done) @(negedge clk);
            clean_all = 0;
            // the walk wrote back every dirty line: memory now matches
            for (k = 0; k < 128; k = k + 1)
                if (mem[k / 8][32 * (k % 8) +: 32] !== refm[k]) begin
                    errors = errors + 1;
                    if (errors < 10) $display("ERROR clean line %0d word %0d: mem %h ref %h", k / 8, k % 8, mem[k / 8][32 * (k % 8) +: 32], refm[k]);
                end
            n_clean = n_clean + 1;
        end
    endtask

    task do_inval(input [3:0] ln);
        integer k;
        begin
            // an "NPU" rewrites the line behind the cache (after a clean), then
            // the CPU invalidates it
            for (k = 0; k < 8; k = k + 1) begin
                mem[ln][32 * k +: 32] = $random(seed);
                refm[ln * 8 + k] = mem[ln][32 * k +: 32];
            end
            @(negedge clk);
            addr = line_addr(ln[3:2], ln[1:0]);
            inval = 1;
            @(negedge clk);
            inval = 0;
            while (!dvld) @(negedge clk);
            n_inv = n_inv + 1;
        end
    endtask

    reg b2b, b2b_off, prev_op;
    reg [3:0] ln;
    reg [2:0] w;
    reg [3:0] m;
    integer r, op;
    initial begin
        if (!$value$plusargs("seed=%d", seed)) seed = 1;
        b2b_off = $test$plusargs("nob2b");
        b2b = 0; prev_op = 0;
        errors = 0; n_ops = 0; n_rd = 0; n_wr = 0; n_miss = 0; n_clean = 0; n_inv = 0;
        r_busy = 0; w_busy = 0; rm_complete = 0; wm_complete = 0; rm_rdy = 0; wm_rdy = 0; rm_data = 0;
        addr = 0; wdata = 0; mask = 0; req_rd = 0; req_wr = 0; inval = 0; clean_all = 0;
        for (i = 0; i < 16; i = i + 1)
            for (j = 0; j < 8; j = j + 1) begin
                mem[i][32 * j +: 32] = $random(seed);
                refm[i * 8 + j] = mem[i][32 * j +: 32];
            end
        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (3) @(posedge clk);
        for (op = 0; op < 40000; op = op + 1) begin
            r = $random(seed) & 255;
            // bias toward one line so back-to-back hits on the same word are common
            ln = (r < 64) ? 4'd5 : ($random(seed) & 15);
            w = (r < 96) ? 3'd2 : ($random(seed) & 7);
            case ($random(seed) & 7)
                0: m = 4'b0001; 1: m = 4'b0010; 2: m = 4'b0100; 3: m = 4'b1000;
                4: m = 4'b0011; 5: m = 4'b1100; default: m = 4'b1111;
            endcase
            if (r >= 252) begin
                do_clean;
                if (r >= 254) do_inval($random(seed) & 15);
                prev_op = 0;
            end else begin
                b2b = ($random(seed) & 1) && !b2b_off && prev_op;
                do_op($random(seed) & 1, ln, w, m, $random(seed));
                prev_op = 1;
                if (($random(seed) & 1) && b2b_off) gap;
            end
        end
        do_clean;
        $display("ops=%0d rd=%0d wr=%0d miss=%0d clean=%0d inval=%0d errors=%0d", n_ops, n_rd, n_wr, n_miss, n_clean, n_inv, errors);
        if (errors == 0) $display("PASS"); else $display("FAIL");
        $finish;
    end
    initial begin
        #30000000;
        $display("TIMEOUT"); $finish;
    end
endmodule
