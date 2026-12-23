`timescale 1ns/1ps
// Lockstep test of dcache_pro against a reference copy of it (dcache_pro_ref,
// made by run_dcache_eq.sh from a git revision): the same random inputs into
// both, every output compared twice per cycle. The inputs alternate between a
// MEM.v-like protocol (one request at a time, address held until done, often
// back to back) and noise on every CPU input every cycle. A few tags and sets,
// so hits, dirty evictions and same-set accesses are frequent; random memory
// latency and error responses; fence.i walks; a few resets.
module tb;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 0;

    reg [31:0] addr = 0, wdata = 0;
    reg [8:0] idx_fast = 0, idx_slow = 0;
    reg idx_sel = 0;
    reg [3:0] mask = 0;
    reg req_rd = 0, req_wr = 0, inval = 0, flush = 0, wback = 0, clean_all = 0;
    reg rm_rdy = 0, wm_rdy = 0, rm_complete = 0, wm_complete = 0, rm_success = 1, wm_success = 1;
    reg [255:0] rm_data = 0;

`define OUTS(p) wire [31:0] p``rdata, p``data0, p``data1, p``maddr; \
    wire p``sel, p``rdy, p``dvld, p``hit, p``cdone, p``rmv, p``wmv; wire [1:0] p``exc; wire [255:0] p``wmd;
    `OUTS(a_)
    `OUTS(b_)
`define CONN(p) .clk(clk), .rst_n(rst_n), .cpu_daddr_i(addr), .cpu_idx_fast_i(idx_fast), \
    .cpu_idx_slow_i(idx_slow), .cpu_idx_sel_i(idx_sel), .cpu_data_i(wdata), .mask_i(mask), \
    .cpu_req_wr(req_wr), .cpu_req_rd(req_rd), .cpu_data0_o(p``data0), \
    .cpu_data1_o(p``data1), .cpu_data_sel_o(p``sel), .dcache_rdy_o(p``rdy), .dcache_data_vld_o(p``dvld), \
    .d_exception(p``exc), .hit_o(p``hit), .invalidate_i(inval), .flush_i(flush), .writeback_i(wback), \
    .clean_all_i(clean_all), .clean_done_o(p``cdone), .mem_addr(p``maddr), .rm_rdy(rm_rdy), \
    .rm_data(rm_data), .rm_success(rm_success), .rm_complete(rm_complete), .rm_vld(p``rmv), \
    .wm_rdy(wm_rdy), .wm_data(p``wmd), .wm_vld(p``wmv), .wm_success(wm_success), .wm_complete(wm_complete)
    assign a_rdata = a_sel ? a_data1 : a_data0;
    assign b_rdata = b_sel ? b_data1 : b_data0;
    // the fast path's words: at the request's own offset they make up data0/1
    wire [2:0] ofs_fast = addr[4:2];
    wire [31:0] raw0, raw1, byp_data, fast0, fast1;
    wire [3:0] byp0, byp1;
    genvar b;
    for (b = 0; b < 4; b = b + 1) begin : fast
        assign fast0[8*b +: 8] = byp0[b] ? byp_data[8*b +: 8] : raw0[8*b +: 8];
        assign fast1[8*b +: 8] = byp1[b] ? byp_data[8*b +: 8] : raw1[8*b +: 8];
    end
    dcache_pro_ref u_ref (`CONN(a_));
    dcache_pro     u_dut (`CONN(b_), .cpu_ofs_fast_i(ofs_fast), .cpu_raw0_o(raw0), .cpu_raw1_o(raw1),
        .cpu_byp0_o(byp0), .cpu_byp1_o(byp1), .cpu_byp_data_o(byp_data));

    reg [63:0] x;
    function [31:0] rnd(input [31:0] n);   // xorshift64*, 0 .. n-1
        reg [63:0] y;
        begin
            x = x ^ (x >> 12); x = x ^ (x << 25); x = x ^ (x >> 27);
            y = x * 64'h2545F4914F6CDD1D;
            rnd = y[63:32] % n;
        end
    endfunction

    integer errors = 0, cyc = 0, ncyc, seed;
    integer n_rd = 0, n_wr = 0, n_inv = 0, n_fl = 0, n_wb = 0, n_clean = 0, n_hit = 0, n_refill = 0,
            n_wback = 0, n_exc = 0, n_rst = 0, f_vld = 0, f_dty = 0, f_lru = 0;

    task check(input [63:0] when);
        if (a_rdata !== b_rdata || a_data0 !== b_data0 || a_data1 !== b_data1 || a_sel !== b_sel ||
            a_rdy !== b_rdy || a_dvld !== b_dvld || a_exc !== b_exc || a_hit !== b_hit ||
            a_cdone !== b_cdone || a_maddr !== b_maddr || a_rmv !== b_rmv || a_wmv !== b_wmv ||
            a_wmd !== b_wmd || (b_rdy && (fast0 !== b_data0 || fast1 !== b_data1))) begin
            errors = errors + 1;
            if (errors <= 5)
                $display("ERROR cyc=%0d/%0d hit %b/%b vld %b/%b rdata %h/%h maddr %h/%h rm %b/%b wm %b/%b",
                         cyc, when, a_hit, b_hit, a_dvld, b_dvld, a_rdata, b_rdata, a_maddr, b_maddr,
                         a_rmv, b_rmv, a_wmv, b_wmv);
        end
    endtask

    // memory
    integer r_cnt = -1, w_cnt = -1, i;
    // Refill lines are built here: Verilator 5.020 may not re-evaluate the
    // logic fed by a wide vector that a task writes part by part.
    reg [255:0] line;
    task memory;
        begin
            rm_complete = 0; wm_complete = 0;
            if (!rst_n) begin r_cnt = -1; w_cnt = -1; end
            // handshake seen at the last posedge
            if (r_cnt == 0) begin
                rm_complete = 1; r_cnt = -1;
                rm_success = rnd(20) != 0;
                for (i = 0; i < 8; i = i + 1) line[32*i +: 32] = rnd(32'hFFFFFFFF);
                rm_data = line;   // one assignment: see line's declaration
            end else if (r_cnt > 0) r_cnt = r_cnt - 1;
            if (w_cnt == 0) begin
                wm_complete = 1; w_cnt = -1;
                wm_success = rnd(20) != 0;
            end else if (w_cnt > 0) w_cnt = w_cnt - 1;
            rm_rdy = r_cnt < 0 && rnd(3) != 0;
            wm_rdy = w_cnt < 0 && rnd(3) != 0;
        end
    endtask
    always @(posedge clk) if (rst_n) begin
        if (a_rmv && rm_rdy) begin r_cnt = rnd(4) == 0 ? rnd(30) : rnd(3); n_refill = n_refill + 1; end
        if (a_wmv && wm_rdy) begin w_cnt = rnd(4) == 0 ? rnd(30) : rnd(3); n_wback = n_wback + 1; end
    end

    function [8:0] pick_idx(input [31:0] dummy);
        case (rnd(16))
            0, 1: pick_idx = 9'd0;
            2: pick_idx = 9'd2;
            3: pick_idx = 9'd255;
            4: pick_idx = 9'd256;
            5: pick_idx = 9'd511;
            6, 7, 8: pick_idx = 9'd5;
            default: pick_idx = 9'd1;
        endcase
    endfunction
    function [17:0] pick_tag(input [31:0] dummy);
        case (rnd(4))
            0: pick_tag = 18'h00000;
            1: pick_tag = 18'h00001;
            2: pick_tag = 18'h3FFFF;
            default: pick_tag = 18'h18000;
        endcase
    endfunction

    task new_addr;
        reg [8:0] s;
        begin
            // often the same set, or the same line, as the last access
            s = rnd(3) == 0 ? addr[13:5] : pick_idx(0);
            addr = {rnd(4) == 0 ? addr[31:14] : pick_tag(0), s, rnd(3) == 0 ? addr[4:2] : 3'(rnd(8)), 2'b00};
            wdata = rnd(32'hFFFFFFFF);
            case (rnd(8))
                0: mask = 4'b0001; 1: mask = 4'b0010; 2: mask = 4'b0100; 3: mask = 4'b1000;
                4: mask = 4'b0011; 5: mask = 4'b1100; 6: mask = 4'(rnd(16)); default: mask = 4'b1111;
            endcase
        end
    endtask

    reg noise = 0, busy = 0;
    integer idle_cnt = 0, clean_hold = 0;
    task cpu;
        integer op;
        begin
            req_rd = 0; req_wr = 0; inval = 0; flush = 0; wback = 0;
            if (rnd(1500) == 0) noise = ~noise;
            // fence.i is a level held until clean_done_o
            if (clean_all && a_cdone) begin clean_all = 0; busy = 0; end
            if (!rst_n) begin busy = 0; clean_all = 0; end
            else if (noise) begin
                busy = 0;
                if (rnd(3) != 0) new_addr();
                op = rnd(100);
                if (op < 30) req_rd = 1;
                else if (op < 60) req_wr = 1;
                else if (op < 65) inval = 1;
                else if (op < 70) flush = 1;
                else if (op < 75) wback = 1;
                if (rnd(20) == 0) begin req_rd = 1'(rnd(2)); req_wr = 1'(rnd(2)); inval = 1'(rnd(2)); flush = 1'(rnd(2)); wback = 1'(rnd(2)); end
                if (rnd(3000) == 0) clean_all = 1;
            end else if (!clean_all) begin
                if (busy && (a_dvld || a_exc != 0)) busy = 0;
                idle_cnt = (busy && a_rdy) ? idle_cnt + 1 : 0;
                if (idle_cnt > 3) busy = 0;   // dropped by a reset or a mode change
                if (!busy && a_rdy && rnd(4) != 0) begin
                    new_addr();
                    op = rnd(1000);
                    busy = 1;
                    if (op < 450) begin req_rd = 1; n_rd = n_rd + 1; end
                    else if (op < 900) begin req_wr = 1; n_wr = n_wr + 1; end
                    else if (op < 935) begin inval = 1; n_inv = n_inv + 1; end
                    else if (op < 965) begin flush = 1; n_fl = n_fl + 1; end
                    else if (op < 997) begin wback = 1; n_wb = n_wb + 1; end
                    else clean_all = 1;
                end
            end
            idx_sel = 1'(rnd(2));
            idx_fast = idx_sel ? pick_idx(0) : addr[13:5];
            idx_slow = idx_sel ? addr[13:5] : pick_idx(0);
        end
    endtask

    initial begin
        if (!$value$plusargs("seed=%d", seed)) seed = 1;
        if (!$value$plusargs("cycles=%d", ncyc)) ncyc = 1000000;
        x = 64'h9E3779B97F4A7C15 * 64'(seed + 1);
`ifdef NETLIST
        repeat (20) @(negedge clk);   // past the netlist's 100 ns GSR
`else
        repeat (4) @(negedge clk);
`endif
        rst_n = 1;
        for (cyc = 0; cyc < ncyc; cyc = cyc + 1) begin
            @(negedge clk);
            if (rnd(100000) == 0) begin rst_n = 0; n_rst = n_rst + 1; end
            else if (rnd(2) == 0) rst_n = 1;
            memory();
            cpu();
            #2 check(0);
            if (b_hit) n_hit = n_hit + 1;
            if (b_exc != 0) n_exc = n_exc + 1;
            if (b_cdone) n_clean = n_clean + 1;
`ifndef NOCOV
            // cycles where the read set has a write still in flight
            if (u_dut.pw_same && u_dut.pw_vld != 0) f_vld = f_vld + 1;
            if (u_dut.pw_same && u_dut.pw_dty != 0) f_dty = f_dty + 1;
            if (u_dut.pw_same && u_dut.pw_lru) f_lru = f_lru + 1;
`endif
            @(posedge clk); #2 check(1);
        end
        $display("seed=%0d cycles=%0d rd=%0d wr=%0d inval=%0d flush=%0d wback=%0d (protocol phases) hit_cyc=%0d refills=%0d linewrites=%0d walks=%0d exc=%0d resets=%0d fwd_vld=%0d fwd_dty=%0d fwd_lru=%0d errors=%0d",
                 seed, ncyc, n_rd, n_wr, n_inv, n_fl, n_wb, n_hit, n_refill, n_wback, n_clean, n_exc, n_rst, f_vld, f_dty, f_lru, errors);
        if (errors == 0) $display("PASS"); else $display("FAIL");
        $finish;
    end
endmodule
