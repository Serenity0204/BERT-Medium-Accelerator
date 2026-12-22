`timescale 1ns/1ps
// Two unit checks behind tb_cpu_eq.v (run_cpu_units.sh):
//  1. IB_queue against its reference copy, filled to the top often (the CPU
//     test never fills the instruction buffer).
//  2. Backend_top.v's predecoded ID_is_mem_op against Control.v, for every
//     value of inst[31:20], [14:12], [6:0] (all that Control's memory decode
//     reads), with random other bits.
module tb;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 0, push = 0, pop = 0, flush = 0;
    reg [31:0] data = 0;
    wire [4:0] ca, cb;
    wire fa, fb, ea, eb;
    wire [31:0] qa, qb;
    IB_queue_ref a (.clk_i(clk), .rst_n(rst_n), .data_i(data), .push_i(push), .pop_i(pop), .flush_i(flush),
                    .count_o(ca), .is_full(fa), .is_empty(ea), .data_o(qa));
    IB_queue     b (.clk_i(clk), .rst_n(rst_n), .data_i(data), .push_i(push), .pop_i(pop), .flush_i(flush),
                    .count_o(cb), .is_full(fb), .is_empty(eb), .data_o(qb));

    reg [31:0] inst = 0;
    wire [2:0] if_f3 = inst[14:12];
    wire [31:0] inst_i = inst;
`include "predecode.vh"
    wire pre = if_is_load | if_is_store | if_is_cbo | if_is_fencei;
    wire mem_wr_en, mem_rd_en;
    wire [3:0] mem_ctrl;
    Control c (.inst(inst), .mem_wr_en_o(mem_wr_en), .mem_rd_en_o(mem_rd_en), .mem_ctrl_o(mem_ctrl));
    wire ref_op = mem_wr_en | mem_rd_en | (mem_ctrl[1:0] == 2'b11) | (mem_ctrl[2:1] == 2'b11);

    integer i, errors = 0, n_full = 0, n_fullpop = 0, n_fullpush = 0, n_mem = 0, mode = 0;
    initial begin
        repeat (3) @(negedge clk);
        rst_n = 1;
        for (i = 0; i < 2000000; i = i + 1) begin
            @(negedge clk);
            if ($urandom % 200 == 0) mode = $urandom % 3;
            rst_n = $urandom % 50000 != 0;
            push = ($urandom % 8) < (mode == 0 ? 7 : mode == 1 ? 2 : 5);
            pop = ($urandom % 8) < (mode == 0 ? 2 : mode == 1 ? 7 : 5);
            flush = $urandom % 300 == 0;
            data = $urandom;
            #2;
            if (ca !== cb || fa !== fb || ea !== eb || (!ea && qa !== qb)) errors = errors + 1;
            if (fa) n_full = n_full + 1;
            if (fa && pop) n_fullpop = n_fullpop + 1;
            if (fa && push) n_fullpush = n_fullpush + 1;
        end
        for (i = 0; i < (1 << 22); i = i + 1) begin
            inst = {i[21:10], 5'($urandom), i[9:7], 5'($urandom), i[6:0]};
            #1;
            if (pre !== ref_op) errors = errors + 1;
            if (ref_op) n_mem = n_mem + 1;
        end
        $display("queue cycles=2000000 full=%0d full&pop=%0d full&push=%0d; decode values=%0d mem_ops=%0d errors=%0d",
                 n_full, n_fullpop, n_fullpush, 1 << 22, n_mem, errors);
        if (errors == 0 && n_fullpop > 0) $display("PASS"); else $display("FAIL");
        $finish;
    end
endmodule
