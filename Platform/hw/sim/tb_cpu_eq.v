`timescale 1ns/1ps
// Lockstep test of the whole CPU against a reference copy (CPU_ref, built by
// run_cpu_eq.sh from a git revision): the same random program and the same
// memory, AXI-Lite and NPU responses; every output compared twice per cycle,
// and every register write at the negedge it happens. The register file's read
// ports and the BTB's lookup outputs are compared along with the outputs. Resets
// come at random and at 1/4 (one cycle) and 1/2 of the run; after each, the
// program first reads every register.

// boot: jump to the program at 0x60000000
module BootROM (input wire clk, input wire [31:0] addr, output reg [31:0] dout);
    always @(posedge clk)
        dout <= addr[11:2] == 0 ? 32'h600002b7 :       // lui t0, 0x60000
                addr[11:2] == 1 ? 32'h00028067 :       // jr t0
                32'h00000013;
endmodule

module tb;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 1;

    reg ibus_rm_rdy = 0, ibus_rm_success = 1, ibus_rm_complete = 0;
    reg dbus_rm_rdy = 0, dbus_rm_success = 1, dbus_rm_complete = 0, dbus_wm_rdy = 0,
        dbus_wm_success = 1, dbus_wm_complete = 0;
    reg [255:0] ibus_rm_data = 0, dbus_rm_data = 0;
    reg [255:0] line;   // refill lines are built here and assigned at once (Verilator)
    reg awready = 0, wready = 0, bvalid = 0, arready = 0, rvalid = 0, npu_done = 0;
    reg [1:0] bresp = 0, rresp = 0;
    reg [31:0] rdata = 0, npu_out = 0;

`define OUTS(p) wire p``ireq, p``drv, p``dwv, p``awv, p``wv, p``bready, p``arv, p``rready, p``ns; \
    wire [31:0] p``iaddr, p``daddr, p``awaddr, p``wdata, p``araddr, p``rs1, p``rs2, p``f7; \
    wire [255:0] p``dwd; wire [3:0] p``wstrb, p``f3;
    `OUTS(a_)
    `OUTS(b_)
`define CONN(p) .clk(clk), .rst_n(rst_n), .ibus_rm_rdy(ibus_rm_rdy), .ibus_rm_success(ibus_rm_success), \
    .ibus_rm_complete(ibus_rm_complete), .ibus_rm_data(ibus_rm_data), .ibus_req_rm(p``ireq), \
    .ibus_rm_addr(p``iaddr), .dbus_rm_addr(p``daddr), .dbus_rm_rdy(dbus_rm_rdy), \
    .dbus_rm_data(dbus_rm_data), .dbus_rm_success(dbus_rm_success), .dbus_rm_complete(dbus_rm_complete), \
    .dbus_rm_vld(p``drv), .dbus_wm_rdy(dbus_wm_rdy), .dbus_wm_data(p``dwd), .dbus_wm_vld(p``dwv), \
    .dbus_wm_success(dbus_wm_success), .dbus_wm_complete(dbus_wm_complete), \
    .m_axi_lite_awvalid(p``awv), .m_axi_lite_awready(awready), .m_axi_lite_awaddr(p``awaddr), \
    .m_axi_lite_wvalid(p``wv), .m_axi_lite_wready(wready), .m_axi_lite_wdata(p``wdata), \
    .m_axi_lite_wstrb(p``wstrb), .m_axi_lite_bvalid(bvalid), .m_axi_lite_bready(p``bready), \
    .m_axi_lite_bresp(bresp), .m_axi_lite_arvalid(p``arv), .m_axi_lite_arready(arready), \
    .m_axi_lite_araddr(p``araddr), .m_axi_lite_rvalid(rvalid), .m_axi_lite_rready(p``rready), \
    .m_axi_lite_rdata(rdata), .m_axi_lite_rresp(rresp), .npu_rs1(p``rs1), .npu_rs2(p``rs2), \
    .npu_out(npu_out), .npu_start(p``ns), .npu_done(npu_done), .npu_funct3(p``f3), .npu_funct7(p``f7)
    CPU_ref u_ref (`CONN(a_));
    CPU     u_dut (`CONN(b_));

    reg [63:0] x;
    function [31:0] rnd(input [31:0] n);
        reg [63:0] y;
        begin
            x = x ^ (x >> 12); x = x ^ (x << 25); x = x ^ (x >> 27);
            y = x * 64'h2545F4914F6CDD1D;
            rnd = y[63:32] % n;
        end
    endfunction

    reg [31:0] imem [0:16383];
    reg [31:0] dmem [0:16383];                  // 64 KB at 0x60100000
    integer errors = 0, cyc = 0, ncyc, seed, i;
    integer n_wr = 0, n_redirect = 0, n_load = 0, n_store = 0, n_mul = 0, n_div = 0, n_imiss = 0,
            n_dmiss = 0, n_wback = 0, n_mmio = 0, n_npu = 0, n_fencei = 0, n_full = 0, n_rst = 0,
            n_ras = 0, n_fwd_wb = 0, n_rst_rd = 0, n_btb_hit = 0, n_btb_up = 0;
    reg [1023:0] hexfile;

    task fail(input [255:0] what);
        begin
            errors = errors + 1;
            if (errors <= 5) $display("ERROR %0s cyc=%0d pc=%h", what, cyc, u_ref.u_Backend.EX_pc_out);
        end
    endtask
    task check;
        if (a_ireq !== b_ireq || a_iaddr !== b_iaddr || a_daddr !== b_daddr || a_drv !== b_drv ||
            a_dwv !== b_dwv || a_dwd !== b_dwd || a_awv !== b_awv || a_awaddr !== b_awaddr ||
            a_wv !== b_wv || a_wdata !== b_wdata || a_wstrb !== b_wstrb || a_bready !== b_bready ||
            a_arv !== b_arv || a_araddr !== b_araddr || a_rready !== b_rready || a_rs1 !== b_rs1 ||
            a_rs2 !== b_rs2 || a_ns !== b_ns || a_f3 !== b_f3 || a_f7 !== b_f7) fail("output");
    endtask
    task check_int;      // register read ports and BTB lookup
        begin
            if (u_ref.u_Backend.m_Register.rd_data1_o !== u_dut.u_Backend.m_Register.rd_data1_o ||
                u_ref.u_Backend.m_Register.rd_data2_o !== u_dut.u_Backend.m_Register.rd_data2_o) fail("regread");
            if (u_ref.u_Frontend.m_btb.lookup_hit_o !== u_dut.u_Frontend.m_btb.lookup_hit_o ||
                u_ref.u_Frontend.m_btb.lookup_predict_taken_o !== u_dut.u_Frontend.m_btb.lookup_predict_taken_o ||
                u_ref.u_Frontend.m_btb.lookup_is_jump_o !== u_dut.u_Frontend.m_btb.lookup_is_jump_o ||
                u_ref.u_Frontend.m_btb.lookup_target_o !== u_dut.u_Frontend.m_btb.lookup_target_o) fail("btb");
        end
    endtask

    // what Register.v reads for register i, from its RAM word
    function [31:0] dut_reg(input [31:0] ram, input integer i);
        dut_reg = u_dut.u_Backend.m_Register.vld[i] ? ram : i == 2 ? 32'd65536 : 32'd0;
    endfunction
    // the reference's register i: its flip-flop array, or (REF_RAM) its RAMs
    function [31:0] ref_reg(input integer i);
`ifdef REF_RAM
        ref_reg = u_ref.u_Backend.m_Register.vld[i] ? u_ref.u_Backend.m_Register.regs1[i] :
                  i == 2 ? 32'd65536 : 32'd0;
`else
        ref_reg = u_ref.u_Backend.m_Register.regs[i];
`endif
    endfunction

    // register writes, as the register file takes them
    always @(negedge clk) if (rst_n) begin
        if (u_ref.u_Backend.m_Register.wr_en !== u_dut.u_Backend.m_Register.wr_en ||
            (u_ref.u_Backend.m_Register.wr_en &&
             (u_ref.u_Backend.m_Register.rd !== u_dut.u_Backend.m_Register.rd ||
              u_ref.u_Backend.m_Register.data_i !== u_dut.u_Backend.m_Register.data_i))) fail("regwrite");
        if (u_ref.u_Backend.m_Register.wr_en) n_wr = n_wr + 1;
    end

    // memory side: the handshakes are taken at the posedge, answers driven at
    // the negedge
    integer ic = -1, rc = -1, wc = -1, nc = -1, arc = -1, bc = -1;
    reg [31:0] iad, rad, wad, arad, awad;
    reg [255:0] wbuf;
    reg got_aw = 0, got_w = 0;
    always @(posedge clk) if (rst_n) begin
        if (a_ireq && ibus_rm_rdy) begin ic = rnd(8); iad = a_iaddr; n_imiss = n_imiss + 1; end
        if (a_drv && dbus_rm_rdy) begin rc = rnd(4) == 0 ? rnd(30) : rnd(4); rad = a_daddr; n_dmiss = n_dmiss + 1; end
        if (a_dwv && dbus_wm_rdy) begin wc = rnd(4) == 0 ? rnd(30) : rnd(4); wad = a_daddr; wbuf = a_dwd; n_wback = n_wback + 1; end
        if (a_awv && awready) begin got_aw = 1; awad = a_awaddr; end
        if (a_wv && wready) got_w = 1;
        if (got_aw && got_w) begin bc = rnd(6); got_aw = 0; got_w = 0; n_mmio = n_mmio + 1; end
        if (a_arv && arready) begin arc = rnd(6); arad = a_araddr; n_mmio = n_mmio + 1; end
        if (a_ns) begin nc = rnd(20); npu_out <= a_rs1 ^ {a_rs2[15:0], a_rs2[31:16]} ^ {25'd0, a_f7[6:0]}; n_npu = n_npu + 1; end
        if (bvalid && a_bready) bvalid <= 0;
        if (rvalid && a_rready) rvalid <= 0;
    end

    task memory;
        begin
            ibus_rm_complete = 0; dbus_rm_complete = 0; dbus_wm_complete = 0; npu_done = 0;
            if (!rst_n) begin
                ic = -1; rc = -1; wc = -1; nc = -1; arc = -1; bc = -1; got_aw = 0; got_w = 0;
                bvalid = 0; rvalid = 0;
            end
            if (ic == 0) begin
                ibus_rm_complete = 1;
                for (i = 0; i < 8; i = i + 1) line[32*i +: 32] = imem[{iad[15:5], 3'(i)}];
                ibus_rm_data = line;
            end
            if (rc == 0) begin
                dbus_rm_complete = 1;
                for (i = 0; i < 8; i = i + 1) line[32*i +: 32] = dmem[{rad[15:5], 3'(i)}];
                dbus_rm_data = line;
            end
            if (wc == 0) begin
                dbus_wm_complete = 1;
                for (i = 0; i < 8; i = i + 1) dmem[{wad[15:5], 3'(i)}] = wbuf[32*i +: 32];
            end
            if (nc == 0) npu_done = 1;
            if (bc == 0) bvalid = 1;
            if (arc == 0) begin rvalid = 1; rdata = arad * 32'h9E3779B1 + cyc; end
            if (ic >= 0) ic = ic - 1;
            if (rc >= 0) rc = rc - 1;
            if (wc >= 0) wc = wc - 1;
            if (nc >= 0) nc = nc - 1;
            if (bc >= 0) bc = bc - 1;
            if (arc >= 0) arc = arc - 1;
            ibus_rm_rdy = ic < 0 && rnd(3) != 0;
            dbus_rm_rdy = rc < 0 && rnd(3) != 0;
            dbus_wm_rdy = wc < 0 && rnd(3) != 0;
            awready = rnd(2) != 0; wready = rnd(2) != 0; arready = rnd(2) != 0;
        end
    endtask

    initial begin
        if (!$value$plusargs("seed=%d", seed)) seed = 1;
        if (!$value$plusargs("cycles=%d", ncyc)) ncyc = 1000000;
        if (!$value$plusargs("hex=%s", hexfile)) hexfile = "prog.hex";
        x = 64'h9E3779B97F4A7C15 * 64'(seed + 1);
        for (i = 0; i < 16384; i = i + 1) begin imem[i] = 32'h13; dmem[i] = rnd(32'hFFFFFFFF); end
        $readmemh(hexfile, imem);
        #1 rst_n = 0;
        repeat (4) @(negedge clk);
        @(posedge clk) rst_n <= 1;
        for (cyc = 0; cyc < ncyc; cyc = cyc + 1) begin
            @(negedge clk);
            memory();
            #2 check(); check_int();
            @(posedge clk);
            // the SoC reset changes on a posedge
            if (rnd(200000) == 0 || cyc == ncyc / 4 || cyc == ncyc / 2) begin
                rst_n <= 0; n_rst = n_rst + 1;
            end else if (cyc == ncyc / 4 + 1 || rnd(4) == 0) rst_n <= 1;
            #2 check(); check_int();
            // the program's first instructions after a reset: add x0, rs1, rs2
            if (rst_n && u_dut.u_Backend.ID_pc_valid_out && u_dut.u_Backend.ID_pc_out >= 32'h60000000 &&
                u_dut.u_Backend.ID_pc_out < 32'h60000040) n_rst_rd = n_rst_rd + 1;
            if (u_dut.u_Frontend.m_btb.lookup_hit_o) n_btb_hit = n_btb_hit + 1;
            if (u_dut.u_Frontend.m_btb.u_en) n_btb_up = n_btb_up + 1;
            if (u_dut.cpu_redirect_valid) n_redirect = n_redirect + 1;
            if (u_dut.u_Backend.mem_req && u_dut.u_Backend.EX_mem_rd_en_out) n_load = n_load + 1;
            if (u_dut.u_Backend.mem_req && u_dut.u_Backend.EX_mem_wr_en_out) n_store = n_store + 1;
            if (u_dut.u_Backend.MUL_DIV_start) begin
                if (u_dut.u_Backend.EX_MUL_DIV_ctrl_out[2]) n_div = n_div + 1; else n_mul = n_mul + 1;
            end
            if (u_dut.u_Backend.fencei_flush) n_fencei = n_fencei + 1;
            if (u_dut.u_Backend.ras_predict_valid) n_ras = n_ras + 1;
            if (u_dut.u_Frontend.m_inst_buf.inst_is_full) n_full = n_full + 1;
            if (u_ref.u_Backend.m_EX.EX_fwd1_sel == 0) n_fwd_wb = n_fwd_wb + 1;
            if (cyc % 4096 == 0)
                for (i = 0; i < 32; i = i + 1)
                    if (ref_reg(i) !== dut_reg(u_dut.u_Backend.m_Register.regs1[i], i) ||
                        ref_reg(i) !== dut_reg(u_dut.u_Backend.m_Register.regs2[i], i))
                        fail("regfile");
        end
        $display("seed=%0d cycles=%0d regwrites=%0d redirects=%0d loads=%0d stores=%0d mul=%0d div=%0d imiss=%0d dmiss=%0d wback=%0d mmio=%0d npu=%0d fencei=%0d ras_pred=%0d wb_fwd_cyc=%0d iq_full_cyc=%0d resets=%0d rst_read_cyc=%0d btb_hit_cyc=%0d btb_updates=%0d errors=%0d",
                 seed, ncyc, n_wr, n_redirect, n_load, n_store, n_mul, n_div, n_imiss, n_dmiss, n_wback,
                 n_mmio, n_npu, n_fencei, n_ras, n_fwd_wb, n_full, n_rst, n_rst_rd, n_btb_hit, n_btb_up, errors);
        if (errors == 0 && n_wr > ncyc / 50) $display("PASS"); else $display("FAIL");
        $finish;
    end
endmodule
