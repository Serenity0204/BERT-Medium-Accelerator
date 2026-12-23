`timescale 1ns / 1ps
// NPU testbench: AXI memory model with random stalls, commands read from a file.
// cmds.hex holds {funct7, rs1, rs2} triples; funct7 = 0x40 is WAIT.
module tb_npu;
    parameter MEMW = 2097152;           // 8 MiB of words
    parameter [31:0] BASE = 32'h60000000;
    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    reg [31:0] rs1, rs2, f7;
    reg start = 0;
    reg [3:0] f3 = 4;
    wire [31:0] out;
    wire done;

    wire [31:0] awaddr, wdata, araddr;
    wire [7:0] awlen, arlen;
    wire awvalid, wlast, wvalid, bready, arvalid, rready;
    wire [3:0] wstrb;
    reg awready, wready, bvalid, arready, rvalid, rlast;
    reg [31:0] rdata;
    reg [1:0] bresp = 0, rresp = 0;

    NPU dut (
        .clk(clk), .rst_n(rst_n), .rs1_i(rs1), .rs2_i(rs2), .NPU_out(out), .NPU_start(start),
        .NPU_done(done), .funct3_i(f3), .funct7_i(f7),
        .M_AXI_AWADDR(awaddr), .M_AXI_AWLEN(awlen), .M_AXI_AWSIZE(), .M_AXI_AWBURST(),
        .M_AXI_AWLOCK(), .M_AXI_AWCACHE(), .M_AXI_AWPROT(), .M_AXI_AWQOS(), .M_AXI_AWUSER(),
        .M_AXI_AWVALID(awvalid), .M_AXI_AWREADY(awready),
        .M_AXI_WDATA(wdata), .M_AXI_WSTRB(wstrb), .M_AXI_WLAST(wlast), .M_AXI_WVALID(wvalid),
        .M_AXI_WREADY(wready), .M_AXI_BRESP(bresp), .M_AXI_BVALID(bvalid), .M_AXI_BREADY(bready),
        .M_AXI_ARADDR(araddr), .M_AXI_ARLEN(arlen), .M_AXI_ARSIZE(), .M_AXI_ARBURST(),
        .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(), .M_AXI_ARQOS(), .M_AXI_ARUSER(),
        .M_AXI_ARVALID(arvalid), .M_AXI_ARREADY(arready),
        .M_AXI_RID(4'd0), .M_AXI_RDATA(rdata), .M_AXI_RRESP(rresp), .M_AXI_RLAST(rlast),
        .M_AXI_RVALID(rvalid), .M_AXI_RREADY(rready)
    );

    reg [31:0] mem [0:MEMW-1];
    integer stall;    // 0..100: percent of cycles a channel stalls
    integer latency;

    // ---------------- read channel ----------------
    reg [31:0] arq_addr [0:63];
    reg [8:0] arq_len [0:63];
    integer arq_wr = 0, arq_rd = 0;
    integer rbeat = 0;
    integer rwait = 0;
    reg [31:0] cur_raddr;
    always @(posedge clk) begin
        arready <= ($urandom % 100) >= stall;
        if (arvalid && arready) begin
            if ((araddr[11:0] + (arlen + 1) * 4) > 4096) begin
                $display("ERROR: read burst crosses 4KB: %h len %d", araddr, arlen);
                $finish;
            end
            arq_addr[arq_wr % 64] = araddr;
            arq_len[arq_wr % 64] = arlen + 1;
            arq_wr = arq_wr + 1;
        end
        if (rvalid && rready) begin
            rbeat = rbeat + 1;
            if (rbeat == arq_len[arq_rd % 64]) begin
                rbeat = 0;
                arq_rd = arq_rd + 1;
                rwait = latency;
            end
        end
        if (rwait > 0) rwait = rwait - 1;
        if (arq_rd != arq_wr && rwait == 0 && (($urandom % 100) >= stall || (rvalid && !rready))) begin
            cur_raddr = arq_addr[arq_rd % 64] + rbeat * 4;
            rvalid <= 1;
            rdata <= mem[(cur_raddr - BASE) >> 2];
            rlast <= rbeat == arq_len[arq_rd % 64] - 1;
        end else begin
            rvalid <= 0;
            rlast <= 0;
        end
    end

    // ---------------- write channel ----------------
    reg [31:0] awq_addr [0:63];
    reg [8:0] awq_len [0:63];
    integer awq_wr = 0, awq_rd = 0, wbeat = 0, bpend = 0;
    reg [31:0] wa;
    integer i;
    always @(posedge clk) begin
        awready <= ($urandom % 100) >= stall;
        if (awvalid && awready) begin
            if ((awaddr[11:0] + (awlen + 1) * 4) > 4096) begin
                $display("ERROR: write burst crosses 4KB: %h len %d", awaddr, awlen);
                $finish;
            end
            awq_addr[awq_wr % 64] = awaddr;
            awq_len[awq_wr % 64] = awlen + 1;
            awq_wr = awq_wr + 1;
        end
        if (wvalid && wready) begin
            if (awq_rd == awq_wr) begin
                $display("ERROR: W beat before AW (model limitation)");
                $finish;
            end
            wa = awq_addr[awq_rd % 64] + wbeat * 4;
            for (i = 0; i < 4; i = i + 1)
                if (wstrb[i]) mem[(wa - BASE) >> 2][8*i +: 8] = wdata[8*i +: 8];
            if (wlast != (wbeat == awq_len[awq_rd % 64] - 1)) begin
                $display("ERROR: WLAST mismatch at beat %0d", wbeat);
                $finish;
            end
            wbeat = wbeat + 1;
            if (wbeat == awq_len[awq_rd % 64]) begin
                wbeat = 0;
                awq_rd = awq_rd + 1;
                bpend = bpend + 1;
            end
        end
        if (bvalid && bready) bpend = bpend - 1;
        bvalid <= bpend > 0 && (($urandom % 100) >= stall);
        wready <= awq_rd != awq_wr && (($urandom % 100) >= stall);
    end

    // ---------------- command driver ----------------
    reg [31:0] cmds [0:262143];
    integer pc, cycles, t0, ncmd, fout, statf, di;
    task issue(input [31:0] f, input [31:0] a, input [31:0] b);
        begin
            @(negedge clk);
            f7 = f; rs1 = a; rs2 = b; start = 1;
            @(negedge clk);
            start = 0;
            while (!done) @(negedge clk);
        end
    endtask

    initial begin
        if (!$value$plusargs("stall=%d", stall)) stall = 30;
        if (!$value$plusargs("latency=%d", latency)) latency = 10;
        $readmemh("mem.hex", mem);
        $readmemh("cmds.hex", cmds);
        statf = $fopen("status_out.txt", "w");
        awready = 0; wready = 0; bvalid = 0; arready = 0; rvalid = 0; rlast = 0;
        repeat (20) @(posedge clk);
        rst_n = 1;
        t0 = $time;
        pc = 0;
        while (cmds[pc] !== 32'hFFFFFFFF) begin
            issue(cmds[pc], cmds[pc + 1], cmds[pc + 2]);
            if (cmds[pc] == 32'h58) begin           // k-mask count
                $fdisplay(statf, "%08x", out);
            end
            if (cmds[pc] == 32'h40 && out != 0) begin
                $display("ERROR: NPU reported error flags %h", out);
            end
            pc = pc + 3;
        end
        cycles = ($time - t0) / 10;
        $display("DONE cycles=%0d", cycles);
        // Explicit dump: xsim's $writememh mis-writes an array this large.
        fout = $fopen("mem_out.hex", "w");
        for (di = 0; di < MEMW; di = di + 1) $fdisplay(fout, "%08x", mem[di]);
        $fclose(fout);
        $fclose(statf);
        $finish;
    end

    initial begin
        #400000000;
        $display("ERROR: timeout");
        $finish;
    end
endmodule
