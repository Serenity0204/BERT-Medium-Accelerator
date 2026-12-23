module Register #(parameter sp_init = 65536) (
    input clk,
    input rst_n,

    input [4:0] rs1,
    input [4:0] rs2,
    
    input wr_en,
    input [4:0] rd,
    input [31:0] data_i,
    
    output [31:0] rd_data1_o,
    output [31:0] rd_data2_o
);
    // Distributed RAM (two copies, one per read port), written on the falling
    // edge. A RAM has no reset: vld[i] says that register i has been written
    // since the last reset, and until then it reads as its reset value.
    (* ram_style = "distributed" *) reg [31:0] regs1 [0:31];
    (* ram_style = "distributed" *) reg [31:0] regs2 [0:31];
    reg [31:0] vld;

    // vld is read on half a cycle (negedge flops), so its 32:1 mux is two 16:1
    // halves and the half is picked in the same gate as the RAM word.
    (* keep = "true" *) wire vld1_lo = vld[{1'b0, rs1[3:0]}];
    (* keep = "true" *) wire vld1_hi = vld[{1'b1, rs1[3:0]}];
    (* keep = "true" *) wire vld2_lo = vld[{1'b0, rs2[3:0]}];
    (* keep = "true" *) wire vld2_hi = vld[{1'b1, rs2[3:0]}];
    assign rd_data1_o = (rs1[4] ? vld1_hi : vld1_lo) ? regs1[rs1] : (rs1 == 5'd2) ? sp_init : 32'd0;
    assign rd_data2_o = (rs2[4] ? vld2_hi : vld2_lo) ? regs2[rs2] : (rs2 == 5'd2) ? sp_init : 32'd0;

    // The file's own copy of the reset: the SoC reset's fan-out to the
    // whole file failed recovery timing (half a cycle, as the file writes on
    // negedge). Both stages clear at once; the release is taken on a posedge
    // (a full cycle from the SoC reset) and handed to the negedge stage next
    // to it, which drives the file with a full cycle to spare. The file
    // leaves reset 1.5 cycles after the CPU's other flops. Nothing has to
    // wait: it reads as its reset values until then, and the first write is
    // several cycles away.
    // rf_rst is active high, like the CLR/PRE pins, so no inverter sits on
    // the fan-out.
    reg rst_sync;
    reg rf_rst;
    always @(posedge clk, negedge rst_n) begin
        if(~rst_n) rst_sync <= 1'b0;
        else       rst_sync <= 1'b1;
    end
    always @(negedge clk, negedge rst_sync) begin
        if(~rst_sync) rf_rst <= 1'b1;
        else          rf_rst <= 1'b0;
    end

    // The RAM is written even while rf_rst is high: vld stays clear then, so
    // nothing reads that word before it is written again.
    wire [31:0] wr_data = (rd == 0) ? 32'd0 : data_i;
    always @(negedge clk) begin
        if(wr_en) begin
            regs1[rd] <= wr_data;
            regs2[rd] <= wr_data;
        end
    end

    always @(negedge clk, posedge rf_rst) begin
        if(rf_rst)     vld <= 32'd0;
        else if(wr_en) vld[rd] <= 1'b1;
    end

endmodule
