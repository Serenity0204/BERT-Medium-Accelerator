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
    reg [31:0] regs [0:31];
    
    assign rd_data1_o = regs[rs1];
    assign rd_data2_o = regs[rs2];

    // The registers' own copy of the reset: the SoC reset's fan-out to the
    // whole file failed recovery timing (half a cycle, as the file writes on
    // negedge). Both stages clear at once; the release is taken on a posedge
    // (a full cycle from the SoC reset) and handed to the negedge stage next
    // to it, which drives the file with a full cycle to spare. The file
    // leaves reset 1.5 cycles after the CPU's other flops. Nothing has to
    // wait: it holds its reset values until then, and the first write is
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

    always @(negedge clk, posedge rf_rst) begin
        if(rf_rst) begin
            regs[0] <= 0; regs[1] <= 0; regs[2] <= sp_init; regs[3] <= 0;
            regs[4] <= 0; regs[5] <= 0; regs[6] <= 0; regs[7] <= 0;
            regs[8] <= 0; regs[9] <= 0; regs[10] <= 0; regs[11] <= 0;
            regs[12] <= 0; regs[13] <= 0; regs[14] <= 0; regs[15] <= 0;
            regs[16] <= 0; regs[17] <= 0; regs[18] <= 0; regs[19] <= 0;
            regs[20] <= 0; regs[21] <= 0; regs[22] <= 0; regs[23] <= 0;
            regs[24] <= 0; regs[25] <= 0; regs[26] <= 0; regs[27] <= 0;
            regs[28] <= 0; regs[29] <= 0; regs[30] <= 0; regs[31] <= 0;
        end
        else if(wr_en)
            regs[rd] <= (rd == 0) ? 0 : data_i;
    end

endmodule
