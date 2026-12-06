`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2025/09/21 19:38:15
// Design Name: 
// Module Name: dcache_axiBus_bridge
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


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
    //output  [3:0] M_AXI_AWID,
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
    //input [3:0] M_AXI_BID,
    input [1:0] M_AXI_BRESP,
    //input [15:0] M_AXI_BUSER,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    //output  [3:0] M_AXI_ARID,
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
    assign M_AXI_WSTRB   = 4'b1111;
    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    localparam IDLE=0, READ=1, WRITE=2, GEMM=3, DONE=4;
    localparam [1:0] BANK_A=2'd0;
    reg [2:0] state;
    reg [1:0] bank;
    wire command = state == IDLE && NPU_start && funct3_i[2:0] == 3'd4;
    wire read_command = command && funct7_i[6:0] == 7'd0;
    wire write_command = command && funct7_i[6:0] == 7'd1;
    wire gemm_command = command && funct7_i[6:0] == 7'd2;

    // DMA uses rs1 for the DDR address and rs2 for {bank, word offset, word count}.
    wire [1:0] requested_bank = rs2_i[31:30];
    wire [13:0] offset = rs2_i[29:16];
    wire [15:0] count = rs2_i[15:0];
    wire [16:0] end_word = {3'd0, offset} + {1'b0, count};
    wire [32:0] end_addr = {1'b0, rs1_i} + {15'd0, count, 2'b00};
    wire dma_valid = requested_bank != 3 && rs1_i[1:0] == 0 && count != 0 &&
                     end_word <= (requested_bank == BANK_A ? 17'd1024 : 17'd512) &&
                     end_addr <= 33'h100000000;

    wire [7:0] rows = rs1_i[7:0];
    wire [7:0] cols = rs1_i[15:8];
    wire [7:0] depth = rs1_i[23:16];
    wire gemm_valid = rows != 0 && rows <= 8'd32 && cols != 0 && cols <= 8'd16 &&
                      depth != 0 && depth <= 8'd128 && rs1_i[31:24] == 0;

    wire read_done, write_done, gemm_done, read_error, write_error;
    wire dma_we, dma_re, ab_re, c_we;
    wire [9:0] dma_windex, dma_rindex;
    wire [15:0] a_index, b_index, c_index;
    wire [31:0] a_word, b_word;
    wire [127:0] c_word;

    axi_burst_read read_engine (
        .clk(clk), .rst_n(rst_n), .start(read_command && dma_valid),
        .address(rs1_i), .offset(offset[9:0]), .count(count[10:0]),
        .done(read_done), .error(read_error), .scratch_we(dma_we), .scratch_index(dma_windex),
        .araddr(M_AXI_ARADDR), .arlen(M_AXI_ARLEN), .arvalid(M_AXI_ARVALID),
        .arready(M_AXI_ARREADY), .rresp(M_AXI_RRESP), .rlast(M_AXI_RLAST),
        .rvalid(M_AXI_RVALID), .rready(M_AXI_RREADY)
    );

    axi_burst_write write_engine (
        .clk(clk), .rst_n(rst_n), .start(write_command && dma_valid),
        .address(rs1_i), .offset(offset[9:0]), .count(count[10:0]),
        .done(write_done), .error(write_error), .scratch_re(dma_re), .scratch_index(dma_rindex),
        .awaddr(M_AXI_AWADDR), .awlen(M_AXI_AWLEN), .awvalid(M_AXI_AWVALID),
        .awready(M_AXI_AWREADY), .wvalid(M_AXI_WVALID), .wready(M_AXI_WREADY),
        .wlast(M_AXI_WLAST), .bresp(M_AXI_BRESP), .bvalid(M_AXI_BVALID), .bready(M_AXI_BREADY)
    );

    TPU compute_engine (
        .clk(clk), .rst_n(rst_n), .start(gemm_command && gemm_valid),
        .rows(rows[5:0]), .cols(cols[4:0]), .depth(depth), .done(gemm_done),
        .ab_re(ab_re), .a_index(a_index), .b_index(b_index), .a_word(a_word), .b_word(b_word),
        .c_we(c_we), .c_index(c_index), .c_word(c_word)
    );

    npu_bram scratchpad (
        .clk(clk), .bank(bank),
        .dma_we(dma_we), .dma_windex(dma_windex), .dma_wdata(M_AXI_RDATA),
        .dma_re(dma_re), .dma_rindex(dma_rindex), .dma_rdata(M_AXI_WDATA),
        .ab_re(ab_re), .a_index(a_index), .b_index(b_index), .a_word(a_word), .b_word(b_word),
        .c_we(c_we), .c_index(c_index), .c_word(c_word)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            bank <= 0;
            NPU_out <= 0;
            NPU_done <= 0;
        end else begin
            NPU_done <= 0;
            case (state)
                IDLE: if (NPU_start) begin
                    if (read_command && dma_valid) begin
                        bank <= requested_bank;
                        state <= READ;
                    end else if (write_command && dma_valid) begin
                        bank <= requested_bank;
                        state <= WRITE;
                    end else if (gemm_command && gemm_valid) begin
                        state <= GEMM;
                    end else begin
                        if (funct3_i[2:0] == 0) NPU_out <= rs1_i + rs2_i + funct7_i;
                        else if (command) NPU_out <= 32'd1;
                        state <= DONE;
                    end
                end
                READ: if (read_done) begin
                    NPU_out <= read_error ? 32'd2 : 32'd0;
                    state <= DONE;
                end
                WRITE: if (write_done) begin
                    NPU_out <= write_error ? 32'd2 : 32'd0;
                    state <= DONE;
                end
                GEMM: if (gemm_done) begin
                    NPU_out <= 0;
                    state <= DONE;
                end
                DONE: begin
                    NPU_done <= 1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
