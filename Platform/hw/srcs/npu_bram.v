module npu_bram (
    input clk,
    input [1:0] bank,
    input dma_we, input [9:0] dma_windex, input [31:0] dma_wdata,
    input dma_re, input [9:0] dma_rindex, output reg [31:0] dma_rdata,
    input ab_re, input [15:0] a_index, b_index,
    output [31:0] a_word, b_word,
    input c_we, input [15:0] c_index, input [127:0] c_word
);
    localparam BANK_A=0, BANK_B=1, BANK_C=2;
    wire read_a = dma_re && bank == BANK_A;
    wire read_b = dma_re && bank == BANK_B;
    wire read_c = dma_re && bank == BANK_C;
    wire [15:0] dma_waddr = {6'd0, dma_windex};
    wire [15:0] dma_raddr = {6'd0, dma_rindex};
    wire [31:0] c_lane [0:3];
    reg [1:0] read_lane;

    board_bram #(.DATA_WIDTH(32), .DEPTH(1024)) ram_a(
        clk, dma_we && bank == BANK_A, 1'b1, dma_waddr, dma_wdata,
        clk, read_a || ab_re, read_a ? dma_raddr : a_index, a_word
    );
    board_bram #(.DATA_WIDTH(32), .DEPTH(512)) ram_b(
        clk, dma_we && bank == BANK_B, 1'b1, dma_waddr, dma_wdata,
        clk, read_b || ab_re, read_b ? dma_raddr : b_index, b_word
    );

    // A C row holds four columns. DMA exposes the lanes as consecutive words.
    always @(posedge clk)
        if (read_c) read_lane <= dma_rindex[1:0];

    genvar lane;
    generate
        for (lane = 0; lane < 4; lane = lane + 1) begin : c_bank
            localparam [1:0] LANE = lane;
            wire dma_lane_we = dma_we && bank == BANK_C && dma_windex[1:0] == LANE;
            board_bram #(.DATA_WIDTH(32), .DEPTH(128)) ram_c(
                clk, c_we || dma_lane_we, 1'b1,
                c_we ? c_index : {8'd0, dma_windex[9:2]},
                c_we ? c_word[127-32*lane -: 32] : dma_wdata,
                clk, read_c, {8'd0, dma_rindex[9:2]}, c_lane[lane]
            );
        end
    endgenerate

    always @* begin
        case (bank)
            BANK_A: dma_rdata = a_word;
            BANK_B: dma_rdata = b_word;
            BANK_C: dma_rdata = c_lane[read_lane];
            default: dma_rdata = 0;
        endcase
    end
endmodule
