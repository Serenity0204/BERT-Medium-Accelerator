// Write DMA. Takes finished output rows (up to 16 INT8 values at any byte
// address) and writes them to DDR with byte strobes, splitting a row at a 4 KB
// boundary. Several write bursts may wait for their B response at once.
module npu_writer (
    input clk,
    input rst_n,
    input row_valid,
    input [31:0] row_addr,
    input [127:0] row_data,
    input [4:0] row_vc,
    output row_ready,

    output [31:0] awaddr,
    output [7:0] awlen,
    output awvalid,
    input awready,
    output [31:0] wdata,
    output [3:0] wstrb,
    output wlast,
    output wvalid,
    input wready,
    input [1:0] bresp,
    input bvalid,
    output bready,

    output idle,
    output reg err_pulse
);
    localparam S_IDLE = 1'b0, S_BURST = 1'b1;
    reg state;
    reg [159:0] data;
    reg [19:0] strb;
    reg [2:0] nwords;
    reg [29:0] wa;
    reg [2:0] wi;
    reg [2:0] bend;
    reg aw_req;
    reg [2:0] aw_wi;   // first beat of the current burst
    reg [4:0] outstanding;

    wire [1:0] mis = row_addr[1:0];
    wire [5:0] total = {4'd0, mis} + {1'b0, row_vc} + 6'd3;
    wire [2:0] nw = total[4:2];
    wire [10:0] to_page = 11'd1024 - {1'b0, row_addr[11:2]};
    wire [2:0] first_len = {8'd0, nw} < to_page ? nw : to_page[2:0];

    assign row_ready = state == S_IDLE && outstanding < 5'd12;
    wire take = row_valid && row_ready;

    assign awvalid = aw_req;
    assign awaddr = {wa, 2'b00};
    assign awlen = {5'd0, bend - aw_wi} - 8'd1;
    assign wvalid = state == S_BURST && wi != bend;
    assign wdata = data[32*wi +: 32];
    assign wstrb = strb[4*wi +: 4];
    assign wlast = wi == bend - 3'd1;
    assign bready = 1'b1;
    wire aw_fire = aw_req && awready;
    wire w_fire = wvalid && wready;

    assign idle = state == S_IDLE && outstanding == 0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            aw_req <= 0;
            outstanding <= 0;
            err_pulse <= 0;
            wi <= 0;
            bend <= 0;
        end else begin
            err_pulse <= bvalid && bresp != 2'b00;
            outstanding <= outstanding + {4'd0, aw_fire} - {4'd0, bvalid};
            case (state)
                S_IDLE: if (take) begin
                    data <= {32'd0, row_data} << (8 * mis);
                    strb <= ((20'd1 << row_vc) - 20'd1) << mis;
                    nwords <= nw;
                    wa <= row_addr[31:2];
                    wi <= 0;
                    aw_wi <= 0;
                    bend <= first_len;
                    aw_req <= 1;
                    state <= S_BURST;
                end
                S_BURST: begin
                    if (aw_fire) aw_req <= 0;
                    if (w_fire) wi <= wi + 3'd1;
                    if ((!aw_req || aw_fire) && (wi == bend || (w_fire && wlast))) begin
                        if (bend == nwords) begin
                            state <= S_IDLE;
                        end else begin
                            wa <= wa + {27'd0, bend - aw_wi};
                            aw_wi <= bend;
                            bend <= nwords;
                            aw_req <= 1;
                        end
                    end
                end
            endcase
        end
    end
endmodule
