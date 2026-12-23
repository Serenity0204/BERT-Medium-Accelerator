// Write DMA. Takes finished output rows (up to COLS INT8 values at any byte
// address) and writes them to DDR with byte strobes, splitting a row at a 4 KB
// boundary. Several write bursts may wait for their B response at once.
// Rows wait in a two-entry queue; the burst engine starts the next row in the
// cycle its current row finishes, so W beats stream back to back.
module npu_writer #(
    parameter COLS = 24                 // longest row: 16, 20 or 24 bytes
) (
    input clk,
    input rst_n,
    input row_valid,
    input [31:0] row_addr,
    input [8*COLS-1:0] row_data,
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
    localparam NW = COLS / 4 + 1;       // most words a misaligned row covers
    reg state;
    reg [32*NW-1:0] data;
    reg [4*NW-1:0] strb;
    reg [2:0] nwords;
    reg [29:0] wa;
    reg [2:0] wi;
    reg [2:0] bend;
    reg aw_req;
    reg [2:0] aw_wi;   // first beat of the current burst
    reg [4:0] outstanding;

    // input queue: {vc, addr, data}
    reg [8*COLS+36:0] q [0:1];
    reg q_wp, q_rp;
    reg [1:0] q_n;
    assign row_ready = q_n != 2'd2;
    wire q_push = row_valid && row_ready;
    wire [8*COLS+36:0] head = q[q_rp];
    wire [8*COLS-1:0] h_data = head[8*COLS-1:0];
    wire [31:0] h_addr = head[8*COLS+31:8*COLS];
    wire [4:0] h_vc = head[8*COLS+36:8*COLS+32];

    wire [1:0] mis = h_addr[1:0];
    wire [5:0] total = {4'd0, mis} + {1'b0, h_vc} + 6'd3;
    wire [2:0] nw = total[4:2];
    wire [10:0] to_page = 11'd1024 - {1'b0, h_addr[11:2]};
    wire [2:0] first_len = {8'd0, nw} < to_page ? nw : to_page[2:0];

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
    // the current part's beats and address are out
    wire part_end = (!aw_req || aw_fire) && (wi == bend || (w_fire && wlast));
    wire row_end = state == S_BURST && part_end && bend == nwords;
    wire take = q_n != 2'd0 && (state == S_IDLE || row_end) && outstanding < 5'd16;

    assign idle = state == S_IDLE && outstanding == 0 && q_n == 2'd0;

    always @(posedge clk) if (q_push) q[q_wp] <= {row_vc, row_addr, row_data};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_wp <= 0;
            q_rp <= 0;
            q_n <= 0;
        end else begin
            if (q_push) q_wp <= ~q_wp;
            if (take) q_rp <= ~q_rp;
            q_n <= q_n + {1'b0, q_push} - {1'b0, take};
        end
    end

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
            if (state == S_BURST) begin
                if (aw_fire) aw_req <= 0;
                if (w_fire) wi <= wi + 3'd1;
                if (part_end) begin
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
            if (take) begin
                data <= {32'd0, h_data} << (8 * mis);
                strb <= (({{4*NW-1{1'b0}}, 1'b1} << h_vc) - 1'b1) << mis;
                nwords <= nw;
                wa <= h_addr[31:2];
                wi <= 0;
                aw_wi <= 0;
                bend <= first_len;
                aw_req <= 1;
                state <= S_BURST;
            end
        end
    end
endmodule
