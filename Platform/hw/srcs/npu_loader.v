// Read DMA. Streams matrix rows from DDR and scatters their bytes into the
// on-chip operand buffers in the order the MAC array consumes them.
//
// Every buffer is split into four sub-banks by k mod 4, so the four bytes of
// one AXI beat always land in four different sub-banks. Rows may start at any
// byte address: each byte is placed by its own k.
//
//   mode 0, X rows : byte k of row r -> X bank k%4, word grp(r)+k/4, lane r%8
//   mode 1, W rows : byte k of row r -> W bank k%4, word k/4,        lane r
//   mode 2, W k-major: row k holds 16 bytes for lanes 0..15 -> bank k%4, word k/4
//
// A W load may also fetch 16 INT32 bias words. Several bursts can be in flight;
// a descriptor FIFO tells the R side what each returning beat belongs to.
module npu_loader (
    input clk,
    input rst_n,
    input start,
    input [1:0] mode,
    input wbuf,
    input [31:0] base,
    input [11:0] rows,
    input [15:0] stride,
    input [11:0] rowlen,
    input [31:0] bias_addr,
    input [9:0] k4,
    output busy,
    output reg err_pulse,

    output [31:0] araddr,
    output [7:0] arlen,
    output arvalid,
    input arready,
    input [31:0] rdata,
    input [1:0] rresp,
    input rlast,
    input rvalid,
    output rready,

    output reg [31:0] x_we,
    output reg [47:0] x_addr,
    output reg [255:0] x_data,
    output reg w_sel,
    output reg [63:0] w_we,
    output reg [35:0] w_addr,
    output reg [511:0] w_data,
    output reg bias_we,
    output reg bias_sel,
    output reg [3:0] bias_idx,
    output reg [31:0] bias_data,
    output reg bias_clear,
    output reg clear_sel
);
    localparam PH_ROWS = 2'd0, PH_BIAS = 2'd1, PH_DONE = 2'd2;
    localparam FD = 8;

    reg active;
    reg [1:0] m_mode;
    reg m_buf;
    reg [11:0] m_rows;
    reg [15:0] m_stride;
    reg [11:0] m_len;
    reg [31:0] m_bias;
    reg [9:0] m_k4;

    // ---------------- AR side ----------------
    reg [1:0] phase;
    reg [11:0] ar_row;
    reg [31:0] ar_row_addr;
    reg [10:0] ar_word;
    reg [11:0] ar_grp;
    reg arvalid_r;
    reg [31:0] araddr_r;
    reg [8:0] arlen_r;           // beats (1..256)

    wire [11:0] cur_len = phase == PH_BIAS ? 12'd64 : m_len;
    wire [1:0] cur_mis = ar_row_addr[1:0];
    wire [12:0] row_bytes = {11'd0, cur_mis} + {1'b0, cur_len} + 13'd3;
    wire [10:0] row_words = row_bytes[12:2];
    wire [29:0] cur_wa = ar_row_addr[31:2] + {19'd0, ar_word};
    wire [10:0] remaining = row_words - ar_word;
    wire [10:0] to_page = 11'd1024 - {1'b0, cur_wa[9:0]};
    wire [10:0] len_a = remaining < 11'd256 ? remaining : 11'd256;
    wire [10:0] burst = len_a < to_page ? len_a : to_page;
    wire row_last_burst = ar_word + burst == row_words;

    // Descriptor FIFO: {is_bias, row[11:0], word0[10:0], len[8:0], mis[1:0], grp[11:0]} = 47 bits
    reg [46:0] fifo [0:FD-1];
    reg [2:0] wr_ptr, rd_ptr;
    reg [3:0] count;
    wire push = arvalid_r && arready;
    wire [46:0] head = fifo[rd_ptr];
    wire h_bias = head[46];
    wire [11:0] h_row = head[45:34];
    wire [10:0] h_word0 = head[33:23];
    wire [8:0] h_len = head[22:14];
    wire [1:0] h_mis = head[13:12];
    wire [11:0] h_grp = head[11:0];

    reg [8:0] beat;
    assign rready = count != 0;
    wire beat_fire = rvalid && rready;
    wire pop = beat_fire && beat == h_len - 9'd1;

    assign arvalid = arvalid_r;
    assign araddr = araddr_r;
    assign arlen = arlen_r[7:0] - 8'd1;
    assign busy = active;

    reg [46:0] stage_full;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active <= 0;
            phase <= PH_DONE;
            arvalid_r <= 0;
            wr_ptr <= 0;
            rd_ptr <= 0;
            count <= 0;
            beat <= 0;
            bias_clear <= 0;
        end else begin
            bias_clear <= 0;
            if (start && !active) begin
                active <= 1;
                m_mode <= mode;
                m_buf <= wbuf;
                m_rows <= rows;
                m_stride <= stride;
                m_len <= rowlen;
                m_bias <= bias_addr;
                m_k4 <= k4;
                phase <= PH_ROWS;
                ar_row <= 0;
                ar_row_addr <= base;
                ar_word <= 0;
                ar_grp <= 0;
                if (mode != 2'd0 && bias_addr == 32'd0) bias_clear <= 1;
                clear_sel <= wbuf;
            end else if (active) begin
                // Stage the next burst.
                if (!arvalid_r && phase != PH_DONE && count < FD - 1) begin
                    arvalid_r <= 1;
                    araddr_r <= {cur_wa, 2'b00};
                    arlen_r <= burst[8:0];
                    stage_full <= {phase == PH_BIAS, ar_row, ar_word, burst[8:0], cur_mis, ar_grp};
                    if (row_last_burst) begin
                        ar_word <= 0;
                        if (phase == PH_BIAS || ar_row + 12'd1 == m_rows) begin
                            if (phase == PH_ROWS && m_mode != 2'd0 && m_bias != 32'd0) begin
                                phase <= PH_BIAS;
                                ar_row_addr <= m_bias;
                            end else begin
                                phase <= PH_DONE;
                            end
                        end else begin
                            ar_row <= ar_row + 12'd1;
                            ar_row_addr <= ar_row_addr + {16'd0, m_stride};
                            if (ar_row[2:0] == 3'd7) ar_grp <= ar_grp + {2'd0, m_k4};
                        end
                    end else begin
                        ar_word <= ar_word + burst;
                    end
                end
                if (push) arvalid_r <= 0;
                if (phase == PH_DONE && !arvalid_r && count == 0) active <= 0;
            end

            if (push) begin
                fifo[wr_ptr] <= stage_full;
                wr_ptr <= wr_ptr + 3'd1;
            end
            if (beat_fire) beat <= pop ? 9'd0 : beat + 9'd1;
            if (pop) rd_ptr <= rd_ptr + 3'd1;
            count <= count + {3'd0, push} - {3'd0, pop};
        end
    end

    // ---------------- R side: scatter ----------------
    wire [10:0] w_idx = h_word0 + {2'd0, beat};

    // Byte lane j of this beat holds row byte k = 4*w_idx + j - mis. Sub-bank b
    // takes the byte with k % 4 == b, which sits in lane (b + mis) % 4.
    // Unsigned arithmetic only: a signed form of this mapping simulated
    // correctly but synthesized differently.
    wire [1:0] lane_j [0:3];
    wire [12:0] lane_k [0:3];
    wire lane_ok [0:3];
    genvar gl;
    generate
        for (gl = 0; gl < 4; gl = gl + 1) begin : lanes
            wire [1:0] j = gl[1:0] + h_mis;
            wire [12:0] e = {w_idx, 2'b00} + {11'd0, j};
            assign lane_j[gl] = j;
            assign lane_k[gl] = e - {11'd0, h_mis};
            assign lane_ok[gl] = e >= {11'd0, h_mis} && lane_k[gl] < {1'b0, m_len};
        end
    endgenerate
    integer b;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_we <= 0;
            w_we <= 0;
            bias_we <= 0;
            err_pulse <= 0;
        end else begin
            x_we <= 0;
            w_we <= 0;
            bias_we <= 0;
            err_pulse <= beat_fire && rresp != 2'b00;
            w_sel <= m_buf;
            bias_sel <= m_buf;
            if (beat_fire) begin
                if (h_bias) begin
                    bias_we <= 1;
                    bias_idx <= w_idx[3:0];
                    bias_data <= rdata;
                end else if (m_mode == 2'd2) begin
                    for (b = 0; b < 4; b = b + 1) begin
                        w_we[16*b +: 16] <= (h_row[1:0] == b) ? (16'h000F << (4 * w_idx[1:0])) : 16'h0000;
                        w_addr[9*b +: 9] <= h_row[10:2];
                        w_data[128*b +: 128] <= {4{rdata}};
                    end
                end else begin
                    for (b = 0; b < 4; b = b + 1) begin
                        if (m_mode == 2'd0) begin
                            x_we[8*b +: 8] <= lane_ok[b] ? (8'd1 << h_row[2:0]) : 8'd0;
                            x_addr[12*b +: 12] <= h_grp + {1'b0, lane_k[b][12:2]};
                            x_data[64*b +: 64] <= {8{rdata[8*lane_j[b] +: 8]}};
                        end else begin
                            w_we[16*b +: 16] <= lane_ok[b] ? (16'd1 << h_row[3:0]) : 16'd0;
                            w_addr[9*b +: 9] <= lane_k[b][10:2];
                            w_data[128*b +: 128] <= {16{rdata[8*lane_j[b] +: 8]}};
                        end
                    end
                end
            end
        end
    end
endmodule
