module TPU (
    input clk, rst_n, start,
    input [5:0] rows, input [4:0] cols, input [7:0] depth,
    output done,
    output ab_re,
    output [15:0] a_index, b_index,
    input [31:0] a_word, b_word,
    output c_we,
    output [15:0] c_index,
    output [127:0] c_word
);
    localparam IDLE=0, CLEAR=1, FEED=2, DRAIN=3, STORE=4, DONE=5;
    reg [2:0] state;
    reg [5:0] row_count, row_base;
    reg [4:0] col_count, col_base;
    reg [7:0] k_count, k;
    reg [15:0] a_base, b_base, c_base;
    reg [2:0] drain_cycles;
    reg [1:0] store_row;
    reg feed_valid;

    assign ab_re = state == FEED;
    assign a_index = a_base + {8'd0, k};
    assign b_index = b_base + {8'd0, k};
    wire [5:0] row = row_base + {4'd0, store_row};
    assign c_we = state == STORE && row < row_count;
    assign c_index = c_base + {10'd0, row};
    assign done = state == DONE;

    wire [31:0] a_skewed, b_skewed;
    wire [127:0] result [0:3];
    wire clear = state == CLEAR;
    skew_buffer skew_a(clk, clear, feed_valid ? a_word : 32'd0, a_skewed);
    skew_buffer skew_b(clk, clear, feed_valid ? b_word : 32'd0, b_skewed);

    systolic_array array (
        .clk(clk), .clear(clear), .a_word(a_skewed), .b_word(b_skewed),
        .rows({result[3], result[2], result[1], result[0]})
    );
    assign c_word = result[store_row];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            feed_valid <= 0;
        end else begin
            // The first valid word arrives after the synchronous BRAM read.
            feed_valid <= ab_re;
            case (state)
                IDLE: if (start) begin
                    row_count <= rows;
                    col_count <= cols;
                    k_count <= depth;
                    row_base <= 0;
                    col_base <= 0;
                    a_base <= 0;
                    b_base <= 0;
                    c_base <= 0;
                    state <= CLEAR;
                end
                CLEAR: begin
                    k <= 0;
                    state <= FEED;
                end
                FEED: begin
                    if (k == k_count - 8'd1) begin
                        drain_cycles <= 0;
                        state <= DRAIN;
                    end else k <= k + 8'd1;
                end
                DRAIN: begin
                    // One skew stage plus seven PE stages to reach row 3, column 3.
                    if (drain_cycles == 3'd7) begin
                        store_row <= 0;
                        state <= STORE;
                    end else drain_cycles <= drain_cycles + 3'd1;
                end
                STORE: begin
                    if (store_row != 3 && row != row_count - 6'd1)
                        store_row <= store_row + 2'd1;
                    else if (col_base + 5'd4 < col_count) begin
                        col_base <= col_base + 5'd4;
                        b_base <= b_base + {8'd0, k_count};
                        c_base <= c_base + {10'd0, row_count};
                        state <= CLEAR;
                    end else if (row_base + 6'd4 < row_count) begin
                        row_base <= row_base + 6'd4;
                        a_base <= a_base + {8'd0, k_count};
                        col_base <= 0;
                        b_base <= 0;
                        c_base <= 0;
                        state <= CLEAR;
                    end else state <= DONE;
                end
                DONE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
