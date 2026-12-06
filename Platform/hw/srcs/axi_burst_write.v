module axi_burst_write (
    input clk, rst_n, start,
    input [31:0] address,
    input [9:0] offset,
    input [10:0] count,
    output done, output reg error,
    output scratch_re,
    output [9:0] scratch_index,

    output reg [31:0] awaddr,
    output [7:0] awlen,
    output awvalid, input awready,
    output wvalid, input wready, output wlast,
    input [1:0] bresp,
    input bvalid, output bready
);
    localparam IDLE=0, SETUP=1, DATA=2, RESPONSE=3, DONE=4;
    reg [2:0] state;
    reg [10:0] remaining;
    reg [6:0] beats;
    reg [6:0] left;
    reg [9:0] index;
    reg aw_sent, word_valid;
    wire [10:0] page_words = 11'd1024 - {1'b0, awaddr[11:2]};
    wire [6:0] limited = remaining < 11'd64 ? remaining[6:0] : 7'd64;
    wire [6:0] chunk = page_words < {4'd0, limited} ? page_words[6:0] : limited;

    assign awlen = {1'b0, beats} - 8'd1;
    assign awvalid = (state == DATA || state == RESPONSE) && !aw_sent;
    assign wvalid = state == DATA && word_valid;
    assign wlast = left == 1;
    assign bready = state == RESPONSE && aw_sent;
    assign done = state == DONE;
    // Hold the synchronous BRAM output steady while AXI stalls.
    assign scratch_re = state == DATA && (!word_valid || (wready && !wlast));
    assign scratch_index = index + {9'd0, word_valid};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            error <= 0;
            awaddr <= 0;
            remaining <= 0;
            beats <= 0;
            left <= 0;
            index <= 0;
            aw_sent <= 0;
            word_valid <= 0;
        end else begin
            if (awvalid && awready) aw_sent <= 1;
            case (state)
                IDLE: if (start) begin
                    awaddr <= address;
                    remaining <= count;
                    index <= offset;
                    error <= 0;
                    state <= SETUP;
                end
                SETUP: begin
                    beats <= chunk;
                    left <= chunk;
                    aw_sent <= 0;
                    word_valid <= 0;
                    state <= DATA;
                end
                DATA: begin
                    if (scratch_re) word_valid <= 1;
                    if (wvalid && wready) begin
                        index <= index + 10'd1;
                        left <= left - 7'd1;
                        if (wlast) state <= RESPONSE;
                    end
                end
                RESPONSE: if (bvalid && bready) begin
                    if (bresp != 0 || remaining == {4'd0, beats}) begin
                        error <= bresp != 0;
                        state <= DONE;
                    end else begin
                        awaddr <= awaddr + {23'd0, beats, 2'b00};
                        remaining <= remaining - {4'd0, beats};
                        state <= SETUP;
                    end
                end
                DONE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
