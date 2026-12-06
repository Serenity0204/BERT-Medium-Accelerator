module axi_burst_read (
    input clk, rst_n, start,
    input [31:0] address,
    input [9:0] offset,
    input [10:0] count,
    output done, output reg error,
    output scratch_we,
    output reg [9:0] scratch_index,

    output reg [31:0] araddr,
    output [7:0] arlen,
    output arvalid, input arready,
    input [1:0] rresp,
    input rlast, rvalid, output rready
);
    localparam IDLE=0, SETUP=1, ADDRESS=2, DATA=3, DONE=4;
    reg [2:0] state;
    reg [10:0] remaining;
    reg [6:0] beats;
    reg [6:0] left;
    wire [10:0] page_words = 11'd1024 - {1'b0, araddr[11:2]};
    wire [6:0] limited = remaining < 11'd64 ? remaining[6:0] : 7'd64;
    wire [6:0] chunk = page_words < {4'd0, limited} ? page_words[6:0] : limited;

    assign arlen = {1'b0, beats} - 8'd1;
    assign arvalid = state == ADDRESS;
    assign rready = state == DATA;
    assign scratch_we = rready && rvalid && !error && rresp == 0 &&
                        rlast == (left == 1);
    assign done = state == DONE;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            error <= 0;
            araddr <= 0;
            remaining <= 0;
            beats <= 0;
            left <= 0;
            scratch_index <= 0;
        end else begin
            case (state)
                IDLE: if (start) begin
                    araddr <= address;
                    remaining <= count;
                    scratch_index <= offset;
                    error <= 0;
                    state <= SETUP;
                end
                SETUP: begin
                    beats <= chunk;
                    left <= chunk;
                    state <= ADDRESS;
                end
                ADDRESS: if (arready) state <= DATA;
                DATA: if (rvalid) begin
                    if (scratch_we) scratch_index <= scratch_index + 10'd1;
                    if (left != 0) left <= left - 7'd1;
                    if (rresp != 0 || rlast != (left == 1)) error <= 1;
                    if (rlast) begin
                        if (error || rresp != 0 || left != 1 || remaining == {4'd0, beats})
                            state <= DONE;
                        else begin
                            araddr <= araddr + {23'd0, beats, 2'b00};
                            remaining <= remaining - {4'd0, beats};
                            state <= SETUP;
                        end
                    end
                end
                DONE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
