module skew_buffer (
    input clk, clear,
    input [31:0] in_word,
    output reg [31:0] out_word
);
    reg [7:0] delay1;
    reg [15:0] delay2;
    reg [23:0] delay3;
    always @(posedge clk) begin
        if (clear) begin
            delay1 <= 0;
            delay2 <= 0;
            delay3 <= 0;
            out_word <= 0;
        end else begin
            delay1 <= in_word[23:16];
            delay2 <= {delay2[7:0], in_word[15:8]};
            delay3 <= {delay3[15:0], in_word[7:0]};
            out_word <= {in_word[31:24], delay1, delay2[15:8], delay3[23:16]};
        end
    end
endmodule
