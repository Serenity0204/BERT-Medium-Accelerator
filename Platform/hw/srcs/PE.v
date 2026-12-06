module PE (
    input clk, clear,
    input [7:0] a, b,
    output reg [7:0] a_next, b_next,
    output reg [31:0] sum
);
    wire signed [15:0] product = $signed(a) * $signed(b);
    always @(posedge clk) begin
        if (clear) begin
            a_next <= 0;
            b_next <= 0;
            sum <= 0;
        end else begin
            a_next <= a;
            b_next <= b;
            sum <= sum + {{16{product[15]}}, product};
        end
    end
endmodule
