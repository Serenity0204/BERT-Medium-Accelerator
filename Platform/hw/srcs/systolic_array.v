module systolic_array (
    input clk, clear,
    input [31:0] a_word, b_word,
    output [511:0] rows
);
    wire [7:0] a [0:3][0:4];
    wire [7:0] b [0:4][0:3];
    genvar i, j;
    generate
        for (i = 0; i < 4; i = i + 1) begin : row_pe
            assign a[i][0] = a_word[31-8*i -: 8];
            assign b[0][i] = b_word[31-8*i -: 8];
            for (j = 0; j < 4; j = j + 1) begin : col_pe
                PE pe(clk, clear, a[i][j], b[i][j],
                           a[i][j+1], b[i+1][j], rows[128*i+127-32*j -: 32]);
            end
        end
    endgenerate
endmodule
