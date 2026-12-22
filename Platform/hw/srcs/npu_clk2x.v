`timescale 1ns / 1ps
// Twice the NPU clock, phase aligned with it, for the MAC array's DSP48s.
// clk may be 50 to 100 MHz (VCO at 12 times clk). The MMCM is held in reset
// while the NPU is, so it locks only once clk is stable. locked is
// asynchronous to clk.
module npu_clk2x (
    input clk,
    input rst_n,
    output clk2x,
    output locked
);
`ifdef SYNTHESIS
    wire fb, fb_buf, clk2x_mmcm;
    MMCME2_BASE #(
        .CLKIN1_PERIOD(10.000),
        .DIVCLK_DIVIDE(1),
        .CLKFBOUT_MULT_F(12.0),
        .CLKOUT0_DIVIDE_F(6.0)
    ) mmcm (
        .CLKIN1(clk), .CLKFBIN(fb_buf), .CLKFBOUT(fb), .CLKFBOUTB(),
        .CLKOUT0(clk2x_mmcm), .CLKOUT0B(), .CLKOUT1(), .CLKOUT1B(), .CLKOUT2(), .CLKOUT2B(),
        .CLKOUT3(), .CLKOUT3B(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6(),
        .LOCKED(locked), .PWRDWN(1'b0), .RST(!rst_n)
    );
    BUFG fb_bufg (.I(fb), .O(fb_buf));
    BUFG clk2x_bufg (.I(clk2x_mmcm), .O(clk2x));
`else
    // Simulation model: clk2x rises in the same time step as posedge clk and
    // again half a period later. The assignments must be blocking, so that
    // flops on clk2x sample the values from before the nonblocking updates of
    // that clk edge.
    reg clk2x_r = 1'b0;
    reg seen = 1'b0, timed = 1'b0, locked_r = 1'b0;
    realtime last, quarter;
    always @(posedge clk) begin
        if (timed) begin
            clk2x_r = 1'b1;
            #(quarter) clk2x_r = 1'b0;
            #(quarter) clk2x_r = 1'b1;
            #(quarter) clk2x_r = 1'b0;
        end else begin
            if (seen) begin
                quarter = ($realtime - last) / 4;
                timed = 1'b1;
            end
            seen = 1'b1;
            last = $realtime;
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) locked_r <= 1'b0;
        else locked_r <= timed;
    end
    assign clk2x = clk2x_r;
    assign locked = locked_r;
`endif
endmodule
