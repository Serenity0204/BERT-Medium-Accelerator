`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:54:52 PM
// Design Name: 
// Module Name: lru_1b
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


// LRU bit per set, written one cycle late (see dcache_pro.v): we, windex and d
// are the registered write, same says windex is the set being read now.
module lru_1b(
    input clk,
    input we,
    input [8:0]windex,
    input d,
    input [8:0]index,
    input same,
    output lru
);
    wire ram_o;
    assign lru = (same & we) ? d : ram_o;

    DistributedRAM_SDP #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(9)
    ) lru_arr (
        .clk(clk),
        .we(we),
        .waddr(windex),
        .d(d),
        .raddr(index),
        .dpo(ram_o)
    );

endmodule
