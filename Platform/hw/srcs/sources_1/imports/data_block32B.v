`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:57:22 PM
// Design Name: 
// Module Name: data_block32B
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


// CPU stores arrive one cycle late, from registers (st_*), so the store-hit
// decision does not drive the BRAM write enables and data in the same cycle
// as the tag compare. They use their own write address (st_idx); reads keep
// using index. A read of the same set in the cycle of the late write is
// served by SDPBRAMD's same-address bypass. A line refill (mem_wr) never
// coincides with a late store: that comes the cycle after an IDLE hit or
// RECOMP, and the cache is in IDLE then.
//
// 100 MHz: the write data is one bus for both ways (din_i, see dcache_pro.v),
// so the BRAM data inputs see neither mem_wr nor the victim way. The CPU read
// word comes out as the raw RAM word and the bytes to take from the bypass
// instead (byp_o); the reader merges them as late as it can.
module data_block32B(
    input clk,
    input st_wr,
    input [8:0]st_idx,
    input [2:0]st_ofs,
    input [3:0]st_mask,
    input [255:0]din_i,      // write data, see dcache_pro.v
    input mem_wr,
    input [8:0]index,
    input [2:0]word_offset, 
    input [2:0]word_offset_f, // for raw_f_o / byp_f_o only (MEM.v's fast load)
    output [31:0]raw_o,      // the RAM word at word_offset, without the bypass
    output [3:0]byp_o,       // its bytes that must come from the bypass
    output [31:0]raw_f_o,    // raw_o and byp_o at word_offset_f
    output [3:0]byp_f_o,
    output [255:0]byp_din_o, // the bypass words (the same for both ways)
    output [255:0]mem_data_o
    );
    
    // parameter definition //
    wire [7:0] word_ena = (1 << st_ofs);
    wire [8:0] waddr = st_wr ? st_idx : index;
    wire [31:0] word_o [0:7];
    wire [31:0] raw_w [0:7];
    wire [3:0] byp_w [0:7];
    reg  [3:0] wea [0:7];
    
    // write policy //
    integer i;
    always@(*)begin
        for(i = 0; i < 8 ; i = i + 1)begin
            if(st_wr)
                wea[i] = word_ena[i] ? st_mask : 0;
            else if(mem_wr)
                wea[i] = 4'hf;
            else
                wea[i] = 4'b0000;
        end 
    end    

    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : ram_bank
            SDPBRAMD #(
                .ADDR_WIDTH(9)
            ) b (
                .clk(clk), 
                .we(wea[j]), 
                .waddr(waddr), 
                .din(din_i[j*32 +: 32]), 
                .raddr(index), 
                .dout(word_o[j]),
                .raw_o(raw_w[j]),
                .byp_we_o(byp_w[j]),
                .byp_din_o(byp_din_o[j*32 +: 32])
            );
        end
    endgenerate
    
    // read policy //
    (* keep = "true" *) wire [31:0] raw_word = raw_w[word_offset];
    assign raw_o = raw_word;
    assign byp_o = byp_w[word_offset];
    (* keep = "true" *) wire [31:0] raw_word_f = raw_w[word_offset_f];
    assign raw_f_o = raw_word_f;
    assign byp_f_o = byp_w[word_offset_f];
    assign mem_data_o = {word_o[7],word_o[6],word_o[5],word_o[4],word_o[3],word_o[2],word_o[1],word_o[0]};
    
    
endmodule