`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:55:42 PM
// Design Name: 
// Module Name: way_32Bx512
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



module way_32Bx512(
    input clk,
    input cpu_wr,
    input st_wr,         // late CPU store into the data RAM (see data_block32B)
    input [8:0]st_idx,
    input [2:0]st_ofs,
    input [3:0]st_mask,
    input [255:0]din,     // data RAM write data, see dcache_pro.v
    input mem_wr,
	// valid and dirty writes, registered one cycle (see dcache_pro.v)
	input wr_vld,
	input wr_dty,
    input [8:0]wr_index,
    input wr_same,       // wr_index is the set being read now
    input [3:0]mask, //
    input [17:0]tag_i,
    input [8:0]index,
    input [2:0]word_offset, // equal to the first three of 5 bits offset.
    input [2:0]word_offset_f,  // see data_block32B
    input [31:0]cpu_data_i,
	input vld_i,
	input dty_i,
    
    output [31:0]raw_o,      // CPU read word, see data_block32B
    output [3:0]byp_o,
    output [31:0]raw_f_o,
    output [3:0]byp_f_o,
    output [255:0]byp_din_o,
    output [255:0]mem_data_o,
    output vld_o,
    output dty_o,
    output [17:0]tag_o
);
    // parameter definition //
    // wire write = cpu_wr | mem_wr;
    
    // instance struction //
    // A write still on its way to the RAM is forwarded to the read of the same
    // set, so vld_o and dty_o behave as if it had been written at once.
    wire vld_ram, dty_ram;
    assign vld_o = (wr_same & wr_vld) ? vld_i : vld_ram;
    assign dty_o = (wr_same & wr_dty) ? dty_i : dty_ram;

    DistributedRAM_SDP #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(9)
    ) vld_arr (
        .clk(clk),
        .we(wr_vld),
        .waddr(wr_index),
        .d(vld_i),
        .raddr(index),
        .dpo(vld_ram)
    );
    
    DistributedRAM_SDP #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(9)
    ) dty_arr (
        .clk(clk),
        .we(wr_dty),
        .waddr(wr_index),
        .d(dty_i),
        .raddr(index),
        .dpo(dty_ram)
    );
    
    tag_block18b t_arr (.clk(clk), .write(mem_wr), .index(index), .tag_i(tag_i), .tag_o(tag_o));
    data_block32B d_arr (.clk(clk), .st_wr(st_wr), .st_idx(st_idx), .st_ofs(st_ofs), .st_mask(st_mask), .din_i(din), .mem_wr(mem_wr), .index(index), .word_offset(word_offset), .word_offset_f(word_offset_f), .raw_o(raw_o), .byp_o(byp_o), .raw_f_o(raw_f_o), .byp_f_o(byp_f_o), .byp_din_o(byp_din_o), .mem_data_o(mem_data_o));
    
    // input logic //
    
    
    // output logic //
    
endmodule