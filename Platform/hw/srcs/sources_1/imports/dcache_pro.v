`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2025/11/07 00:36:46
// Design Name: 
// Module Name: dcache_pro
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


module dcache_pro(
    input clk,
    input rst_n,
    
	// cpu interface //
	input [31:0] cpu_daddr_i,
	// cpu_daddr_i's index bits come from MEM.v's registered select between
	// two registered addresses: cpu_idx_sel_i ? cpu_idx_slow_i : cpu_idx_fast_i.
	// The RAM index uses them directly (one mux layer instead of two).
	input [8:0] cpu_idx_fast_i,
	input [8:0] cpu_idx_slow_i,
	input cpu_idx_sel_i,
	// word offset of MEM.v's fast access, held until it retires; only the
	// outputs of the fast extraction (cpu_raw*, cpu_byp*) use it
	input [2:0] cpu_ofs_fast_i,
    input [31:0]cpu_data_i,
    input [3:0]mask_i,
    input cpu_req_wr,
    input cpu_req_rd,
	output [31:0]cpu_data0_o,     // way 0 and way 1 words and the way select:
	output [31:0]cpu_data1_o,     // the CPU read word is cpu_data_sel_o ? cpu_data1_o : cpu_data0_o
	output cpu_data_sel_o,
	// the parts of the two ways' words at cpu_ofs_fast_i, for MEM.v's extraction
	// (100 MHz): byte b is cpu_bypN_o[b] ? cpu_byp_data_o byte b : cpu_rawN_o byte b.
	// In the cycles a fast access completes they make up cpu_data0_o / cpu_data1_o.
	output [31:0]cpu_raw0_o,
	output [31:0]cpu_raw1_o,
	output [3:0]cpu_byp0_o,
	output [3:0]cpu_byp1_o,
	output [31:0]cpu_byp_data_o,
    output dcache_rdy_o,
	output reg dcache_data_vld_o,
	output reg [1:0]d_exception,
	output hit_o, // combinational hit/miss for this cycle's request -- for the future MEM stage's hit=no-stall/miss=stall logic
	
	// MMU interface
	input invalidate_i,
	input flush_i,
	input writeback_i,
	input clean_all_i,       // fence.i: write back every dirty line (level, held until clean_done_o)
	output clean_done_o,     // one-cycle pulse when the whole-cache writeback walk has finished
	
	// mem interface //
	output reg [31:0] mem_addr,
	// AR, R
    input rm_rdy,
	input [255:0]rm_data,
	input rm_success,
	input rm_complete,
	output reg rm_vld,
	
	// AW, W
	input wm_rdy,
    output reg [255:0]wm_data,
    output reg wm_vld,
    
    //B
    input wm_success,
    input wm_complete 
);  
    
    // cpu valid
	reg data_vld;
	
	// way parameter //
	wire [17:0] tag_0,tag_1;
    reg [1:0]cpu_wr;
    reg [1:0]mem_wr;  
	reg [1:0]wr_vld;
	reg [1:0]wr_dty;
	reg vld_i;
	reg dty_i;
	wire dty_0,dty_1;
    reg [17:0]cache_tag_i;
    (* max_fanout = 40 *) reg [8:0]cache_idx_i;
    (* max_fanout = 24 *) reg [2:0]cache_ofs_i; 
	reg [3:0]cache_mask;
    reg [31:0]cache_cpu_data_i;
    reg [255:0]cache_mem_data_i;
    wire [17:0]tag_i;
    wire [8:0]idx_i;
    wire [2:0]word_ofs_i;
    reg exception_laf;
    reg exception_saf;
    
    
    wire [31:0]cpu_data_o1,cpu_data_o0;
    wire [255:0]mem_data_o1,mem_data_o0;
	
	// hold signal //
	reg hold_cpu_wr;
    reg [17:0]hold_tag_i;
    reg [8:0]hold_idx_i;
    reg [2:0]hold_word_ofs;
    reg [31:0]hold_data_i;
    reg [3:0]hold_mask;
    reg hold_match0;
    reg hold_match1;
    reg hold_wb;
	reg hold_flush;
	reg [17:0]hold_tag0;
	reg [17:0]hold_tag1;
	
	// decode address
	assign {tag_i, idx_i, word_ofs_i} = cpu_daddr_i[31:2];
	
    // replacement related parameter  //
    wire lru;
	// The victim way of a miss, as lru one cycle earlier. A miss leaves IDLE on
	// the same set and nothing writes the LRU bit between that IDLE cycle and
	// the end of the miss (hits and RECOMP only, and RECOMP is its last state),
	// so in WM .. RECOMP this equals lru. The states other than IDLE use it, so
	// the LRU RAM read is not on the AXI address, refill write enable or store
	// write enable paths.
	reg vict_r;
	always @(posedge clk) vict_r <= lru;
	reg do_lru;
    wire is_dty = lru ? dty_1 : dty_0;

    // hit_miss & replacement policy //
    reg data_o_sel;
	wire vld_0,vld_1;
    wire match1 = vld_1 & (tag_i == tag_1);
    wire match0 = vld_0 & (tag_i == tag_0);
	(* keep = "true" *) wire match;
	assign match = match0 | match1;
	(* keep = "true" *) wire dmatch;       // a match on a dirty way
	assign dmatch = (match1 & dty_1) | (match0 & dty_0);
	wire comp_mode = cpu_req_rd | cpu_req_wr;
    wire hit =  comp_mode & match;
    assign hit_o = hit;
	
    
    // FSM parameter //
    parameter IDLE = 0;//000   
	parameter WM = 1;  //001    // 
	parameter WMEND = 2;//010
	parameter RM = 3;   //011
	parameter RMEND = 4;//100
	parameter EXC = 5;  //101
	parameter RECOMP = 6;//110  // Recompare when miss
	parameter CL_SCAN = 7;      // fence.i walk: look for a dirty way at walk_idx
	parameter CL_WM = 8;        // fence.i walk: write that line to memory
	parameter CL_WMEND = 9;     // fence.i walk: wait for the write response, then clear dirty
	parameter CL_DONE = 10;     // fence.i walk: all 512 sets clean

    // No FSM re-encoding: the next state is built below (cs_n) so that the tag
    // compare results come into the last gate before the state register.
    (* fsm_encoding = "none" *) reg [3:0]cs;
    reg [3:0]ns;

	// fence.i whole-cache writeback walk state
	reg [8:0]walk_idx;
	reg walk_way;
	reg [17:0]walk_tag;
	wire walk_dty0 = vld_0 & dty_0;
	wire walk_dty1 = vld_1 & dty_1;
	assign clean_done_o = (cs == CL_DONE);

	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			walk_idx <= 0;
			walk_way <= 0;
			walk_tag <= 0;
		end
		else if(cs == IDLE)
			walk_idx <= 0;
		else if(cs == CL_SCAN)begin
			if(walk_dty0 | walk_dty1)begin
				walk_way <= ~walk_dty0;
				walk_tag <= walk_dty0 ? tag_0 : tag_1;
			end
			else
				walk_idx <= walk_idx + 1;
		end
	end
    //reg skip_wb;
	
	// signal hold //
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			hold_tag0        <= 0;
			hold_tag1        <= 0;
			hold_cpu_wr      <= 0;
			hold_tag_i       <= 0;
			hold_idx_i       <= 0;
			hold_word_ofs	 <= 0;
			hold_data_i      <= 0;
			hold_flush       <= 0;
			hold_wb          <= 0;
			hold_mask        <= 0;
			hold_match0      <= 0;
            hold_match1      <= 0;end
		else if(idle_r)begin     // == (cs == IDLE)
			hold_tag0        <= tag_0;
			hold_tag1        <= tag_1;
			hold_cpu_wr      <=  cpu_req_wr;
            hold_tag_i       <=  tag_i;
            hold_idx_i       <=  idx_i;
            hold_word_ofs    <=  word_ofs_i;
            hold_data_i      <=  cpu_data_i;
			hold_flush       <=  flush_i;
            hold_wb          <=  writeback_i;
            hold_mask        <=  mask_i; 
            hold_match0      <= match0;
            hold_match1      <= match1;end
    end
    
    // state control //
    always@(posedge clk or negedge rst_n)begin //state update
        if(!rst_n)
            cs <= IDLE;
        else
            cs <= cs_n;
    end

    // idle_r == (cs == IDLE) at all times (same edge, same ns, same reset
    // value). The cache-input select below uses it instead of decoding cs,
    // which took a LUT level plus a high-fanout net in front of the tag RAM
    // address on the hit -> write-enable and hit -> load-data paths.
    (* max_fanout = 32 *) reg idle_r;
    always@(posedge clk or negedge rst_n)begin
        if(!rst_n)
            idle_r <= 1'b1;
        else
            idle_r <= idle_n;
    end

    // The same for the other state groups the cache-input select needs, so
    // the select is one registered bit per group and the tag RAM address and
    // compare tag no longer wait for a decode of cs.
    //   held_r   == cs is WM, WMEND, RM, RMEND or RECOMP (held miss fields)
    //   walk_r   == cs is CL_SCAN, CL_WM or CL_WMEND     (fence.i walk)
    //   recomp_r == cs is RECOMP                          (held offset/mask/data)
    reg held_r, walk_r, recomp_r;
    always@(posedge clk or negedge rst_n)begin
        if(!rst_n)begin
            held_r   <= 1'b0;
            walk_r   <= 1'b0;
            recomp_r <= 1'b0;
        end
        else begin
            held_r   <= held_n;
            walk_r   <= walk_n;
            recomp_r <= recomp_n;
        end
    end
    
	// state transfer //
    always@(*)begin
        ns = IDLE;
		case(cs)
			IDLE :  if(clean_all_i)
						ns = CL_SCAN;
					else if(flush_i | writeback_i)begin
						ns = dmatch ? WM : IDLE;
					end
					else if(invalidate_i | hit | !comp_mode ) begin
						ns = IDLE;
					end
					else if(is_dty)
						ns = WM;
					else
						ns = RM;
			WM : 	if(wm_rdy)
						ns = WMEND;
					else
						ns = WM;
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						ns = (hold_wb | hold_flush) ? IDLE : RM;
					end
				    else if(wm_complete & ~wm_success)
				        ns = IDLE;
					else
						ns = WMEND;
			RM : 	if(rm_rdy)
						ns = RMEND;
					else
						ns = RM;
			RMEND : if(rm_complete)begin
						ns = rm_success ? RECOMP : IDLE;
					end
					else 
						ns = RMEND;
			RECOMP: begin
			            ns = IDLE;
			        end               
			CL_SCAN:if(walk_dty0 | walk_dty1)
						ns = CL_WM;
					else if(walk_idx == 9'd511)
						ns = CL_DONE;
					else
						ns = CL_SCAN;
			CL_WM : if(wm_rdy)
						ns = CL_WMEND;
					else
						ns = CL_WM;
			CL_WMEND: if(wm_complete)   // rescan the same set: the other way may be dirty too
						ns = CL_SCAN;
					else
						ns = CL_WMEND;
			CL_DONE: ns = IDLE;
			default:ns = IDLE;
		endcase
	end

    always@(*)begin
		data_vld = 0;
        do_lru = 0;
        vld_i = 0;
        wr_vld = 2'b00;
        cpu_wr = 2'b00;
        dty_i = 0;
        wr_dty = 2'b00;
        mem_wr = 2'b00;
        {exception_saf,exception_laf} = 0;
		case(cs)
			IDLE :  if(flush_i | writeback_i)begin
						wr_vld = flush_i ? {match1& ~dty_1,match0& ~dty_0} : 2'b00;
						data_vld = ns == IDLE;
					end
					else if(invalidate_i) begin
                        wr_vld = {match1,match0};
						wr_dty = {match1,match0};
						data_vld = 1;
					end
					// else if(writeback_i) begin
						// ns = (match1 & dty_1 | match0 & dty_0) ? WM : IDLE;
					// end
					else if(hit)begin
						do_lru = 1;
						cpu_wr = {cpu_req_wr & match1,cpu_req_wr & match0};
						dty_i = cpu_req_wr;
						wr_dty = cpu_wr;
						data_vld = 1;
					end
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						wr_dty = (hold_wb | hold_flush) ? {hold_match1, hold_match0} : {vict_r, ~vict_r};//lru ? 2'b10 : 2'b01;
						wr_vld = {hold_match1 & hold_flush, hold_match0 & hold_flush};
						//dty_i = 0;
						data_vld = ns == IDLE;
					end
				    else if(wm_complete & ~wm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			RMEND : if(rm_complete & rm_success)begin
					    mem_wr = {vict_r, ~vict_r};//lru ? 2'b10 : 2'b01;
						wr_dty = mem_wr;
						wr_vld = mem_wr;
						vld_i = 1;
					end
				    else if(rm_complete & ~rm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			CL_WMEND: if(wm_complete)   // clear dirty even on a failed write, so the walk always terminates
						wr_dty = {walk_way, ~walk_way};
			RECOMP: begin
                        //cpu_wr = {(hold_tag_i == tag_1) & hold_cpu_wr, (hold_tag_i == tag_0) & hold_cpu_wr};
                        cpu_wr = {vict_r & hold_cpu_wr, ~vict_r & hold_cpu_wr};
                        do_lru = 1;
                        dty_i  = hold_cpu_wr;
                        wr_dty = cpu_wr;
						data_vld = 1;
			        end            
		endcase
	end
	

    // ---- 90 MHz: the IDLE-state hit decisions with the matches last ----
    // The original next-state and output blocks above stay as the reference
    // (cs, data_vld, cpu_wr, mem_wr and the exceptions still come from them).
    // The registered state flags and the dirty/valid/LRU RAM writes use the
    // forms below: a copy of each block without its IDLE branch (so it has no
    // path from the tag compare), and for IDLE explicit expressions in which
    // match0/match1 come last. hit & matchK == matchK, because matchK implies
    // match, and a request without comp_mode writes nothing.
    reg [3:0] ns_x;
    reg data_vld_x, do_lru_x, vld_i_x, dty_i_x;
    reg [1:0] wr_vld_x, cpu_wr_x, wr_dty_x, mem_wr_x;
    always@(*)begin
        ns_x = IDLE;
		case(cs)
			WM : 	if(wm_rdy)
						ns_x = WMEND;
					else
						ns_x = WM;
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						ns_x = (hold_wb | hold_flush) ? IDLE : RM;
					end
				    else if(wm_complete & ~wm_success)
				        ns_x = IDLE;
					else
						ns_x = WMEND;
			RM : 	if(rm_rdy)
						ns_x = RMEND;
					else
						ns_x = RM;
			RMEND : if(rm_complete)begin
						ns_x = rm_success ? RECOMP : IDLE;
					end
					else 
						ns_x = RMEND;
			RECOMP: begin
			            ns_x = IDLE;
			        end               
			CL_SCAN:if(walk_dty0 | walk_dty1)
						ns_x = CL_WM;
					else if(walk_idx == 9'd511)
						ns_x = CL_DONE;
					else
						ns_x = CL_SCAN;
			CL_WM : if(wm_rdy)
						ns_x = CL_WMEND;
					else
						ns_x = CL_WM;
			CL_WMEND: if(wm_complete)   // rescan the same set: the other way may be dirty too
						ns_x = CL_SCAN;
					else
						ns_x = CL_WMEND;
			CL_DONE: ns_x = IDLE;
			default:ns_x = IDLE;
		endcase
	end

    always@(*)begin
		data_vld_x = 0;
        do_lru_x = 0;
        vld_i_x = 0;
        wr_vld_x = 2'b00;
        cpu_wr_x = 2'b00;
        dty_i_x = 0;
        wr_dty_x = 2'b00;
        mem_wr_x = 2'b00;
        
		case(cs)
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						wr_dty_x = (hold_wb | hold_flush) ? {hold_match1, hold_match0} : {vict_r, ~vict_r};//lru ? 2'b10 : 2'b01;
						wr_vld_x = {hold_match1 & hold_flush, hold_match0 & hold_flush};
						//dty_i_x = 0;
						data_vld_x = ns_x == IDLE;
					end
				    else if(wm_complete & ~wm_success)
				        ;
			RMEND : if(rm_complete & rm_success)begin
					    mem_wr_x = {vict_r, ~vict_r};//lru ? 2'b10 : 2'b01;
						wr_dty_x = mem_wr_x;
						wr_vld_x = mem_wr_x;
						vld_i_x = 1;
					end
				    else if(rm_complete & ~rm_success)
				        ;
			CL_WMEND: if(wm_complete)   // clear dirty even on a failed write, so the walk always terminates
						wr_dty_x = {walk_way, ~walk_way};
			RECOMP: begin
                        //cpu_wr_x = {(hold_tag_i == tag_1) & hold_cpu_wr, (hold_tag_i == tag_0) & hold_cpu_wr};
                        cpu_wr_x = {vict_r & hold_cpu_wr, ~vict_r & hold_cpu_wr};
                        do_lru_x = 1;
                        dty_i_x  = hold_cpu_wr;
                        wr_dty_x = cpu_wr_x;
						data_vld_x = 1;
			        end            
		endcase
	end
	

    wire idl_f  = flush_i | writeback_i;
    wire idl_c  = clean_all_i;
    // from IDLE: stays IDLE / goes to WM or RM (held) / goes to CL_SCAN (walk)
    wire teq0 = tag_i == tag_0, teq1 = tag_i == tag_1;   // match = vld & teq
    wire e_dty = idle_r & ~idl_f & (invalidate_i | cpu_req_wr);
    wire e_inv = idle_r & ~idl_f & invalidate_i;
    wire e_fl0 = idle_r & idl_f & flush_i & ~dty_0, e_fl1 = idle_r & idl_f & flush_i & ~dty_1;
    wire e_lru = idle_r & ~idl_f & ~invalidate_i & comp_mode;
    wire [1:0] wr_dty_f = {(teq1 & vld_1 & e_dty) | (~idle_r & wr_dty_x[1]),
                           (teq0 & vld_0 & e_dty) | (~idle_r & wr_dty_x[0])};
    wire [1:0] wr_vld_f = {(teq1 & vld_1 & (e_inv | e_fl1)) | (~idle_r & wr_vld_x[1]),
                           (teq0 & vld_0 & (e_inv | e_fl0)) | (~idle_r & wr_vld_x[0])};
    wire e_st = idle_r & ~idl_f & ~invalidate_i & cpu_req_wr;
    wire [1:0] cpu_wr_f = {(teq1 & vld_1 & e_st) | (~idle_r & cpu_wr_x[1]),
                           (teq0 & vld_0 & e_st) | (~idle_r & cpu_wr_x[0])};
    wire do_lru_f = ((teq0 & vld_0) | (teq1 & vld_1)) & e_lru | (~idle_r & do_lru_x);
    wire dty_i_f  = idle_r ? (~invalidate_i & cpu_req_wr) : dty_i_x;   // matters only when wr_dty_f != 0
    wire vld_i_f  = idle_r ? 1'b0 : vld_i_x;
    // 95 MHz: the two tag results (any match, a dirty match) are single
    // signals and everything else is collected first, so the state flags and
    // data_vld are one gate after them.
    (* keep = "true" *) wire e_stay = idle_r ? (~idl_c & ~idl_f & (invalidate_i | ~comp_mode))
                                             : (ns_x == IDLE);
    (* keep = "true" *) wire e_hit  = idle_r & ~idl_c & ~idl_f;              // stays on a match
    (* keep = "true" *) wire e_fwb  = idle_r & ~idl_c & idl_f;               // stays unless dirty match
    (* keep = "true" *) wire e_miss = idle_r & ~idl_c & ~idl_f & ~invalidate_i & comp_mode; // held unless match
    wire idle_n   = e_stay | (e_hit & match) | (e_fwb & ~dmatch);
    wire held_n   = idle_r ? ((e_miss & ~match) | (e_fwb & dmatch)) :
                    ((ns_x == WM) || (ns_x == WMEND) || (ns_x == RM) || (ns_x == RMEND) || (ns_x == RECOMP));
    wire walk_n   = idle_r ? idl_c : ((ns_x == CL_SCAN) || (ns_x == CL_WM) || (ns_x == CL_WMEND));
    wire recomp_n = idle_r ? 1'b0 : (ns_x == RECOMP);
    // The next state (== ns). From IDLE: CL_SCAN = 0111 on fence.i; otherwise
    // WM = 0001 for a flush/writeback of a dirty match or a dirty victim,
    // RM = 0011 for a clean miss, and IDLE = 0000.
    (* keep = "true" *) wire [3:0] b_e = idle_r ? (idl_c ? 4'd7 : 4'd0) : ns_x;
    (* keep = "true" *) wire e_cln = ~is_dty;
    wire [3:0] cs_n;
    assign cs_n[0] = b_e[0] | (e_fwb & dmatch) | (e_miss & ~match);
    assign cs_n[1] = b_e[1] | (e_miss & ~match & e_cln);
    assign cs_n[3:2] = b_e[3:2];
    // data_vld, the same way
    (* keep = "true" *) wire v_one = idle_r ? (~idl_f & invalidate_i) : data_vld_x;
    wire data_vld_f = v_one | (idle_r & ~idl_f & comp_mode & match) | (idle_r & idl_f & ~idl_c & ~dmatch);
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n) begin
        if (cs_n != ns || data_vld_f != data_vld || cpu_wr_f != cpu_wr || idle_n != (ns == IDLE) || recomp_n != (ns == RECOMP) ||
            held_n != ((ns == WM) || (ns == WMEND) || (ns == RM) || (ns == RMEND) || (ns == RECOMP)) ||
            walk_n != ((ns == CL_SCAN) || (ns == CL_WM) || (ns == CL_WMEND)) ||
            wr_dty_f != wr_dty || wr_vld_f != wr_vld || do_lru_f != do_lru ||
            (wr_dty_f != 2'b00 && dty_i_f != dty_i) || (wr_vld_f != 2'b00 && vld_i_f != vld_i))
            $display("DCACHE_FAST_MISMATCH t=%0t cs=%0d", $time, cs);
        if (!idle_r && (held_r || walk_r) && alt_r != alt_idx)
            $display("DCACHE_ALT_MISMATCH t=%0t cs=%0d", $time, cs);
    end
`endif

	always@(posedge clk or negedge rst_n)begin
	   if(!rst_n)begin
            d_exception <= 0;
	   end
	   else begin
	       d_exception <= {exception_saf,exception_laf};
	   end
	end

    
	// Define cache input (see idle_r, held_r, walk_r, recomp_r above; any
	// other state, EXC or CL_DONE, gets zeros as before). The non-idle
	// choice depends only on registers and settles in parallel.
	wire [8:0] alt_idx = held_r ? hold_idx_i : walk_r ? walk_idx : 9'd0;
	// The same index as one register (95 MHz): loaded with the next walk
	// index when the next state is a walk state, else with the next hold
	// index. walk_n does not depend on the tag compare. It differs from
	// alt_idx only in CL_DONE (0 there), which writes no RAM.
	reg [8:0] alt_r;
	wire [8:0] walk_idx_next = (cs == IDLE) ? 9'd0 :
	                           (cs == CL_SCAN && !(walk_dty0 | walk_dty1)) ? walk_idx + 9'd1 : walk_idx;
	wire [8:0] hold_idx_next = (cs == IDLE) ? idx_i : hold_idx_i;
	always @(posedge clk or negedge rst_n)
		if (!rst_n) alt_r <= 9'd0;
		else alt_r <= walk_n ? walk_idx_next : hold_idx_next;
	wire [17:0] alt_tag = held_r ? hold_tag_i : walk_r ? walk_tag : 18'd0;
`ifndef SYNTHESIS
	always @(posedge clk) if (rst_n && (cpu_idx_sel_i ? cpu_idx_slow_i : cpu_idx_fast_i) !== idx_i)
		$display("DCACHE_IDX_MISMATCH t=%0t", $time);
`endif
	always@(*)begin
		cache_mem_data_i = rm_data;
		if(idle_r)begin
			cache_tag_i = tag_i;
			cache_idx_i = cpu_idx_sel_i ? cpu_idx_slow_i : cpu_idx_fast_i;end
		else begin
			cache_tag_i = alt_tag;
			cache_idx_i = alt_r;end
		if(idle_r)begin
			cache_ofs_i = word_ofs_i;
			cache_mask = mask_i;
			cache_cpu_data_i = cpu_data_i;end
		else if(recomp_r)begin
			cache_ofs_i = hold_word_ofs;
			cache_mask = hold_mask;
			cache_cpu_data_i = hold_data_i;end
		else begin
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
	end
	

`ifndef SYNTHESIS
	always @(posedge clk) if (rst_n && (cs == WM || cs == WMEND || cs == RM || cs == RMEND || cs == RECOMP) && vict_r != lru)
		$display("DCACHE_VICT_MISMATCH t=%0t", $time);
`endif

	// WM/RM setting
	always@(*)begin
       rm_vld = 0;
       wm_vld = 0;
       wm_data = 0;
       mem_addr = 0;
	   if(cs == WM)begin
	       wm_vld = 1;
			if(hold_flush | hold_wb)begin
			   wm_data = hold_match1 ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {hold_match1 ? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {hold_match1 ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
			else begin
			   wm_data = vict_r ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {lru? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {vict_r ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
	   end
	   else if(cs == CL_WM)begin
	       wm_vld = 1;
	       wm_data = walk_way ? mem_data_o1 : mem_data_o0;
	       mem_addr = {walk_tag, walk_idx, 5'd0};
	   end
	   else if(cs == RM)begin
	       rm_vld = 1;
	       mem_addr = {hold_tag_i,hold_idx_i,5'd0};
	   end
    end

	// output logic
    assign dcache_rdy_o = (cs == IDLE);
    
    // always@(posedge clk or negedge rst_n)begin
        // if(!rst_n)
            // data_o_sel <= 0;
        // else 
			// data_o_sel <= match1;
    // end
    
    assign cpu_data0_o = cpu_data_o0;
    assign cpu_data1_o = cpu_data_o1;
    assign cpu_data_sel_o = match1;
	
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)
			dcache_data_vld_o <= 0;
		else
			dcache_data_vld_o <= data_vld_f; 
	end
    

    
    // CPU store into the data RAM, applied the next cycle (see data_block32B).
    // The dirty bit is still set in the hit cycle.
    reg [1:0] st_wr;
    reg [8:0] st_idx;
    reg [2:0] st_ofs;
    reg [3:0] st_mask;
    reg [31:0] st_data;
    always@(posedge clk or negedge rst_n)begin
        if(!rst_n)
            st_wr <= 2'b00;
        else
            st_wr <= cpu_wr_f;
    end
    always@(posedge clk)begin
        st_idx  <= cache_idx_i;
        st_ofs  <= cache_ofs_i;
        st_mask <= cache_mask;
        st_data <= cache_cpu_data_i;
    end

    // 100 MHz: one write-data bus for both ways: the store data whenever one of
    // them stores (the other then does not write), else the refill line. Only
    // the store registers select it, not the refill condition or the victim way.
    wire st_any = st_wr[0] | st_wr[1];
    wire [255:0] din_bus = st_any ? {8{st_data}} : cache_mem_data_i;
`ifndef SYNTHESIS
    always @(posedge clk) if (rst_n && st_any && mem_wr != 2'b00)
        $display("DCACHE_DIN_MISMATCH t=%0t", $time);
`endif
    // Both ways capture the same bypass words; way 0's are used.
    wire [255:0] byp_din0, byp_din1;
    wire [31:0] byp_word = byp_din0[{cache_ofs_i, 5'd0} +: 32];
    wire [31:0] raw0, raw1;
    wire [3:0] byp0, byp1;
    // the same at the fast path's offset: no path from cpu_daddr_i
    wire [31:0] raw0_f, raw1_f;
    wire [3:0] byp0_f, byp1_f;
    genvar b;
    generate
        for (b = 0; b < 4; b = b + 1) begin : byp_merge
            assign cpu_data_o0[8*b +: 8] = byp0[b] ? byp_word[8*b +: 8] : raw0[8*b +: 8];
            assign cpu_data_o1[8*b +: 8] = byp1[b] ? byp_word[8*b +: 8] : raw1[8*b +: 8];
        end
    endgenerate
    assign cpu_raw0_o = raw0_f;
    assign cpu_raw1_o = raw1_f;
    assign cpu_byp0_o = byp0_f;
    assign cpu_byp1_o = byp1_f;
    assign cpu_byp_data_o = byp_din0[{cpu_ofs_fast_i, 5'd0} +: 32];

    // The valid, dirty and LRU bits are also written one cycle late: their
    // write enables came straight from the tag compare and ended on the
    // distributed RAM write enables (90 MHz failing path). The write is
    // registered here and forwarded to a read of the same set, so every read
    // sees what it saw with an immediate write. No reset, as for the RAMs: a
    // write made while rst_n is low still lands.
    reg [8:0] pw_idx;
    reg [1:0] pw_vld = 2'b00, pw_dty = 2'b00;
    reg       pw_lru = 1'b0;
    reg       pw_vld_d, pw_dty_d, pw_lru_d;
    always @(posedge clk) begin
        pw_idx   <= cache_idx_i;
        pw_vld   <= wr_vld_f;
        pw_dty   <= wr_dty_f;
        pw_lru   <= do_lru_f;
        pw_vld_d <= vld_i_f;
        pw_dty_d <= dty_i_f;
        pw_lru_d <= ~lru;
    end
    wire pw_same = cache_idx_i == pw_idx;

    // instance construction //
    lru_1b lru_arr(clk, pw_lru, pw_idx, pw_lru_d, cache_idx_i, pw_same, lru);
	
    way_32Bx512 way0(
        .clk(clk),
        .cpu_wr(cpu_wr[0]),
        .st_wr(st_wr[0]),
        .st_idx(st_idx),
        .st_ofs(st_ofs),
        .st_mask(st_mask),
        .din(din_bus),
        .mem_wr(mem_wr[0]),
		.wr_vld(pw_vld[0]),
		.wr_dty(pw_dty[0]),
		.wr_index(pw_idx),
		.wr_same(pw_same),
		.vld_i(pw_vld_d),
		.dty_i(pw_dty_d),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_i),
        .word_offset(cache_ofs_i),
        .word_offset_f(cpu_ofs_fast_i),
        .cpu_data_i(cache_cpu_data_i),
        .raw_o(raw0),
        .byp_o(byp0),
        .raw_f_o(raw0_f),
        .byp_f_o(byp0_f),
        .byp_din_o(byp_din0),
        .mem_data_o(mem_data_o0),
        .vld_o(vld_0),
        .dty_o(dty_0),
        .tag_o(tag_0)
    );
    
    way_32Bx512 way1(
        .clk(clk),
        .cpu_wr(cpu_wr[1]),
        .st_wr(st_wr[1]),
        .st_idx(st_idx),
        .st_ofs(st_ofs),
        .st_mask(st_mask),
        .din(din_bus),
        .mem_wr(mem_wr[1]),
		.wr_vld(pw_vld[1]),
		.wr_dty(pw_dty[1]),
		.wr_index(pw_idx),
		.wr_same(pw_same),
		.vld_i(pw_vld_d),
		.dty_i(pw_dty_d),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_i),
        .word_offset(cache_ofs_i),
        .word_offset_f(cpu_ofs_fast_i),
        .cpu_data_i(cache_cpu_data_i),
        .raw_o(raw1),
        .byp_o(byp1),
        .raw_f_o(raw1_f),
        .byp_f_o(byp1_f),
        .byp_din_o(byp_din1),
        .mem_data_o(mem_data_o1),
        .vld_o(vld_1),
        .dty_o(dty_1),
        .tag_o(tag_1)
    );
endmodule
