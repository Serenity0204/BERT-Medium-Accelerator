//-----------------------------------------------------------------
// IB Queue
//-----------------------------------------------------------------
// Storage has one spare slot (DEPTH + 1 entries for at most DEPTH valid ones),
// so the slot at wr_ptr is always free and the data write needs only push_i:
// no dependence on pop_i (the backend's admission decision) or flush_i (the
// redirect decision), which otherwise reached every storage enable. A write
// that is not accepted (full and no pop, or flush) lands in the free slot and
// is never read. Pointers, count, accept and outputs behave exactly as before.

module IB_queue
#(
    parameter DATASIZE = 32,
    parameter DEPTH = 16,
    parameter CNT_WIDTH = $clog2(DEPTH+1)
)  
(
    input clk_i,
    input rst_n,
    input [DATASIZE-1:0] data_i,
    input push_i,
    input pop_i,
	input flush_i,
	
    output [CNT_WIDTH-1:0] count_o,
	output is_full,
	output is_empty,
    output [DATASIZE-1:0] data_o
);

localparam SLOTS = DEPTH + 1;
localparam PTR_WIDTH = $clog2(SLOTS);

reg [DATASIZE-1:0] ram_q[SLOTS-1:0];
reg [PTR_WIDTH-1:0] wr_ptr;
reg [PTR_WIDTH-1:0] rd_ptr;
reg [CNT_WIDTH-1:0] count;

wire empty = (count == 0);
// count never exceeds DEPTH (push needs ~full | pop), so for a power-of-two
// DEPTH the top bit alone says full: a smaller cone on the pointer enables,
// which the backend's pop arrives at late.
wire full  = ((DEPTH & (DEPTH - 1)) == 0) ? count[CNT_WIDTH-1] : (count == DEPTH);
wire accept = ~full | pop_i;
wire valid  = ~empty;

assign data_o = ram_q[rd_ptr];
assign is_full = full;
assign is_empty = empty;
assign count_o = count;

always @(posedge clk_i) begin
    if (push_i) ram_q[wr_ptr] <= data_i;
end

always @(posedge clk_i or negedge rst_n) begin
    if (~rst_n) begin
        wr_ptr <= 0;
        rd_ptr <= 0;
        count  <= 0;
    end else if (flush_i)begin // flush
		wr_ptr <= 0;
		rd_ptr <= 0;
		count  <= 0;
	end else begin
        // Push
        if (accept && push_i) begin
            wr_ptr <= (wr_ptr == SLOTS - 1) ? 0 : wr_ptr + 1;
        end

        // Pop
        if (valid && pop_i) begin
            rd_ptr <= (rd_ptr == SLOTS - 1) ? 0 : rd_ptr + 1;
        end

        // Count Element
        case ({accept && push_i, valid && pop_i})
            2'b10: count <= count + 1;
            2'b01: count <= count - 1;
            default: count <= count;
        endcase

    end
end

endmodule
