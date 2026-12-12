// One 32-lane load vector in, one occupied 32-byte sector per output beat.
// Only naturally aligned 32-bit loads. Lane 0 is the low word of in_addr.
// REFILL=1 permits accepting a new vector as the last sector departs.
module coalescer #(
    parameter bit REFILL = 1
) (
    input  logic clk, rst,
    input  logic in_valid,
    output logic in_ready,
    input  logic [15:0] in_tag,
    input  logic [31:0] in_mask,
    input  logic [1023:0] in_addr,
    output logic out_valid,
    input  logic out_ready,
    output logic [15:0] out_tag,
    output logic [31:0] out_base, out_lanes,
    output logic [7:0] out_words,
    output logic out_last
);
    logic [31:0] remaining;
    logic [959:0] word_addr;
    logic [26:0] sector;
    // Pick the lowest remaining lane. Priority goes to the last assignment.
    always_comb begin
        sector = '0;
        for (int i=31; i>=0; i--)
            if (remaining[i]) sector = word_addr[i*30+3 +: 27];
    end

    always_comb begin
        out_lanes = '0;
        out_words = '0;
        for (int i=0; i<32; i++) begin
            if (remaining[i] && word_addr[i*30+3 +: 27] == sector) begin
                out_lanes[i] = 1'b1;
                out_words[word_addr[i*30 +: 3]] = 1'b1;
            end
        end
    end
    assign out_valid = |remaining;
    assign out_base = {sector, 5'b0};
    assign out_last = out_valid && (out_lanes == remaining);
    assign in_ready = !out_valid || (REFILL && out_ready && out_last);

    always_ff @(posedge clk) begin
        if (rst) begin
            remaining <= '0;
            out_tag <= '0;
        end else if (in_valid && in_ready) begin
            // Includes the simultaneous final-output/new-input case.
            remaining <= in_mask;
            out_tag <= in_tag;
            for (int i=0; i<32; i++)
                word_addr[i*30 +: 30] <= in_addr[i*32+2 +: 30];
        end else if (out_valid && out_ready) begin
            remaining <= remaining & ~out_lanes;
        end
    end
`ifdef FORMAL
    `include "formal.svh"
`endif
endmodule
