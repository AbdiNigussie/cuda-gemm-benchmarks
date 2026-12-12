// One arbitrary-state transition. Check at the second sample only.
// This independent shadow register records the prior inputs and state.
logic f_reset, f_accept, f_send, f_was_valid;
logic [31:0] f_mask, f_pending, f_lanes;
logic [15:0] f_next_tag, f_tag;
logic [959:0] f_addr;
always @(posedge clk) begin
    f_reset <= rst;
    f_accept <= in_valid && in_ready;
    f_send <= out_valid && out_ready;
    f_was_valid <= out_valid;
    f_mask <= in_mask;
    f_pending <= remaining;
    f_lanes <= out_lanes;
    f_next_tag <= in_tag;
    f_tag <= out_tag;
    f_addr <= word_addr;
end
always @* begin
    if (out_valid) begin
        assert ((out_lanes & ~remaining) == 0);
        assert (out_base[4:0] == 0);
        assert (out_last == ((remaining & ~out_lanes) == 0));
    end
    if (f_reset) begin
        assert (!out_valid);
    end else if (f_accept) begin
        assert (remaining == f_mask);
        assert (out_tag == f_next_tag);
    end else if (f_was_valid && !f_send) begin
        assert (out_valid);
        assert (out_tag == f_tag);
        assert (remaining == f_pending);
        assert (word_addr == f_addr);
    end else if (f_send) begin
        assert (remaining == (f_pending & ~f_lanes));
    end
end
