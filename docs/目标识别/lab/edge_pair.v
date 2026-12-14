module edge_pair(
    input wire clk, reset, pixel,
    output reg changed, valid
);
    reg prev, have_prev;
    always @(posedge clk) begin
        if (reset) begin
            prev <= 0;
            have_prev <= 0;
            changed <= 0;
            valid <= 0;
        end else begin
            prev <= pixel;
            have_prev <= 1;
            changed <= prev ^ pixel;
            valid <= have_prev;
        end
    end
endmodule
