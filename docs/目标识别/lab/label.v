// One registered 3x3 window. Pack pixels row-major, top left in bits 7:0.
// Inputs are unsigned. Extend before doubling or subtracting.
module label_stage (
    input wire clk,
    input wire valid_in,
    input wire [71:0] pixels,
    output reg valid_out,
    output reg signed [11:0] score,
    output reg hit
);
    wire signed [11:0] p [0:8];
    genvar i;
    generate
        for (i = 0; i < 9; i = i + 1) begin : unpack
            assign p[i] = {4'b0000, pixels[8*i +: 8]};
        end
    endgenerate

    wire signed [11:0] bright = (p[0]+p[1]) + (p[3]+p[4]);
    wire signed [11:0] border = (p[2]+p[5]) + (p[6]+p[7]) + p[8];
    wire signed [11:0] total = (bright <<< 1) - border;

    always @(posedge clk) begin
        valid_out <= valid_in;
        score <= total;
        hit <= (total >= 12'sd1280);
    end
endmodule
