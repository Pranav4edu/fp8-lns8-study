// LNS multiplication is biased-log integer addition, with sign and range logic.
module lns8_mul (
    input wire [7:0] a,
    input wire [7:0] b,
    output wire [7:0] result
);
    wire signed [9:0] ma = $signed({3'b000, a[6:0]});
    wire signed [9:0] mb = $signed({3'b000, b[6:0]});
    wire signed [9:0] code = ma + mb - 10'sd64;
    wire [7:0] packed_result;

    lns8_pack pack_unit(.sign(a[7] ^ b[7]), .code(code), .result(packed_result));
    assign result = (a[6:0] == 7'd0 || b[6:0] == 7'd0) ? 8'h00 : packed_result;
endmodule
