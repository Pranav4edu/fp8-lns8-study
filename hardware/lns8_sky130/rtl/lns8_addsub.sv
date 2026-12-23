// Addition/subtraction in the log domain using rounded correction tables.
module lns8_addsub (
    input wire [7:0] a,
    input wire [7:0] b,
    input wire sub,
    output reg [7:0] result
);
    wire [6:0] ma = a[6:0];
    wire [6:0] mb = b[6:0];
    wire sa = a[7];
    wire sb = b[7] ^ sub;
    wire a_large = ma >= mb;
    wire [6:0] large_code = a_large ? ma : mb;
    wire [6:0] d = a_large ? (ma - mb) : (mb - ma);
    wire same_sign = sa == sb;
    wire signed [9:0] corr;
    wire signed [9:0] code = $signed({3'b000, large_code}) + corr;
    wire [7:0] packed_result;

    lns8_correction correction_unit(.d(d), .same_sign(same_sign), .corr(corr));
    lns8_pack pack_unit(.sign(a_large ? sa : sb), .code(code), .result(packed_result));

    always @* begin
        if (ma == 0 && mb == 0)
            result = 8'h00;
        else if (ma == 0)
            result = {sb, mb};
        else if (mb == 0)
            result = {sa, ma};
        else if (!same_sign && ma == mb)
            result = 8'h00;
        else
            result = packed_result;
    end
endmodule
