module lns8_pack (
    input wire sign,
    input wire signed [9:0] code,
    output reg [7:0] result
);
    always @* begin
        if (code <= 10'sd0)
            result = 8'h00;
        else if (code > 10'sd127)
            result = {sign, 7'd127};
        else
            result = {sign, code[6:0]};
    end
endmodule
