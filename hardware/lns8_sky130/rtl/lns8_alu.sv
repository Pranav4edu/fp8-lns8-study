`timescale 1ns/1ps

// Combinational arithmetic core; op 0=MUL, 1=ADD, 2=SUB, 3=reserved/zero.
// Register boundaries and a transaction wrapper are future work.
module lns8_alu (
    input wire [7:0] a,
    input wire [7:0] b,
    input wire [1:0] op,
    output reg [7:0] result
);
    wire [7:0] mul_result;
    wire [7:0] addsub_result;
    lns8_mul multiplication(.a(a), .b(b), .result(mul_result));
    lns8_addsub addition(.a(a), .b(b), .sub(op == 2'd2), .result(addsub_result));

    always @* begin
        case (op)
            2'd0: result = mul_result;
            2'd1, 2'd2: result = addsub_result;
            default: result = 8'h00;
        endcase
    end
endmodule
