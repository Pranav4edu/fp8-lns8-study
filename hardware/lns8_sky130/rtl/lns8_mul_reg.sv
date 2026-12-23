`timescale 1ns/1ps
// Benchmark wrapper: synchronous active-low reset; no backpressure.
// Input accepted at one rising edge; output valid at the next rising edge.
module lns8_mul_reg (
    input wire clk,
    input wire rst_n,
    input wire in_valid,
    input wire [7:0] a,
    input wire [7:0] b,
    output reg out_valid,
    output reg [7:0] result
);
    reg [7:0] a_q, b_q;
    reg valid_q;
    wire [7:0] core_result;

    lns8_mul unit(.a(a_q), .b(b_q), .result(core_result));

    always @(posedge clk) begin
        if (!rst_n) begin
            a_q <= 0;
            b_q <= 0;
            valid_q <= 0;
            out_valid <= 0;
            result <= 0;
        end else begin
            valid_q <= in_valid;
            out_valid <= valid_q;
            if (in_valid) begin
                a_q <= a;
                b_q <= b;
            end
            if (valid_q)
                result <= core_result;
        end
    end
endmodule
