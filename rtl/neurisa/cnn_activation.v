// =============================================================================
// NeurISA - activation unit (ReLU, leaky ReLU, bypass)
// =============================================================================
//   mode_i 00: ReLU        f(x) = max(0, x)
//   mode_i 01: leaky ReLU  f(x) = x for x >= 0, else x >>> 3 (x/8, toward -inf)
//   mode_i 1x: bypass
// packed_i = 1 treats data_i as four INT8 lanes, packed_i = 0 as one INT32.
// One register stage: data_o / valid_o follow data_i / valid_i by one cycle.
// =============================================================================
`timescale 1ns / 1ps

module cnn_activation (
  input  wire        clk_i,
  input  wire        rstn_i,     // asynchronous reset, active low
  input  wire [1:0]  mode_i,
  input  wire        packed_i,
  input  wire [31:0] data_i,
  input  wire        valid_i,
  output reg  [31:0] data_o,
  output reg         valid_o
);

  localparam [1:0] MODE_RELU       = 2'b00;
  localparam [1:0] MODE_LEAKY_RELU = 2'b01;

  function [7:0] relu8;
    input signed [7:0] v;
    relu8 = v[7] ? 8'h00 : v;
  endfunction

  function [7:0] leaky8;
    input signed [7:0] v;
    leaky8 = v[7] ? (v >>> 3) : v;
  endfunction

  wire signed [31:0] scalar       = data_i;
  wire signed [31:0] scalar_leaky = scalar >>> 3;  // kept separate so the shift stays arithmetic

  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      data_o  <= 32'd0;
      valid_o <= 1'b0;
    end else begin
      valid_o <= valid_i;
      if (valid_i) begin
        case (mode_i)
          MODE_RELU:
            if (packed_i)
              data_o <= {relu8(data_i[31:24]), relu8(data_i[23:16]),
                         relu8(data_i[15:8]),  relu8(data_i[7:0])};
            else
              data_o <= scalar[31] ? 32'd0 : data_i;
          MODE_LEAKY_RELU:
            if (packed_i)
              data_o <= {leaky8(data_i[31:24]), leaky8(data_i[23:16]),
                         leaky8(data_i[15:8]),  leaky8(data_i[7:0])};
            else
              data_o <= scalar[31] ? scalar_leaky : data_i;
          default:
            data_o <= data_i;  // bypass
        endcase
      end
    end
  end

endmodule
