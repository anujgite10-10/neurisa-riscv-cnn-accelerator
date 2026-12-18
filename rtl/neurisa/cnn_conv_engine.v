// =============================================================================
// NeurISA - 3x3 convolution engine
// =============================================================================
// Nine parallel INT8 x INT8 multipliers and an adder tree computing one 3x3
// dot product per patch, accumulated into an INT32 register so several input
// channels can be summed into one output.
//   - weights: 9 INT8 values, written one at a time (weight_addr_i = 0..8)
//   - pixels:  9 INT8 values, written one at a time at (row, col) in 0..2;
//              the ninth write starts the computation
//   - result_o holds the accumulator; result_valid_o pulses when it updates
//   - clear_accum_i zeroes the accumulator while the engine is idle
// Latency: 3 cycles from the ninth pixel to result_valid_o.
// =============================================================================
`timescale 1ns / 1ps

module cnn_conv_engine #(
  parameter DATA_WIDTH  = 8,   // INT8 weights and pixels
  parameter ACCUM_WIDTH = 32   // INT32 accumulator
) (
  input  wire                   clk_i,
  input  wire                   rstn_i,          // asynchronous reset, active low
  // control
  input  wire                   start_i,         // restart patch loading
  input  wire                   clear_accum_i,   // clear accumulator (idle only)
  output reg                    done_o,
  output reg                    busy_o,
  // kernel weights, loaded serially
  input  wire [DATA_WIDTH-1:0]  weight_data_i,
  input  wire                   weight_valid_i,
  input  wire [3:0]             weight_addr_i,   // 0..8
  // input patch, loaded serially
  input  wire [DATA_WIDTH-1:0]  pixel_data_i,
  input  wire                   pixel_valid_i,
  input  wire [1:0]             pixel_row_i,     // 0..2
  input  wire [1:0]             pixel_col_i,     // 0..2
  // result
  output wire [ACCUM_WIDTH-1:0] result_o,
  output reg                    result_valid_o
);

  localparam KERNEL_SIZE = 3;
  localparam TAPS        = KERNEL_SIZE * KERNEL_SIZE;  // 9

  localparam [1:0] S_IDLE     = 2'd0,
                   S_MULTIPLY = 2'd1,
                   S_ADD_TREE = 2'd2,
                   S_OUTPUT   = 2'd3;

  reg signed [DATA_WIDTH-1:0]  weights [0:TAPS-1];
  reg signed [DATA_WIDTH-1:0]  patch   [0:TAPS-1];
  reg                          patch_full;
  reg        [3:0]             pixel_count;
  reg        [1:0]             state;
  reg signed [ACCUM_WIDTH-1:0] accum;

  integer i;

  // ---------------------------------------------------------------------------
  // weight loading
  // ---------------------------------------------------------------------------
  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (i = 0; i < TAPS; i = i + 1)
        weights[i] <= {DATA_WIDTH{1'b0}};
    end else if (weight_valid_i) begin
      weights[weight_addr_i] <= weight_data_i;
    end
  end

  // ---------------------------------------------------------------------------
  // pixel patch loading; patch_full pulses after the ninth pixel
  // ---------------------------------------------------------------------------
  wire [3:0] pixel_idx = pixel_row_i * KERNEL_SIZE + pixel_col_i;

  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (i = 0; i < TAPS; i = i + 1)
        patch[i] <= {DATA_WIDTH{1'b0}};
      pixel_count <= 4'd0;
      patch_full  <= 1'b0;
    end else begin
      patch_full <= 1'b0;
      if (start_i)
        pixel_count <= 4'd0;
      if (pixel_valid_i) begin
        patch[pixel_idx] <= pixel_data_i;
        pixel_count      <= pixel_count + 4'd1;
        if (pixel_count == TAPS - 1) begin
          patch_full  <= 1'b1;
          pixel_count <= 4'd0;
        end
      end
    end
  end

  // ---------------------------------------------------------------------------
  // nine multipliers and the adder tree
  // ---------------------------------------------------------------------------
  wire signed [2*DATA_WIDTH-1:0] p0 = weights[0] * patch[0];
  wire signed [2*DATA_WIDTH-1:0] p1 = weights[1] * patch[1];
  wire signed [2*DATA_WIDTH-1:0] p2 = weights[2] * patch[2];
  wire signed [2*DATA_WIDTH-1:0] p3 = weights[3] * patch[3];
  wire signed [2*DATA_WIDTH-1:0] p4 = weights[4] * patch[4];
  wire signed [2*DATA_WIDTH-1:0] p5 = weights[5] * patch[5];
  wire signed [2*DATA_WIDTH-1:0] p6 = weights[6] * patch[6];
  wire signed [2*DATA_WIDTH-1:0] p7 = weights[7] * patch[7];
  wire signed [2*DATA_WIDTH-1:0] p8 = weights[8] * patch[8];

  wire signed [ACCUM_WIDTH-1:0] sum_01       = p0 + p1;
  wire signed [ACCUM_WIDTH-1:0] sum_23       = p2 + p3;
  wire signed [ACCUM_WIDTH-1:0] sum_45       = p4 + p5;
  wire signed [ACCUM_WIDTH-1:0] sum_67       = p6 + p7;
  wire signed [ACCUM_WIDTH-1:0] sum_0123     = sum_01 + sum_23;
  wire signed [ACCUM_WIDTH-1:0] sum_4567     = sum_45 + sum_67;
  wire signed [ACCUM_WIDTH-1:0] sum_01234567 = sum_0123 + sum_4567;
  wire signed [ACCUM_WIDTH-1:0] sum_all      = sum_01234567 + p8;

  // ---------------------------------------------------------------------------
  // control and accumulator
  // ---------------------------------------------------------------------------
  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      state          <= S_IDLE;
      accum          <= {ACCUM_WIDTH{1'b0}};
      done_o         <= 1'b0;
      busy_o         <= 1'b0;
      result_valid_o <= 1'b0;
    end else begin
      done_o         <= 1'b0;
      result_valid_o <= 1'b0;
      case (state)
        S_IDLE: begin
          busy_o <= 1'b0;
          if (clear_accum_i)
            accum <= {ACCUM_WIDTH{1'b0}};
          if (patch_full) begin
            state  <= S_MULTIPLY;
            busy_o <= 1'b1;
          end
        end
        S_MULTIPLY: state <= S_ADD_TREE;  // products settle
        S_ADD_TREE: begin
          accum <= accum + sum_all;
          state <= S_OUTPUT;
        end
        default: begin  // S_OUTPUT
          done_o         <= 1'b1;
          result_valid_o <= 1'b1;
          busy_o         <= 1'b0;
          state          <= S_IDLE;
        end
      endcase
    end
  end

  assign result_o = accum;

endmodule
