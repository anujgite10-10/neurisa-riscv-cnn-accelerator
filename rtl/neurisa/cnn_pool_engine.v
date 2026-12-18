// =============================================================================
// NeurISA - 2x2 pooling engine (max or average)
// =============================================================================
// Collects four INT8 pixels of a 2x2 window, one per pixel_valid_i, then
// outputs their maximum (mode_i = 0) or their average rounded toward minus
// infinity (mode_i = 1). result_valid_o pulses 3 cycles after the fourth pixel.
// =============================================================================
`timescale 1ns / 1ps

module cnn_pool_engine #(
  parameter DATA_WIDTH = 8
) (
  input  wire                  clk_i,
  input  wire                  rstn_i,          // asynchronous reset, active low
  // control
  input  wire                  start_i,         // restart window collection
  input  wire                  mode_i,          // 0 = max-pool, 1 = average-pool
  output reg                   done_o,
  output reg                   busy_o,
  // window pixels, loaded sequentially
  input  wire [DATA_WIDTH-1:0] pixel_data_i,
  input  wire                  pixel_valid_i,
  // result
  output reg  [DATA_WIDTH-1:0] result_o,
  output reg                   result_valid_o
);

  localparam [1:0] S_IDLE    = 2'd0,
                   S_COMPUTE = 2'd1,
                   S_OUTPUT  = 2'd2;

  reg signed [DATA_WIDTH-1:0] pixel_buf [0:3];
  reg        [1:0]            pixel_count;
  reg                         buf_full;
  reg        [1:0]            state;

  integer i;

  // ---------------------------------------------------------------------------
  // window buffer
  // ---------------------------------------------------------------------------
  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (i = 0; i < 4; i = i + 1)
        pixel_buf[i] <= {DATA_WIDTH{1'b0}};
      pixel_count <= 2'd0;
      buf_full    <= 1'b0;
    end else begin
      buf_full <= 1'b0;
      if (start_i)
        pixel_count <= 2'd0;
      if (pixel_valid_i) begin
        pixel_buf[pixel_count] <= pixel_data_i;
        pixel_count            <= pixel_count + 2'd1;
        if (pixel_count == 2'd3) begin
          buf_full    <= 1'b1;
          pixel_count <= 2'd0;
        end
      end
    end
  end

  // ---------------------------------------------------------------------------
  // max and average of the window
  // ---------------------------------------------------------------------------
  wire signed [DATA_WIDTH-1:0] max_01  = (pixel_buf[0] >= pixel_buf[1]) ? pixel_buf[0] : pixel_buf[1];
  wire signed [DATA_WIDTH-1:0] max_23  = (pixel_buf[2] >= pixel_buf[3]) ? pixel_buf[2] : pixel_buf[3];
  wire signed [DATA_WIDTH-1:0] max_all = (max_01 >= max_23) ? max_01 : max_23;

  wire signed [DATA_WIDTH+1:0] avg_sum = pixel_buf[0] + pixel_buf[1] + pixel_buf[2] + pixel_buf[3];
  wire        [DATA_WIDTH-1:0] avg_val = avg_sum[DATA_WIDTH+1:2];  // divide by 4

  // ---------------------------------------------------------------------------
  // control
  // ---------------------------------------------------------------------------
  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      state          <= S_IDLE;
      done_o         <= 1'b0;
      busy_o         <= 1'b0;
      result_o       <= {DATA_WIDTH{1'b0}};
      result_valid_o <= 1'b0;
    end else begin
      done_o         <= 1'b0;
      result_valid_o <= 1'b0;
      case (state)
        S_IDLE: begin
          busy_o <= 1'b0;
          if (buf_full) begin
            state  <= S_COMPUTE;
            busy_o <= 1'b1;
          end
        end
        S_COMPUTE: begin
          result_o <= mode_i ? avg_val : max_all;
          state    <= S_OUTPUT;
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

endmodule
