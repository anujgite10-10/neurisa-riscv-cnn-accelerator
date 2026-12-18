// =============================================================================
// NeurISA - CNN layer controller
// =============================================================================
// Runs one 3x3 convolution layer on the conv / activation / pool engines:
//
//   for each output channel oc, for each output position (row-major):
//     acc = sum over input channels ic of  conv3x3(weights[oc][ic], patch[ic])
//     y   = act( sat8((acc + bias[oc]) >>> shift) )
//     out[oc][pos] = y                 (pooling off)
//     out[oc][pos] = pool2x2(y, ...)   (pooling on: four conv outputs per pooled output)
//
// Valid convolution only (no padding); stride 1..3 (0 is treated as 1).
// Buffer layouts, all INT8, byte-addressed:
//   weights  [oc][ic][kr][kc]   features [ic][row][col]   outputs [oc][row][col]
// Weight and feature reads have a fixed one-cycle latency (synchronous RAM).
// With one input channel, a kernel is loaded once per output channel and reused
// for every position; with several, each (position, ic) reloads its 9 weights.
// =============================================================================
`timescale 1ns / 1ps

module cnn_controller #(
  parameter AW = 16  // buffer byte-address width
) (
  input  wire          clk_i,
  input  wire          rstn_i,             // asynchronous reset, active low
  // layer configuration (stable while busy)
  input  wire          cfg_start_i,        // single-cycle start pulse
  input  wire [7:0]    cfg_input_h_i,
  input  wire [7:0]    cfg_input_w_i,
  input  wire [7:0]    cfg_input_ch_i,
  input  wire [7:0]    cfg_output_ch_i,
  input  wire [1:0]    cfg_stride_i,
  input  wire          cfg_pool_en_i,
  input  wire [4:0]    cfg_shift_i,        // output requantisation shift
  input  wire [31:0]   bias_i,             // bias of output channel oc_o
  // status
  output reg           busy_o,
  output reg           done_o,             // single-cycle pulse at the end of the layer
  output wire [7:0]    oc_o,               // current output channel
  output reg  [31:0]   perf_cycles_o,      // cycles of the current / last layer
  output reg  [31:0]   perf_ops_o,         // 18 per 3x3 patch and input channel (9 MAC)
  // weight buffer read port
  output wire [AW-1:0] w_addr_o,
  input  wire [7:0]    w_data_i,
  // feature buffer read port
  output wire [AW-1:0] f_addr_o,
  input  wire [7:0]    f_data_i,
  // output buffer write port
  output reg           o_we_o,
  output reg  [AW-1:0] o_addr_o,
  output reg  [7:0]    o_data_o,
  // convolution engine
  output reg           conv_start_o,
  output reg           conv_clear_accum_o,
  output reg  [7:0]    conv_weight_data_o,
  output reg           conv_weight_valid_o,
  output reg  [3:0]    conv_weight_addr_o,
  output reg  [7:0]    conv_pixel_data_o,
  output reg           conv_pixel_valid_o,
  output reg  [1:0]    conv_pixel_row_o,
  output reg  [1:0]    conv_pixel_col_o,
  input  wire [31:0]   conv_result_i,
  input  wire          conv_result_valid_i,
  // activation unit
  output reg  [31:0]   act_data_o,
  output reg           act_valid_o,
  input  wire [31:0]   act_data_i,
  input  wire          act_valid_i,
  // pooling engine
  output reg           pool_start_o,
  output reg  [7:0]    pool_pixel_data_o,
  output reg           pool_pixel_valid_o,
  input  wire [7:0]    pool_result_i,
  input  wire          pool_result_valid_i
);

  localparam [3:0] S_IDLE      = 4'd0,
                   S_POS       = 4'd1,   // set up one conv output position
                   S_LOAD_W    = 4'd2,   // stream 9 weights into the conv engine
                   S_LOAD_P    = 4'd3,   // stream the 3x3 input patch
                   S_WAIT_CONV = 4'd4,
                   S_REQUANT   = 4'd5,   // bias, shift, saturate to INT8
                   S_WAIT_ACT  = 4'd6,
                   S_WAIT_POOL = 4'd7,
                   S_WRITE     = 4'd8,
                   S_NEXT      = 4'd9,   // advance position / channel
                   S_DONE      = 4'd10;

  reg [3:0] state;

  // ---------------------------------------------------------------------------
  // derived configuration
  // ---------------------------------------------------------------------------
  wire [1:0]    stride = (cfg_stride_i == 2'd0) ? 2'd1 : cfg_stride_i;
  wire [AW-1:0] kset   = cfg_input_ch_i * 4'd9;          // weight bytes per output channel
  wire [AW-1:0] plane  = cfg_input_h_i * cfg_input_w_i;  // feature bytes per input channel
  wire [11:0]   s12    = {10'd0, stride};
  wire [11:0]   ih12   = {4'd0, cfg_input_h_i};
  wire [11:0]   iw12   = {4'd0, cfg_input_w_i};

  // ---------------------------------------------------------------------------
  // position state
  // ---------------------------------------------------------------------------
  reg [7:0]    oc, ic;
  reg [7:0]    prow, pcol;      // output (or pooled output) row / column
  reg [1:0]    sub;             // element {dy, dx} of the 2x2 pooling window
  reg          w_loaded;        // conv engine already holds this channel's kernel
  reg [AW-1:0] w_base_oc;       // weights of (oc, ic = 0)
  reg [AW-1:0] w_base;          // weights of (oc, ic)
  reg [AW-1:0] f_chan;          // features of channel ic
  reg [AW-1:0] rbase0;          // (patch top row) * input width
  reg [AW-1:0] row_base;        // feature address of the patch row being read
  reg [AW-1:0] in_c0;           // patch left column
  reg [AW-1:0] out_idx;
  reg [7:0]    wr_data;

  // conv output coordinates of the current position, and the patch origin
  wire [8:0]    orow     = cfg_pool_en_i ? {prow, sub[1]} : {1'b0, prow};
  wire [8:0]    ocol     = cfg_pool_en_i ? {pcol, sub[0]} : {1'b0, pcol};
  wire [AW-1:0] in_r0_c  = orow * stride;
  wire [AW-1:0] in_c0_c  = ocol * stride;
  wire [AW-1:0] rbase0_c = in_r0_c * cfg_input_w_i;

  // bounds: a conv output (r, c) exists if r*S + 3 <= H and c*S + 3 <= W;
  // pooled output (pr, pc) needs conv output (2pr+1, 2pc+1)
  wire [11:0] next_col_need = cfg_pool_en_i ? (({3'd0, pcol, 1'b0} + 12'd3) * s12 + 12'd3)
                                            : (({4'd0, pcol} + 12'd1) * s12 + 12'd3);
  wire [11:0] next_row_need = cfg_pool_en_i ? (({3'd0, prow, 1'b0} + 12'd3) * s12 + 12'd3)
                                            : (({4'd0, prow} + 12'd1) * s12 + 12'd3);
  wire        next_col_ok   = (next_col_need <= iw12);
  wire        next_row_ok   = (next_row_need <= ih12);
  wire        first_ok      = cfg_pool_en_i ? (((s12 + 12'd3) <= ih12) && ((s12 + 12'd3) <= iw12))
                                            : ((cfg_input_h_i >= 8'd3) && (cfg_input_w_i >= 8'd3));
  wire        cfg_ok        = first_ok && (cfg_input_ch_i != 8'd0) && (cfg_output_ch_i != 8'd0);

  // ---------------------------------------------------------------------------
  // streaming reads: request tap req_k now, data arrives next cycle
  // ---------------------------------------------------------------------------
  reg [3:0] req_k;
  reg [1:0] kr_req, kc_req;
  reg       pend;
  reg [3:0] pend_k;
  reg [1:0] pend_kr, pend_kc;

  assign w_addr_o = w_base + req_k;
  assign f_addr_o = row_base + in_c0 + kc_req;
  assign oc_o     = oc;

  // ---------------------------------------------------------------------------
  // requantisation: sat8((acc + bias) >>> shift)
  // ---------------------------------------------------------------------------
  wire signed [31:0] acc_b = $signed(conv_result_i) + $signed(bias_i);
  wire signed [31:0] acc_s = acc_b >>> cfg_shift_i;
  wire        [7:0]  acc_q = (acc_s > 32'sd127)  ? 8'h7F :
                             (acc_s < -32'sd128) ? 8'h80 : acc_s[7:0];

  // ---------------------------------------------------------------------------
  // controller
  // ---------------------------------------------------------------------------
  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      state               <= S_IDLE;
      busy_o              <= 1'b0;
      done_o              <= 1'b0;
      perf_cycles_o       <= 32'd0;
      perf_ops_o          <= 32'd0;
      oc                  <= 8'd0;
      ic                  <= 8'd0;
      prow                <= 8'd0;
      pcol                <= 8'd0;
      sub                 <= 2'd0;
      w_loaded            <= 1'b0;
      w_base_oc           <= {AW{1'b0}};
      w_base              <= {AW{1'b0}};
      f_chan              <= {AW{1'b0}};
      rbase0              <= {AW{1'b0}};
      row_base            <= {AW{1'b0}};
      in_c0               <= {AW{1'b0}};
      out_idx             <= {AW{1'b0}};
      wr_data             <= 8'd0;
      req_k               <= 4'd0;
      kr_req              <= 2'd0;
      kc_req              <= 2'd0;
      pend                <= 1'b0;
      pend_k              <= 4'd0;
      pend_kr             <= 2'd0;
      pend_kc             <= 2'd0;
      o_we_o              <= 1'b0;
      o_addr_o            <= {AW{1'b0}};
      o_data_o            <= 8'd0;
      conv_start_o        <= 1'b0;
      conv_clear_accum_o  <= 1'b0;
      conv_weight_data_o  <= 8'd0;
      conv_weight_valid_o <= 1'b0;
      conv_weight_addr_o  <= 4'd0;
      conv_pixel_data_o   <= 8'd0;
      conv_pixel_valid_o  <= 1'b0;
      conv_pixel_row_o    <= 2'd0;
      conv_pixel_col_o    <= 2'd0;
      act_data_o          <= 32'd0;
      act_valid_o         <= 1'b0;
      pool_start_o        <= 1'b0;
      pool_pixel_data_o   <= 8'd0;
      pool_pixel_valid_o  <= 1'b0;
    end else begin
      // single-cycle pulses
      done_o              <= 1'b0;
      o_we_o              <= 1'b0;
      conv_start_o        <= 1'b0;
      conv_clear_accum_o  <= 1'b0;
      conv_weight_valid_o <= 1'b0;
      conv_pixel_valid_o  <= 1'b0;
      act_valid_o         <= 1'b0;
      pool_start_o        <= 1'b0;
      pool_pixel_valid_o  <= 1'b0;

      if (busy_o)
        perf_cycles_o <= perf_cycles_o + 32'd1;

      case (state)

        S_IDLE: begin
          if (cfg_start_i) begin
            perf_cycles_o <= 32'd0;
            perf_ops_o    <= 32'd0;
            oc            <= 8'd0;
            prow          <= 8'd0;
            pcol          <= 8'd0;
            sub           <= 2'd0;
            w_loaded      <= 1'b0;
            w_base_oc     <= {AW{1'b0}};
            out_idx       <= {AW{1'b0}};
            conv_start_o  <= 1'b1;  // reset the engines' input counters
            pool_start_o  <= 1'b1;
            if (cfg_ok) begin
              busy_o <= 1'b1;
              state  <= S_POS;
            end else begin
              state  <= S_DONE;     // nothing to compute
            end
          end
        end

        S_POS: begin
          in_c0              <= in_c0_c;
          rbase0             <= rbase0_c;
          ic                 <= 8'd0;
          f_chan             <= {AW{1'b0}};
          w_base             <= w_base_oc;
          conv_clear_accum_o <= 1'b1;
          req_k              <= 4'd0;
          kr_req             <= 2'd0;
          kc_req             <= 2'd0;
          pend               <= 1'b0;
          if ((cfg_input_ch_i == 8'd1) && w_loaded) begin
            row_base <= rbase0_c;  // kernel already in the engine
            state    <= S_LOAD_P;
          end else begin
            state    <= S_LOAD_W;
          end
        end

        S_LOAD_W: begin
          pend <= 1'b0;
          if (req_k < 4'd9) begin
            req_k  <= req_k + 4'd1;
            pend   <= 1'b1;
            pend_k <= req_k;
          end
          if (pend) begin
            conv_weight_valid_o <= 1'b1;
            conv_weight_addr_o  <= pend_k;
            conv_weight_data_o  <= w_data_i;
            if (pend_k == 4'd8) begin
              w_loaded <= 1'b1;
              req_k    <= 4'd0;
              kr_req   <= 2'd0;
              kc_req   <= 2'd0;
              pend     <= 1'b0;
              row_base <= f_chan + rbase0;
              state    <= S_LOAD_P;
            end
          end
        end

        S_LOAD_P: begin
          pend <= 1'b0;
          if (req_k < 4'd9) begin
            req_k   <= req_k + 4'd1;
            pend    <= 1'b1;
            pend_k  <= req_k;
            pend_kr <= kr_req;
            pend_kc <= kc_req;
            if (kc_req == 2'd2) begin
              kc_req   <= 2'd0;
              kr_req   <= kr_req + 2'd1;
              row_base <= row_base + cfg_input_w_i;
            end else begin
              kc_req   <= kc_req + 2'd1;
            end
          end
          if (pend) begin
            conv_pixel_valid_o <= 1'b1;
            conv_pixel_row_o   <= pend_kr;
            conv_pixel_col_o   <= pend_kc;
            conv_pixel_data_o  <= f_data_i;
            if (pend_k == 4'd8) begin
              pend  <= 1'b0;
              state <= S_WAIT_CONV;
            end
          end
        end

        S_WAIT_CONV: begin
          if (conv_result_valid_i) begin
            perf_ops_o <= perf_ops_o + 32'd18;
            if ((ic + 8'd1) < cfg_input_ch_i) begin  // next input channel
              ic     <= ic + 8'd1;
              w_base <= w_base + 4'd9;
              f_chan <= f_chan + plane;
              req_k  <= 4'd0;
              pend   <= 1'b0;
              state  <= S_LOAD_W;
            end else begin
              state  <= S_REQUANT;
            end
          end
        end

        S_REQUANT: begin
          act_data_o  <= {{24{acc_q[7]}}, acc_q};
          act_valid_o <= 1'b1;
          state       <= S_WAIT_ACT;
        end

        S_WAIT_ACT: begin
          if (act_valid_i) begin
            if (cfg_pool_en_i) begin
              pool_pixel_data_o  <= act_data_i[7:0];
              pool_pixel_valid_o <= 1'b1;
              if (sub == 2'd3) begin
                state <= S_WAIT_POOL;
              end else begin
                sub   <= sub + 2'd1;   // next conv output of the window
                state <= S_POS;
              end
            end else begin
              wr_data <= act_data_i[7:0];
              state   <= S_WRITE;
            end
          end
        end

        S_WAIT_POOL: begin
          if (pool_result_valid_i) begin
            wr_data <= pool_result_i;
            state   <= S_WRITE;
          end
        end

        S_WRITE: begin
          o_we_o   <= 1'b1;
          o_addr_o <= out_idx;
          o_data_o <= wr_data;
          out_idx  <= out_idx + 1'b1;
          state    <= S_NEXT;
        end

        S_NEXT: begin
          sub   <= 2'd0;
          state <= S_POS;
          if (next_col_ok) begin
            pcol <= pcol + 8'd1;
          end else begin
            pcol <= 8'd0;
            if (next_row_ok) begin
              prow <= prow + 8'd1;
            end else begin
              prow <= 8'd0;
              if ((oc + 8'd1) < cfg_output_ch_i) begin
                oc        <= oc + 8'd1;
                w_base_oc <= w_base_oc + kset;
                w_loaded  <= 1'b0;
              end else begin
                state     <= S_DONE;
              end
            end
          end
        end

        S_DONE: begin
          busy_o <= 1'b0;
          done_o <= 1'b1;
          state  <= S_IDLE;
        end

        default: state <= S_IDLE;

      endcase
    end
  end

endmodule
