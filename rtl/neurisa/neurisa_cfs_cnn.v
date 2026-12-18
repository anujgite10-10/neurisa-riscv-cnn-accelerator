// =============================================================================
// NeurISA - CNN accelerator for NEORV32's Custom Functions Subsystem (CFS)
// =============================================================================
// Memory-mapped 3x3 convolution accelerator: the CPU loads weights, biases and
// an input feature map into local buffers, configures a layer, starts it, and
// reads back the INT8 output feature map. Inside: cnn_controller driving the
// conv engine (9 MACs), the activation unit and the 2x2 pooling engine.
//
// Bus: word accesses only; ACK one cycle after the request; read data is zero
// outside the acknowledge cycle (NEORV32 ORs the responses of all devices).
//
// Register map (byte offset in the CFS window, NEORV32 base 0xFFEB0000):
//   0x00 CTRL      r/w [0] START (write 1; reads 0)  [1] RESET (engine + buffer pointers)
//                      [3:2] ACT 00 ReLU, 01 leaky ReLU, 1x none  [4] POOL_EN
//                      [5] POOL_MODE 0 max, 1 average  [6] IRQ_EN
//   0x04 STATUS    r   [0] BUSY  [1] DONE (cleared by START, RESET or a write to STATUS)
//   0x08 IH        r/w input height       0x0C IW  r/w input width
//   0x10 IC        r/w input channels     0x14 OC  r/w output channels
//   0x18 KS        r   kernel size, always 3
//   0x1C STRIDE    r/w [1:0] stride 1..3 (0 = 1)  [2] padding (stored, not implemented)
//   0x20 PERF_CYC  r   cycles of the last layer
//   0x24 PERF_OPS  r   operations of the last layer (18 per 3x3 patch and input channel)
//   0x28 WDATA     w   4 packed INT8 weights  -> weight buffer at WADDR, WADDR += 4
//   0x2C FDATA     w   4 packed INT8 features -> feature buffer at FADDR, FADDR += 4
//   0x30 RESULT    r   4 packed INT8 outputs from output word RADDR, RADDR += 1
//   0x34 RADDR     r/w output read pointer (word index)
//   0x38 QUANT     r/w [4:0] output shift: y = sat8((acc + bias) >>> shift), reset value 8
//   0x3C BDATA     w   INT32 bias -> bias[BADDR], BADDR += 1
//   0x40 WADDR     r/w weight write pointer (byte address, multiple of 4)
//   0x44 FADDR     r/w feature write pointer (byte address, multiple of 4)
//   0x48 BADDR     r/w bias write pointer (index)
// Buffer layouts (INT8, byte-addressed): weights [oc][ic][3][3],
// features [ic][row][col], outputs [oc][row][col] (pooled if POOL_EN).
// =============================================================================
`timescale 1ns / 1ps

module neurisa_cfs_cnn #(
  parameter WBUF_BYTES = 4096,  // weight buffer
  parameter FBUF_BYTES = 8192,  // input feature map buffer
  parameter OBUF_BYTES = 8192,  // output feature map buffer
  parameter BIAS_WORDS = 64     // biases (one per output channel)
) (
  input  wire        clk_i,
  input  wire        rstn_i,       // asynchronous reset, active low
  // CFS bus
  input  wire        bus_req_i,    // request strobe, single cycle
  input  wire        bus_we_i,     // 1 = write, 0 = read
  input  wire [15:0] bus_addr_i,   // byte address inside the CFS window
  input  wire [31:0] bus_wdata_i,
  output wire [31:0] bus_rdata_o,
  output reg         bus_ack_o,
  // interrupt (NEORV32 FIRQ1), high while DONE and IRQ_EN are set
  output wire        irq_o
);

  localparam AW = 16;
  localparam WW = $clog2(WBUF_BYTES / 4);  // word-index widths
  localparam FW = $clog2(FBUF_BYTES / 4);
  localparam OW = $clog2(OBUF_BYTES / 4);
  localparam BW = $clog2(BIAS_WORDS);

  localparam [5:0] R_CTRL     = 6'h00, R_STATUS   = 6'h01, R_IH     = 6'h02, R_IW     = 6'h03,
                   R_IC       = 6'h04, R_OC       = 6'h05, R_KS     = 6'h06, R_STRIDE = 6'h07,
                   R_PERF_CYC = 6'h08, R_PERF_OPS = 6'h09, R_WDATA  = 6'h0A, R_FDATA  = 6'h0B,
                   R_RESULT   = 6'h0C, R_RADDR    = 6'h0D, R_QUANT  = 6'h0E, R_BDATA  = 6'h0F,
                   R_WADDR    = 6'h10, R_FADDR    = 6'h11, R_BADDR  = 6'h12;

  // ---------------------------------------------------------------------------
  // registers
  // ---------------------------------------------------------------------------
  reg          ctrl_reset, ctrl_pool_en, ctrl_pool_mode, ctrl_irq_en;
  reg [1:0]    ctrl_act;
  reg [7:0]    cfg_ih, cfg_iw, cfg_ic, cfg_oc;
  reg [1:0]    cfg_stride;
  reg          cfg_pad;
  reg [4:0]    cfg_shift;
  reg [AW-1:0] wptr, fptr, rptr, bptr;
  reg          start_q, done_flag;
  reg [31:0]   rdata_q;
  reg          rd_res_q;
  reg          eng_rstn_q;

  wire          busy, done_pulse;
  wire [31:0]   perf_cyc, perf_ops;
  wire [7:0]    oc_cur;
  wire [AW-1:0] w_addr, f_addr, o_addr;
  wire [7:0]    o_data;
  wire          o_we;

  wire       reg_sel = (bus_addr_i[15:8] == 8'h00);
  wire [5:0] widx    = bus_addr_i[7:2];
  wire       wr      = bus_req_i &  bus_we_i & reg_sel;
  wire       rd      = bus_req_i & ~bus_we_i & reg_sel;

  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      bus_ack_o      <= 1'b0;
      rdata_q        <= 32'd0;
      rd_res_q       <= 1'b0;
      ctrl_reset     <= 1'b0;
      ctrl_act       <= 2'b00;
      ctrl_pool_en   <= 1'b0;
      ctrl_pool_mode <= 1'b0;
      ctrl_irq_en    <= 1'b0;
      cfg_ih         <= 8'd0;
      cfg_iw         <= 8'd0;
      cfg_ic         <= 8'd0;
      cfg_oc         <= 8'd0;
      cfg_stride     <= 2'd1;
      cfg_pad        <= 1'b0;
      cfg_shift      <= 5'd8;
      wptr           <= {AW{1'b0}};
      fptr           <= {AW{1'b0}};
      rptr           <= {AW{1'b0}};
      bptr           <= {AW{1'b0}};
      start_q        <= 1'b0;
      done_flag      <= 1'b0;
    end else begin
      bus_ack_o <= bus_req_i;
      rdata_q   <= 32'd0;
      rd_res_q  <= 1'b0;
      start_q   <= 1'b0;
      if (done_pulse)
        done_flag <= 1'b1;

      if (wr) begin
        case (widx)
          R_CTRL: begin
            ctrl_reset     <= bus_wdata_i[1];
            ctrl_act       <= bus_wdata_i[3:2];
            ctrl_pool_en   <= bus_wdata_i[4];
            ctrl_pool_mode <= bus_wdata_i[5];
            ctrl_irq_en    <= bus_wdata_i[6];
            if (bus_wdata_i[1]) begin           // RESET
              wptr      <= {AW{1'b0}};
              fptr      <= {AW{1'b0}};
              rptr      <= {AW{1'b0}};
              bptr      <= {AW{1'b0}};
              done_flag <= 1'b0;
            end else if (bus_wdata_i[0] && !busy) begin  // START
              start_q   <= 1'b1;
              done_flag <= 1'b0;
            end
          end
          R_STATUS: done_flag  <= 1'b0;
          R_IH:     cfg_ih     <= bus_wdata_i[7:0];
          R_IW:     cfg_iw     <= bus_wdata_i[7:0];
          R_IC:     cfg_ic     <= bus_wdata_i[7:0];
          R_OC:     cfg_oc     <= bus_wdata_i[7:0];
          R_STRIDE: begin
            cfg_stride <= bus_wdata_i[1:0];
            cfg_pad    <= bus_wdata_i[2];
          end
          R_WDATA:  wptr       <= wptr + 16'd4;
          R_FDATA:  fptr       <= fptr + 16'd4;
          R_RADDR:  rptr       <= bus_wdata_i[AW-1:0];
          R_QUANT:  cfg_shift  <= bus_wdata_i[4:0];
          R_BDATA:  bptr       <= bptr + 16'd1;
          R_WADDR:  wptr       <= bus_wdata_i[AW-1:0];
          R_FADDR:  fptr       <= bus_wdata_i[AW-1:0];
          R_BADDR:  bptr       <= bus_wdata_i[AW-1:0];
          default: ;
        endcase
      end

      if (rd) begin
        case (widx)
          R_CTRL:     rdata_q <= {25'd0, ctrl_irq_en, ctrl_pool_mode, ctrl_pool_en, ctrl_act, ctrl_reset, 1'b0};
          R_STATUS:   rdata_q <= {30'd0, done_flag, busy};
          R_IH:       rdata_q <= {24'd0, cfg_ih};
          R_IW:       rdata_q <= {24'd0, cfg_iw};
          R_IC:       rdata_q <= {24'd0, cfg_ic};
          R_OC:       rdata_q <= {24'd0, cfg_oc};
          R_KS:       rdata_q <= 32'd3;
          R_STRIDE:   rdata_q <= {29'd0, cfg_pad, cfg_stride};
          R_PERF_CYC: rdata_q <= perf_cyc;
          R_PERF_OPS: rdata_q <= perf_ops;
          R_RESULT: begin                     // data comes from the output buffer
            rd_res_q <= 1'b1;
            rptr     <= rptr + 16'd1;
          end
          R_RADDR:    rdata_q <= {16'd0, rptr};
          R_QUANT:    rdata_q <= {27'd0, cfg_shift};
          R_WADDR:    rdata_q <= {16'd0, wptr};
          R_FADDR:    rdata_q <= {16'd0, fptr};
          R_BADDR:    rdata_q <= {16'd0, bptr};
          default:    rdata_q <= 32'd0;
        endcase
      end
    end
  end

  // engines are held in reset while CTRL.RESET is set
  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i)
      eng_rstn_q <= 1'b0;
    else
      eng_rstn_q <= ~ctrl_reset;
  end

  assign irq_o = ctrl_irq_en & done_flag;

  // ---------------------------------------------------------------------------
  // buffers (simple dual-port block RAM)
  // ---------------------------------------------------------------------------
  reg [31:0] wbuf [0:WBUF_BYTES/4-1];
  reg [31:0] fbuf [0:FBUF_BYTES/4-1];
  reg [31:0] obuf [0:OBUF_BYTES/4-1];
  reg [31:0] bias [0:BIAS_WORDS-1];
  reg [31:0] wbuf_q, fbuf_q, obuf_q;
  reg [1:0]  w_lane_q, f_lane_q;

  integer i;
  initial begin
    for (i = 0; i < WBUF_BYTES/4; i = i + 1) wbuf[i] = 32'd0;
    for (i = 0; i < FBUF_BYTES/4; i = i + 1) fbuf[i] = 32'd0;
    for (i = 0; i < OBUF_BYTES/4; i = i + 1) obuf[i] = 32'd0;
    for (i = 0; i < BIAS_WORDS;   i = i + 1) bias[i] = 32'd0;
  end

  // weights: CPU writes words, controller reads bytes
  always @(posedge clk_i) begin
    if (wr && (widx == R_WDATA))
      wbuf[wptr[WW+1:2]] <= bus_wdata_i;
    wbuf_q   <= wbuf[w_addr[WW+1:2]];
    w_lane_q <= w_addr[1:0];
  end

  // features: CPU writes words, controller reads bytes
  always @(posedge clk_i) begin
    if (wr && (widx == R_FDATA))
      fbuf[fptr[FW+1:2]] <= bus_wdata_i;
    fbuf_q   <= fbuf[f_addr[FW+1:2]];
    f_lane_q <= f_addr[1:0];
  end

  // outputs: controller writes bytes, CPU reads words
  wire [3:0] o_be = 4'b0001 << o_addr[1:0];
  integer b;
  always @(posedge clk_i) begin
    for (b = 0; b < 4; b = b + 1)
      if (o_we && o_be[b])
        obuf[o_addr[OW+1:2]][8*b +: 8] <= o_data;
    obuf_q <= obuf[rptr[OW-1:0]];
  end

  // biases: CPU writes, controller reads the current output channel's entry
  always @(posedge clk_i) begin
    if (wr && (widx == R_BDATA))
      bias[bptr[BW-1:0]] <= bus_wdata_i;
  end

  wire [31:0] w_word   = wbuf_q >> {w_lane_q, 3'b000};  // byte lane select
  wire [31:0] f_word   = fbuf_q >> {f_lane_q, 3'b000};
  wire [7:0]  w_byte   = w_word[7:0];
  wire [7:0]  f_byte   = f_word[7:0];
  wire [31:0] bias_cur = bias[oc_cur[BW-1:0]];

  assign bus_rdata_o = rd_res_q ? obuf_q : rdata_q;

  // ---------------------------------------------------------------------------
  // layer controller and engines
  // ---------------------------------------------------------------------------
  wire        conv_start, conv_clear, conv_wvalid, conv_pvalid, conv_rvalid;
  wire [7:0]  conv_wdata, conv_pdata;
  wire [3:0]  conv_waddr;
  wire [1:0]  conv_prow, conv_pcol;
  wire [31:0] conv_result;
  wire [31:0] act_in, act_out;
  wire        act_in_valid, act_out_valid;
  wire        pool_start, pool_pvalid, pool_rvalid;
  wire [7:0]  pool_pdata, pool_result;

  cnn_controller #(
    .AW (AW)
  ) controller_inst (
    .clk_i               (clk_i),
    .rstn_i              (eng_rstn_q),
    .cfg_start_i         (start_q),
    .cfg_input_h_i       (cfg_ih),
    .cfg_input_w_i       (cfg_iw),
    .cfg_input_ch_i      (cfg_ic),
    .cfg_output_ch_i     (cfg_oc),
    .cfg_stride_i        (cfg_stride),
    .cfg_pool_en_i       (ctrl_pool_en),
    .cfg_shift_i         (cfg_shift),
    .bias_i              (bias_cur),
    .busy_o              (busy),
    .done_o              (done_pulse),
    .oc_o                (oc_cur),
    .perf_cycles_o       (perf_cyc),
    .perf_ops_o          (perf_ops),
    .w_addr_o            (w_addr),
    .w_data_i            (w_byte),
    .f_addr_o            (f_addr),
    .f_data_i            (f_byte),
    .o_we_o              (o_we),
    .o_addr_o            (o_addr),
    .o_data_o            (o_data),
    .conv_start_o        (conv_start),
    .conv_clear_accum_o  (conv_clear),
    .conv_weight_data_o  (conv_wdata),
    .conv_weight_valid_o (conv_wvalid),
    .conv_weight_addr_o  (conv_waddr),
    .conv_pixel_data_o   (conv_pdata),
    .conv_pixel_valid_o  (conv_pvalid),
    .conv_pixel_row_o    (conv_prow),
    .conv_pixel_col_o    (conv_pcol),
    .conv_result_i       (conv_result),
    .conv_result_valid_i (conv_rvalid),
    .act_data_o          (act_in),
    .act_valid_o         (act_in_valid),
    .act_data_i          (act_out),
    .act_valid_i         (act_out_valid),
    .pool_start_o        (pool_start),
    .pool_pixel_data_o   (pool_pdata),
    .pool_pixel_valid_o  (pool_pvalid),
    .pool_result_i       (pool_result),
    .pool_result_valid_i (pool_rvalid)
  );

  cnn_conv_engine conv_inst (
    .clk_i          (clk_i),
    .rstn_i         (eng_rstn_q),
    .start_i        (conv_start),
    .clear_accum_i  (conv_clear),
    .done_o         (),
    .busy_o         (),
    .weight_data_i  (conv_wdata),
    .weight_valid_i (conv_wvalid),
    .weight_addr_i  (conv_waddr),
    .pixel_data_i   (conv_pdata),
    .pixel_valid_i  (conv_pvalid),
    .pixel_row_i    (conv_prow),
    .pixel_col_i    (conv_pcol),
    .result_o       (conv_result),
    .result_valid_o (conv_rvalid)
  );

  cnn_activation act_inst (
    .clk_i    (clk_i),
    .rstn_i   (eng_rstn_q),
    .mode_i   (ctrl_act),
    .packed_i (1'b0),          // scalar path: the controller sends one value at a time
    .data_i   (act_in),
    .valid_i  (act_in_valid),
    .data_o   (act_out),
    .valid_o  (act_out_valid)
  );

  cnn_pool_engine pool_inst (
    .clk_i          (clk_i),
    .rstn_i         (eng_rstn_q),
    .start_i        (pool_start),
    .mode_i         (ctrl_pool_mode),
    .done_o         (),
    .busy_o         (),
    .pixel_data_i   (pool_pdata),
    .pixel_valid_i  (pool_pvalid),
    .result_o       (pool_result),
    .result_valid_o (pool_rvalid)
  );

endmodule
