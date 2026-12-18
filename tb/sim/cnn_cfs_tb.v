// =============================================================================
// NeurISA - self-checking testbench for the CNN accelerator (neurisa_cfs_cnn)
// =============================================================================
// Part A: register interface (the nine checks of the original VHDL testbench).
// Part B: complete layers through the bus - load weights, biases and features,
//         configure, start, wait for DONE, read the output feature map - and
//         compare every output byte and the operation counter with a
//         behavioural reference model. Directed layers first, then random ones.
// Runs in Vivado xsim (see vivado/sim.tcl) and in Icarus Verilog:
//   iverilog -g2005 -o cnn_cfs_tb tb/sim/cnn_cfs_tb.v rtl/neurisa/*.v && vvp cnn_cfs_tb
// =============================================================================
`timescale 1ns / 1ps

module cnn_cfs_tb;

  // ---------------------------------------------------------------------------
  // DUT
  // ---------------------------------------------------------------------------
  reg         clk = 1'b0;
  reg         rstn = 1'b0;
  reg         req = 1'b0, we = 1'b0;
  reg  [15:0] addr = 16'd0;
  reg  [31:0] wdata = 32'd0;
  wire [31:0] rdata;
  wire        ack, irq;

  always #10 clk = ~clk;  // 50 MHz

  neurisa_cfs_cnn dut (
    .clk_i       (clk),
    .rstn_i      (rstn),
    .bus_req_i   (req),
    .bus_we_i    (we),
    .bus_addr_i  (addr),
    .bus_wdata_i (wdata),
    .bus_rdata_o (rdata),
    .bus_ack_o   (ack),
    .irq_o       (irq)
  );

  localparam [15:0] CTRL = 16'h00, STATUS = 16'h04, IH = 16'h08, IW = 16'h0C, IC = 16'h10, OC = 16'h14,
                    KS = 16'h18, STRIDE = 16'h1C, PERF_CYC = 16'h20, PERF_OPS = 16'h24, WDATA = 16'h28,
                    FDATA = 16'h2C, RESULT = 16'h30, RADDR = 16'h34, QUANT = 16'h38, BDATA = 16'h3C;

  integer pass_cnt = 0, fail_cnt = 0;

  // ---------------------------------------------------------------------------
  // bus access: request for one cycle, ACK and data in the next
  // ---------------------------------------------------------------------------
  task bus_write(input [15:0] a, input [31:0] d);
    begin
      @(negedge clk); req = 1'b1; we = 1'b1; addr = a; wdata = d;
      @(negedge clk); req = 1'b0; we = 1'b0;
      if (ack !== 1'b1) begin
        $display("  [FAIL] no ACK for write to 0x%h", a);
        fail_cnt = fail_cnt + 1;
      end
    end
  endtask

  task bus_read(input [15:0] a, output [31:0] d);
    begin
      @(negedge clk); req = 1'b1; we = 1'b0; addr = a;
      @(negedge clk); req = 1'b0;
      if (ack !== 1'b1) begin
        $display("  [FAIL] no ACK for read of 0x%h", a);
        fail_cnt = fail_cnt + 1;
      end
      d = rdata;
    end
  endtask

  task check(input [8*96-1:0] name, input ok);
    begin
      if (ok) begin
        pass_cnt = pass_cnt + 1;
        $display("  [PASS] %0s", name);
      end else begin
        fail_cnt = fail_cnt + 1;
        $display("  [FAIL] %0s", name);
      end
    end
  endtask

  // ---------------------------------------------------------------------------
  // reference model
  // ---------------------------------------------------------------------------
  reg signed [7:0]  w_mem [0:4095];
  reg signed [7:0]  f_mem [0:8191];
  integer           b_mem [0:63];
  reg signed [7:0]  conv_ref [0:16383];  // [oc][r][c] before pooling
  reg signed [7:0]  out_ref  [0:8191];   // expected output buffer bytes

  function integer sat8(input integer v);
    sat8 = (v > 127) ? 127 : ((v < -128) ? -128 : v);
  endfunction

  function integer activate(input integer y, input integer act);
    activate = (act == 0) ? ((y < 0) ? 0 : y) :
               (act == 1) ? ((y < 0) ? (y >>> 3) : y) : y;
  endfunction

  integer seed = 20261218;
  integer z;
  initial begin
    for (z = 0; z < 4096; z = z + 1) w_mem[z] = 8'sd0;
    for (z = 0; z < 8192; z = z + 1) f_mem[z] = 8'sd0;
  end

  function integer rnd(input integer lo, input integer hi);  // uniform in [lo, hi]
    integer r;
    begin
      r = $random(seed);
      if (r < 0) r = -r;
      rnd = lo + (r % (hi - lo + 1));
    end
  endfunction

  // run one layer on the DUT and compare it with the model;
  // returns via globals: n_out (expected output bytes)
  integer n_out;

  task run_layer(input integer ih, input integer iw, input integer icn, input integer ocn,
                 input integer s, input integer pool, input integer pmode, input integer act,
                 input integer shift, input integer data_kind);
    integer oh, ow, ph, pw, o, r, c, k, kr, kc, acc, y, i, nw, nf, nbad, v0, v1, v2, v3, m;
    integer expect_ops, n_conv;
    reg [31:0] d;
    reg [8*96-1:0] label;
    begin
      // ---- data ----
      nw = ocn * icn * 9;
      nf = icn * ih * iw;
      for (i = 0; i < nw; i = i + 1) w_mem[i] = (data_kind == 1) ? ((i % 3) - 1) : rnd(-128, 127);
      for (i = 0; i < nf; i = i + 1) f_mem[i] = (data_kind == 1) ? (i & 8'h7F) : rnd(-128, 127);
      for (o = 0; o < ocn; o = o + 1)  b_mem[o] = (data_kind == 1) ? 0 : rnd(-4096, 4095);

      // ---- reference ----
      oh = (ih >= 3) ? ((ih - 3) / s + 1) : 0;
      ow = (iw >= 3) ? ((iw - 3) / s + 1) : 0;
      for (o = 0; o < ocn; o = o + 1)
        for (r = 0; r < oh; r = r + 1)
          for (c = 0; c < ow; c = c + 1) begin
            acc = 0;
            for (k = 0; k < icn; k = k + 1)
              for (kr = 0; kr < 3; kr = kr + 1)
                for (kc = 0; kc < 3; kc = kc + 1)
                  acc = acc + w_mem[(o * icn + k) * 9 + kr * 3 + kc] *
                              f_mem[k * ih * iw + (r * s + kr) * iw + (c * s + kc)];
            y = sat8((acc + b_mem[o]) >>> shift);
            conv_ref[(o * oh + r) * ow + c] = activate(y, act);
          end
      if (pool) begin
        ph = oh / 2;
        pw = ow / 2;
        for (o = 0; o < ocn; o = o + 1)
          for (r = 0; r < ph; r = r + 1)
            for (c = 0; c < pw; c = c + 1) begin
              v0 = conv_ref[(o * oh + 2 * r) * ow + 2 * c];
              v1 = conv_ref[(o * oh + 2 * r) * ow + 2 * c + 1];
              v2 = conv_ref[(o * oh + 2 * r + 1) * ow + 2 * c];
              v3 = conv_ref[(o * oh + 2 * r + 1) * ow + 2 * c + 1];
              if (pmode) begin
                m = (v0 + v1 + v2 + v3) >>> 2;
              end else begin
                m = v0;
                if (v1 > m) m = v1;
                if (v2 > m) m = v2;
                if (v3 > m) m = v3;
              end
              out_ref[(o * ph + r) * pw + c] = m;
            end
        n_out  = ocn * ph * pw;
        n_conv = 4 * n_out;
      end else begin
        for (i = 0; i < ocn * oh * ow; i = i + 1) out_ref[i] = conv_ref[i];
        n_out  = ocn * oh * ow;
        n_conv = n_out;
      end
      expect_ops = 18 * n_conv * icn;

      // ---- load ----
      bus_write(CTRL, 32'h2);   // reset engine and buffer pointers
      bus_write(CTRL, 32'h0);
      for (i = 0; i < nw; i = i + 4)
        bus_write(WDATA, {w_mem[i + 3], w_mem[i + 2], w_mem[i + 1], w_mem[i]});
      for (i = 0; i < nf; i = i + 4)
        bus_write(FDATA, {f_mem[i + 3], f_mem[i + 2], f_mem[i + 1], f_mem[i]});
      for (o = 0; o < ocn; o = o + 1)
        bus_write(BDATA, b_mem[o]);
      bus_write(IH, ih);
      bus_write(IW, iw);
      bus_write(IC, icn);
      bus_write(OC, ocn);
      bus_write(STRIDE, s);
      bus_write(QUANT, shift);
      bus_write(CTRL, (act << 2) | (pool << 4) | (pmode << 5));
      bus_write(CTRL, (act << 2) | (pool << 4) | (pmode << 5) | 1);

      // ---- wait for DONE ----
      i = 0;
      d = 32'd0;
      while ((d[1] !== 1'b1) && (i < 200000)) begin
        bus_read(STATUS, d);
        i = i + 1;
      end

      // ---- compare ----
      nbad = 0;
      bus_write(RADDR, 0);
      for (i = 0; i < n_out; i = i + 4) begin
        bus_read(RESULT, d);
        for (k = 0; k < 4; k = k + 1)
          if ((i + k < n_out) && (d[8 * k +: 8] !== out_ref[i + k][7:0])) begin
            if (nbad < 4)
              $display("    out[%0d] = %0d, expected %0d", i + k, $signed(d[8 * k +: 8]), out_ref[i + k]);
            nbad = nbad + 1;
          end
      end
      bus_read(PERF_OPS, d);
      if (d !== expect_ops) begin
        $display("    PERF_OPS = %0d, expected %0d", d, expect_ops);
        nbad = nbad + 1;
      end
      bus_read(PERF_CYC, d);
      $sformat(label, "layer %0dx%0dx%0d->%0d s%0d pool%0d/%0d act%0d >>%0d: %0d outputs, %0d cycles",
               ih, iw, icn, ocn, s, pool, pmode, act, shift, n_out, d);
      check(label, (nbad == 0));
    end
  endtask

  // ---------------------------------------------------------------------------
  // tests
  // ---------------------------------------------------------------------------
  integer t;
  reg [31:0] rd;

  initial begin
    repeat (5) @(negedge clk);
    rstn = 1'b1;
    repeat (3) @(negedge clk);

    $display("========================================");
    $display(" NeurISA CNN accelerator - testbench");
    $display("========================================");
    $display("Part A: register interface");

    bus_write(IH, 32'h1C);       bus_read(IH, rd);     check("IH read-back", rd[7:0] == 8'h1C);
    bus_write(IW, 32'h1C);       bus_read(IW, rd);     check("IW read-back", rd[7:0] == 8'h1C);
    bus_read(KS, rd);                                  check("kernel size fixed at 3", rd == 32'd3);
    bus_write(IH, 4); bus_write(IW, 4); bus_write(IC, 1); bus_write(OC, 2); bus_write(STRIDE, 1);
    begin : cfg_rb
      reg [31:0] a, b, c2;
      bus_read(IH, a); bus_read(IC, b); bus_read(OC, c2);
      check("configuration read-back", (a[7:0] == 4) && (b[7:0] == 1) && (c2[7:0] == 2));
    end
    bus_read(STATUS, rd);                              check("idle before start", rd[0] == 1'b0);
    bus_write(CTRL, 32'h1);      bus_read(STATUS, rd); check("busy after start", rd[0] == 1'b1);
    repeat (2000) @(negedge clk);
    bus_read(STATUS, rd);                              check("done after the layer", rd[1:0] == 2'b10);
    bus_read(PERF_CYC, rd);                            check("cycle counter non-zero", rd != 32'd0);
    @(negedge clk); req = 1'b1; we = 1'b0; addr = STATUS;
    @(negedge clk); req = 1'b0;                        check("ACK one cycle after the request", ack === 1'b1);
    @(negedge clk);                                    check("read data zero outside ACK", rdata === 32'd0);
    bus_write(CTRL, 32'h2); bus_write(CTRL, 32'h0);
    bus_read(STATUS, rd);                              check("idle and DONE cleared after reset", rd[1:0] == 2'b00);
    bus_write(CTRL, 32'h40); bus_write(CTRL, 32'h41);
    repeat (2000) @(negedge clk);                      check("interrupt with IRQ_EN after DONE", irq === 1'b1);
    bus_write(STATUS, 0);                              check("interrupt cleared by writing STATUS", irq === 1'b0);

    $display("Part B: layers against the reference model");
    //          ih  iw  ic  oc  s  pool pm act shift kind
    run_layer(   8,  8,  1,  1, 1,  0,  0,  0,  8,   1);  // sw/app/benchmark layer
    run_layer(  28, 28,  1,  8, 1,  1,  0,  0,  6,   0);  // MNIST-sized first layer
    run_layer(  13, 13,  8, 16, 1,  1,  0,  0,  8,   0);  // MNIST-sized second layer
    run_layer(  11,  9,  3,  2, 2,  0,  0,  1,  7,   0);  // stride 2, leaky ReLU
    run_layer(  12, 12,  2,  3, 2,  1,  1,  2,  5,   0);  // stride 2 + average pooling
    run_layer(  10,  7,  2,  2, 3,  0,  0,  2,  0,   0);  // stride 3, no shift (saturates)
    run_layer(   2,  9,  1,  1, 1,  0,  0,  0,  8,   0);  // too small: no output
    run_layer(   4,  4,  1,  1, 1,  1,  0,  0,  8,   0);  // 2x2 conv output -> one pooled value
    for (t = 0; t < 40; t = t + 1)
      run_layer(rnd(3, 18), rnd(3, 18), rnd(1, 4), rnd(1, 4), rnd(1, 2), rnd(0, 1), rnd(0, 1),
                rnd(0, 2), rnd(0, 11), 0);

    $display("========================================");
    $display(" RESULTS: %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
    $display("========================================");
    if (fail_cnt == 0) $display("ALL TESTS PASSED");
    else               $display("SOME TESTS FAILED");
    $finish;
  end

endmodule
