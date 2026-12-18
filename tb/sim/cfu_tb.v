// =============================================================================
// NeurISA - self-checking testbench for the custom instruction unit (neurisa_cfu)
// =============================================================================
// Directed checks for all 14 instructions (including saturation corners, the
// VDOT accumulator, the configuration registers and the 2-cycle MAC pipeline),
// the reserved I-type encodings, and 20,000 random operations per instruction
// against a reference model.
// Runs in Vivado xsim (see vivado/sim.tcl) and in Icarus Verilog:
//   iverilog -g2005 -o cfu_tb tb/sim/cfu_tb.v rtl/neurisa/neurisa_cfu.v && vvp cfu_tb
// =============================================================================
`timescale 1ns / 1ps

module cfu_tb;

  reg         clk = 1'b0, rstn = 1'b0, start = 1'b0, typ = 1'b0;
  reg  [2:0]  f3 = 3'd0;
  reg  [6:0]  f7 = 7'd0;
  reg  [11:0] imm = 12'd0;
  reg  [31:0] rs1 = 32'd0, rs2 = 32'd0;
  wire [31:0] result;
  wire        valid;

  always #10 clk = ~clk;

  neurisa_cfu dut (
    .clk_i (clk), .rstn_i (rstn), .start_i (start), .type_i (typ), .funct3_i (f3),
    .funct7_i (f7), .imm12_i (imm), .rs1_i (rs1), .rs2_i (rs2),
    .result_o (result), .valid_o (valid)
  );

  integer pass_cnt = 0, fail_cnt = 0;

  // ---------------------------------------------------------------------------
  // issue one instruction the way NEORV32 does: start for one cycle, operands
  // held until valid; returns the result and the latency in cycles
  // ---------------------------------------------------------------------------
  integer latency;
  reg [31:0] res;

  task issue(input t, input [2:0] fn3, input [6:0] fn7, input [11:0] im, input [31:0] a, input [31:0] b);
    begin
      @(negedge clk);
      typ = t; f3 = fn3; f7 = fn7; imm = im; rs1 = a; rs2 = b; start = 1'b1;
      latency = 1;
      @(negedge clk);
      start = 1'b0;
      while ((valid !== 1'b1) && (latency < 8)) begin
        @(negedge clk);
        latency = latency + 1;
      end
      res = result;
    end
  endtask

  task check(input [8*40-1:0] name, input [31:0] got, input [31:0] exp);
    begin
      if (got === exp) begin
        pass_cnt = pass_cnt + 1;
        $display("  [PASS] %0s = 0x%h", name, got);
      end else begin
        fail_cnt = fail_cnt + 1;
        $display("  [FAIL] %0s = 0x%h, expected 0x%h", name, got, exp);
      end
    end
  endtask

  // ---------------------------------------------------------------------------
  // reference model
  // ---------------------------------------------------------------------------
  function integer lane(input [31:0] w, input integer i);  // signed byte i
    lane = $signed(w[8 * i +: 8]);
  endfunction

  function [7:0] sat8(input integer v);
    sat8 = (v > 127) ? 8'h7F : ((v < -128) ? 8'h80 : v[7:0]);
  endfunction

  function [31:0] ref_op(input t, input [2:0] fn3, input [6:0] fn7, input [11:0] im,
                         input [31:0] a, input [31:0] b);
    integer i, s, m;
    reg [31:0] r;
    begin
      r = 32'd0;
      if (!t) begin
        case (fn3)
          3'b000: begin s = 0; for (i = 0; i < 4; i = i + 1) s = s + lane(a, i) * lane(b, i); r = s; end
          3'b010: for (i = 0; i < 4; i = i + 1) r[8 * i +: 8] = (lane(a, i) < 0) ? 8'd0 : a[8 * i +: 8];
          3'b011: begin
            m = lane(a, 0);
            for (i = 1; i < 4; i = i + 1) if (lane(a, i) > m) m = lane(a, i);
            r = {24'd0, m[7:0]};
          end
          3'b100: if (fn7 == 7'b0000001) r = {{24{a[7]}}, a[7:0]} << b[4:0];
                  else                   r = {24'd0, sat8($signed(a) >>> b[4:0])};
          3'b101: for (i = 0; i < 4; i = i + 1)
                    r[8 * i +: 8] = sat8((fn7 == 7'b0000001) ? (lane(a, i) - lane(b, i)) : (lane(a, i) + lane(b, i)));
          3'b110: for (i = 0; i < 4; i = i + 1) begin s = lane(a, i) * lane(b, i); r[8 * i +: 8] = s[7:0]; end
          3'b111: for (i = 0; i < 4; i = i + 1)
                    r[8 * i +: 8] = (lane(a, i) == -128) ? 8'h7F : ((lane(a, i) < 0) ? -lane(a, i) : lane(a, i));
          default: r = 32'd0;
        endcase
      end else begin
        case (fn3)
          3'b010: for (i = 0; i < 4; i = i + 1) begin s = lane(a, i) * $signed(im[7:0]); r[8 * i +: 8] = s[15:8]; end
          3'b011: for (i = 0; i < 4; i = i + 1) begin s = lane(a, i) >>> im[2:0]; r[8 * i +: 8] = s[7:0]; end
          default: r = 32'd0;
        endcase
      end
      ref_op = r;
    end
  endfunction

  // ---------------------------------------------------------------------------
  // tests
  // ---------------------------------------------------------------------------
  integer k, n, bad, acc;
  reg [31:0] a, b, e;
  reg [11:0] im_r;
  reg [6:0] f7_r;
  reg [2:0] f3_r;

  initial begin
    repeat (3) @(negedge clk);
    rstn = 1'b1;

    $display("========================================");
    $display(" NeurISA CFU - testbench");
    $display("========================================");
    $display("Directed:");
    //    type fn3     fn7         imm    rs1           rs2
    issue(0, 3'b010, 7'b0000000, 12'd0, 32'h7F800AFB, 32'd0);        check("VRELU [127,-128,10,-5]", res, 32'h7F000A00);
    issue(0, 3'b101, 7'b0000000, 12'd0, 32'h04030201, 32'h01010101); check("VADD", res, 32'h05040302);
    issue(0, 3'b101, 7'b0000000, 12'd0, 32'h8001F078, 32'h80FF101E); check("VADD saturation", res, 32'h8000007F);
    issue(0, 3'b101, 7'b0000001, 12'd0, 32'h04030201, 32'h01010101); check("VSUB", res, 32'h03020100);
    issue(0, 3'b101, 7'b0000001, 12'd0, 32'h7F80_0000, 32'h8001_0000); check("VSUB saturation", res, 32'h7F80_0000);
    issue(0, 3'b000, 7'b0000000, 12'd0, 32'h04030201, 32'h01010101); check("VMAC [1,2,3,4].[1,1,1,1]", res, 32'd10);
    check("VMAC latency (cycles)", latency, 2);
    issue(0, 3'b000, 7'b0000000, 12'd0, 32'h80808080, 32'h80808080); check("VMAC 4 x (-128)^2", res, 32'd65536);
    issue(0, 3'b011, 7'b0000000, 12'd0, 32'h0A32141E, 32'd0);        check("VPOOL [30,20,50,10]", res, 32'h00000032);
    issue(0, 3'b011, 7'b0000000, 12'd0, 32'hFFFEFDFC, 32'd0);        check("VPOOL all negative", res, 32'h000000FF);
    issue(0, 3'b110, 7'b0000000, 12'd0, 32'h05040302, 32'h02020203); check("VMUL", res, 32'h0A080606);
    issue(0, 3'b111, 7'b0000000, 12'd0, 32'h7F800AFB, 32'd0);        check("VABS (-128 -> 127)", res, 32'h7F7F0A05);
    issue(0, 3'b100, 7'b0000000, 12'd0, 32'h00012345, 32'd8);        check("VQUANT 0x12345 >> 8 -> sat", res, 32'h0000007F);
    issue(0, 3'b100, 7'b0000000, 12'd0, 32'hFFFFFF00, 32'd4);        check("VQUANT -256 >> 4", res, 32'h000000F0);
    issue(0, 3'b100, 7'b0000001, 12'd0, 32'h000000F0, 32'd4);        check("VDEQUANT -16 << 4", res, 32'hFFFFFF00);
    issue(1, 3'b010, 7'b0000000, 12'h040, 32'h80407F10, 32'd0);      check("VSCALE x64 >> 8", res, 32'hE0101F04);
    issue(1, 3'b011, 7'b0000000, 12'h002, 32'h80407F10, 32'd0);      check("VSHIFT >>> 2", res, 32'hE0101F04);
    issue(1, 3'b000, 7'b0000000, 12'h005, 32'hCAFEF00D, 32'd0);      check("CNN_CFG cfg[5]", res, 32'd0);
    issue(1, 3'b001, 7'b0000000, 12'h005, 32'd0, 32'd0);             check("CNN_STATUS cfg[5]", res, 32'hCAFEF00D);
    issue(1, 3'b000, 7'b0000000, 12'h00F, 32'd100, 32'd0);           // accumulator = 100
    issue(0, 3'b001, 7'b0000000, 12'd0, 32'h04030201, 32'h01010101); check("VDOT 100 + 10", res, 32'd110);
    issue(0, 3'b001, 7'b0000000, 12'd0, 32'h04030201, 32'h02020202); check("VDOT 110 + 20", res, 32'd130);
    issue(0, 3'b000, 7'b0000000, 12'd0, 32'h01010101, 32'h01010101); check("VMAC leaves accumulator", res, 32'd4);
    issue(0, 3'b001, 7'b0000000, 12'd0, 32'h00000001, 32'h00000001); check("VDOT 130 + 1", res, 32'd131);
    issue(1, 3'b100, 7'b0000000, 12'd0, 32'd0, 32'd0);               check("reserved I-type: no valid", {31'd0, valid}, 32'd0);

    $display("Random (20,000 per instruction):");
    bad = 0;
    for (n = 0; n < 12; n = n + 1) begin
      for (k = 0; k < 20000; k = k + 1) begin
        a = $random; b = $random; im_r = $random; f7_r = (n == 3 || n == 5) ? 7'd1 : 7'd0;
        case (n)
          0: f3_r = 3'b000; 1: f3_r = 3'b010; 2: f3_r = 3'b011; 3: f3_r = 3'b100;  // VDEQUANT
          4: f3_r = 3'b100; 5: f3_r = 3'b101;  // VSUB
          6: f3_r = 3'b101; 7: f3_r = 3'b110; 8: f3_r = 3'b111;
          9: f3_r = 3'b010; 10: f3_r = 3'b011; default: f3_r = 3'b010;
        endcase
        if (n == 4) f7_r = 7'd0;
        issue((n >= 9), f3_r, f7_r, im_r, a, b);
        e = ref_op((n >= 9), f3_r, f7_r, im_r, a, b);
        if (res !== e) begin
          if (bad < 5) $display("  mismatch: type %0d funct3 %b funct7 %b imm %h rs1 %h rs2 %h -> %h, expected %h",
                                (n >= 9), f3_r, f7_r, im_r, a, b, res, e);
          bad = bad + 1;
        end
      end
    end
    // VDOT chain against a running sum
    issue(1, 3'b000, 7'b0000000, 12'h00F, 32'd0, 32'd0);
    acc = 0;
    for (k = 0; k < 20000; k = k + 1) begin
      a = $random; b = $random;
      acc = acc + ref_op(0, 3'b000, 7'd0, 12'd0, a, b);
      issue(0, 3'b001, 7'd0, 12'd0, a, b);
      if (res !== acc) bad = bad + 1;
    end
    check("random operations: mismatches", bad, 32'd0);

    $display("========================================");
    $display(" RESULTS: %0d PASS, %0d FAIL", pass_cnt, fail_cnt);
    $display("========================================");
    if (fail_cnt == 0) $display("ALL TESTS PASSED");
    else               $display("SOME TESTS FAILED");
    $finish;
  end

endmodule
