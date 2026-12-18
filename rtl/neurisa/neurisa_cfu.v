// =============================================================================
// NeurISA - Custom Functions Unit (CFU) for the NEORV32 RISC-V core
// =============================================================================
// 14 custom instructions for INT8 neural-network kernels on the two RISC-V
// custom opcodes. NEORV32 routes both opcodes to the CFU slot of its ALU and
// passes the instruction type and bit-fields; this module decodes them and
// holds the whole datapath. Operands are four signed INT8 lanes, lane i in
// bits [8i+7:8i].
//
//  R-type, custom-0 (opcode 0001011): funct7 | rs2 | rs1 | funct3 | rd | opcode
//   funct3 000  VMAC      rd = sum(rs1[i] * rs2[i])              2 cycles, pipelined
//   funct3 001  VDOT      acc += sum(rs1[i] * rs2[i]); rd = acc  2 cycles, pipelined
//   funct3 010  VRELU     rd[i] = max(rs1[i], 0)                 1 cycle
//   funct3 011  VPOOL     rd = max(rs1[0], rs1[1], rs1[2], rs1[3])
//   funct3 100  VQUANT    rd = sat8(rs1 >>> rs2[4:0])            funct7 0000000
//               VDEQUANT  rd = sext(rs1[7:0]) << rs2[4:0]        funct7 0000001
//   funct3 101  VADD      rd[i] = sat8(rs1[i] + rs2[i])          funct7 0000000
//               VSUB      rd[i] = sat8(rs1[i] - rs2[i])          funct7 0000001
//   funct3 110  VMUL      rd[i] = low byte of rs1[i] * rs2[i]
//   funct3 111  VABS      rd[i] = |rs1[i]|, -128 saturates to 127
//
//  I-type, custom-1 (opcode 0101011): imm12 | rs1 | funct3 | rd | opcode
//   funct3 000  CNN_CFG     cfg[imm[3:0]] = rs1; cfg[15] also loads the VDOT accumulator
//   funct3 001  CNN_STATUS  rd = cfg[imm[3:0]]
//   funct3 010  VSCALE      rd[i] = (rs1[i] * imm[7:0]) >>> 8
//   funct3 011  VSHIFT      rd[i] = rs1[i] >>> imm[2:0]
//   funct3 1xx  reserved: valid stays low and NEORV32 raises an illegal-instruction trap
//
// funct7 is decoded only to pick the alternate operation of funct3 100 and 101.
// =============================================================================
`timescale 1ns / 1ps

module neurisa_cfu (
  input  wire        clk_i,     // clock, rising edge
  input  wire        rstn_i,    // asynchronous reset, active low
  input  wire        start_i,   // operation start, single-cycle pulse from the core
  input  wire        type_i,    // 0 = R-type (custom-0), 1 = I-type (custom-1)
  input  wire [2:0]  funct3_i,
  input  wire [6:0]  funct7_i,  // R-type only
  input  wire [11:0] imm12_i,   // I-type only
  input  wire [31:0] rs1_i,
  input  wire [31:0] rs2_i,
  output reg  [31:0] result_o,
  output reg         valid_o    // result valid / operation done
);

  // ---------------------------------------------------------------------------
  // Instruction encodings
  // ---------------------------------------------------------------------------
  localparam [2:0] F3_VMAC       = 3'b000;  // R-type
  localparam [2:0] F3_VDOT       = 3'b001;
  localparam [2:0] F3_VRELU      = 3'b010;
  localparam [2:0] F3_VPOOL      = 3'b011;
  localparam [2:0] F3_VQUANT     = 3'b100;  // + funct7 ALT: VDEQUANT
  localparam [2:0] F3_VADD       = 3'b101;  // + funct7 ALT: VSUB
  localparam [2:0] F3_VMUL       = 3'b110;
  localparam [2:0] F3_VABS       = 3'b111;
  localparam [2:0] F3_CNN_CFG    = 3'b000;  // I-type
  localparam [2:0] F3_CNN_STATUS = 3'b001;
  localparam [2:0] F3_VSCALE     = 3'b010;
  localparam [2:0] F3_VSHIFT     = 3'b011;
  localparam [6:0] F7_ALT        = 7'b0000001;
  localparam [3:0] CFG_ACC       = 4'hF;    // cfg register that also loads the VDOT accumulator

  // ---------------------------------------------------------------------------
  // Decode
  // ---------------------------------------------------------------------------
  wire is_r = (type_i == 1'b0);
  wire is_i = (type_i == 1'b1);
  wire alt  = (funct7_i == F7_ALT);

  wire dec_vmac       = is_r && (funct3_i == F3_VMAC);
  wire dec_vdot       = is_r && (funct3_i == F3_VDOT);
  wire dec_vrelu      = is_r && (funct3_i == F3_VRELU);
  wire dec_vpool      = is_r && (funct3_i == F3_VPOOL);
  wire dec_vquant     = is_r && (funct3_i == F3_VQUANT) && !alt;
  wire dec_vdequant   = is_r && (funct3_i == F3_VQUANT) &&  alt;
  wire dec_vadd       = is_r && (funct3_i == F3_VADD)   && !alt;
  wire dec_vsub       = is_r && (funct3_i == F3_VADD)   &&  alt;
  wire dec_vmul       = is_r && (funct3_i == F3_VMUL);
  wire dec_vabs       = is_r && (funct3_i == F3_VABS);
  wire dec_cnn_cfg    = is_i && (funct3_i == F3_CNN_CFG);
  wire dec_cnn_status = is_i && (funct3_i == F3_CNN_STATUS);
  wire dec_vscale     = is_i && (funct3_i == F3_VSCALE);
  wire dec_vshift     = is_i && (funct3_i == F3_VSHIFT);

  wire dec_mac = dec_vmac | dec_vdot;  // the two pipelined instructions

  // ---------------------------------------------------------------------------
  // Operand lanes
  // ---------------------------------------------------------------------------
  wire signed [7:0] a0 = rs1_i[7:0];
  wire signed [7:0] a1 = rs1_i[15:8];
  wire signed [7:0] a2 = rs1_i[23:16];
  wire signed [7:0] a3 = rs1_i[31:24];
  wire signed [7:0] b0 = rs2_i[7:0];
  wire signed [7:0] b1 = rs2_i[15:8];
  wire signed [7:0] b2 = rs2_i[23:16];
  wire signed [7:0] b3 = rs2_i[31:24];

  // four 8x8 signed multipliers, shared by VMAC, VDOT and VMUL
  wire signed [15:0] p0 = a0 * b0;
  wire signed [15:0] p1 = a1 * b1;
  wire signed [15:0] p2 = a2 * b2;
  wire signed [15:0] p3 = a3 * b3;

  // ---------------------------------------------------------------------------
  // VMAC / VDOT: two-stage pipeline
  //   stage 1 registers the four products, stage 2 sums them (+ accumulator)
  // ---------------------------------------------------------------------------
  reg               s1_valid, s2_valid, s1_dot;
  reg signed [15:0] s1_p0, s1_p1, s1_p2, s1_p3;
  reg signed [31:0] mac_res;
  reg signed [31:0] dot_acc;  // persistent VDOT accumulator

  wire signed [31:0] s1_sum = s1_p0 + s1_p1 + s1_p2 + s1_p3;

  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      s1_valid <= 1'b0;
      s2_valid <= 1'b0;
      s1_dot   <= 1'b0;
      s1_p0    <= 16'sd0;
      s1_p1    <= 16'sd0;
      s1_p2    <= 16'sd0;
      s1_p3    <= 16'sd0;
      mac_res  <= 32'sd0;
      dot_acc  <= 32'sd0;
    end else begin
      // stage 1
      s1_valid <= 1'b0;
      s2_valid <= s1_valid;
      if (start_i && dec_mac) begin
        s1_p0    <= p0;
        s1_p1    <= p1;
        s1_p2    <= p2;
        s1_p3    <= p3;
        s1_valid <= 1'b1;
        s1_dot   <= funct3_i[0];  // 0 = VMAC, 1 = VDOT
      end
      // stage 2
      if (s1_valid) begin
        if (s1_dot) begin
          mac_res <= dot_acc + s1_sum;
          dot_acc <= dot_acc + s1_sum;
        end else begin
          mac_res <= s1_sum;
        end
      end
      // CNN_CFG to register 15 (re)loads the accumulator; takes priority
      if (start_i && dec_cnn_cfg && (imm12_i[3:0] == CFG_ACC))
        dot_acc <= rs1_i;
    end
  end

  // ---------------------------------------------------------------------------
  // Single-cycle lane operations
  // ---------------------------------------------------------------------------
  function [7:0] sat8;  // saturate a 9-bit signed value to INT8
    input signed [8:0] v;
    begin
      if (v > 9'sd127)
        sat8 = 8'h7F;
      else if (v < -9'sd128)
        sat8 = 8'h80;
      else
        sat8 = v[7:0];
    end
  endfunction

  function [7:0] relu8;
    input signed [7:0] v;
    relu8 = v[7] ? 8'h00 : v;
  endfunction

  function [7:0] abs8;
    input signed [7:0] v;
    begin
      if (!v[7])
        abs8 = v;
      else if (v == -8'sd128)
        abs8 = 8'h7F;
      else
        abs8 = -v;
    end
  endfunction

  // VRELU
  wire [31:0] relu_res = {relu8(a3), relu8(a2), relu8(a1), relu8(a0)};

  // VPOOL: comparator tree, result zero-extended
  wire signed [7:0] max01   = (a0 >= a1) ? a0 : a1;
  wire signed [7:0] max23   = (a2 >= a3) ? a2 : a3;
  wire signed [7:0] max_all = (max01 >= max23) ? max01 : max23;
  wire [31:0] pool_res = {24'd0, max_all};

  // VQUANT / VDEQUANT
  wire [4:0]         qsh     = rs2_i[4:0];
  wire signed [31:0] q_shr   = $signed(rs1_i) >>> qsh;
  wire [7:0]         q_sat   = (q_shr > 32'sd127)  ? 8'h7F :
                               (q_shr < -32'sd128) ? 8'h80 : q_shr[7:0];
  wire [31:0]        deq_res = {{24{rs1_i[7]}}, rs1_i[7:0]} << qsh;
  wire [31:0] quant_res = alt ? deq_res : {24'd0, q_sat};

  // VADD / VSUB: 9-bit lane sums, saturated
  wire signed [8:0] as0 = alt ? (a0 - b0) : (a0 + b0);
  wire signed [8:0] as1 = alt ? (a1 - b1) : (a1 + b1);
  wire signed [8:0] as2 = alt ? (a2 - b2) : (a2 + b2);
  wire signed [8:0] as3 = alt ? (a3 - b3) : (a3 + b3);
  wire [31:0] addsub_res = {sat8(as3), sat8(as2), sat8(as1), sat8(as0)};

  // VMUL: low byte of each lane product
  wire [31:0] vmul_res = {p3[7:0], p2[7:0], p1[7:0], p0[7:0]};

  // VABS
  wire [31:0] abs_res = {abs8(a3), abs8(a2), abs8(a1), abs8(a0)};

  // VSCALE: lane * signed imm[7:0], keep the high byte
  wire signed [7:0]  scale = imm12_i[7:0];
  wire signed [15:0] sc0 = a0 * scale;
  wire signed [15:0] sc1 = a1 * scale;
  wire signed [15:0] sc2 = a2 * scale;
  wire signed [15:0] sc3 = a3 * scale;
  wire [31:0] scale_res = {sc3[15:8], sc2[15:8], sc1[15:8], sc0[15:8]};

  // VSHIFT: arithmetic right shift of each lane
  wire [2:0]  vsh       = imm12_i[2:0];
  wire [31:0] shift_res = {a3 >>> vsh, a2 >>> vsh, a1 >>> vsh, a0 >>> vsh};

  // ---------------------------------------------------------------------------
  // CNN configuration registers (16 x 32 bit), written by CNN_CFG
  // ---------------------------------------------------------------------------
  reg [31:0] cfg [0:15];
  integer k;

  always @(posedge clk_i or negedge rstn_i) begin
    if (!rstn_i) begin
      for (k = 0; k < 16; k = k + 1)
        cfg[k] <= 32'd0;
    end else if (start_i && dec_cnn_cfg) begin
      cfg[imm12_i[3:0]] <= rs1_i;
    end
  end

  // ---------------------------------------------------------------------------
  // Result select
  // ---------------------------------------------------------------------------
  always @(*) begin
    result_o = 32'd0;
    valid_o  = 1'b0;
    if (dec_mac)                     begin result_o = mac_res;           valid_o = s2_valid; end
    if (dec_vrelu)                   begin result_o = relu_res;          valid_o = 1'b1;     end
    if (dec_vpool)                   begin result_o = pool_res;          valid_o = 1'b1;     end
    if (dec_vquant | dec_vdequant)   begin result_o = quant_res;         valid_o = 1'b1;     end
    if (dec_vadd | dec_vsub)         begin result_o = addsub_res;        valid_o = 1'b1;     end
    if (dec_vmul)                    begin result_o = vmul_res;          valid_o = 1'b1;     end
    if (dec_vabs)                    begin result_o = abs_res;           valid_o = 1'b1;     end
    if (dec_cnn_cfg)                 begin result_o = 32'd0;             valid_o = 1'b1;     end
    if (dec_cnn_status)              begin result_o = cfg[imm12_i[3:0]]; valid_o = 1'b1;     end
    if (dec_vscale)                  begin result_o = scale_res;         valid_o = 1'b1;     end
    if (dec_vshift)                  begin result_o = shift_res;         valid_o = 1'b1;     end
  end

endmodule
