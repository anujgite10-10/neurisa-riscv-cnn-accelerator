-- ================================================================================
-- NeurISA - NEORV32 CFU slot binding
-- ================================================================================
-- NEORV32 (VHDL) instantiates "neorv32.neorv32_cpu_alu_cfu" inside its ALU when
-- RISCV_ISA_Xcfu = true. This file replaces NEORV32's template CFU with a thin
-- pass-through to the NeurISA CFU, which is written in Verilog
-- (rtl/neurisa/neurisa_cfu.v). It holds no logic of its own.
--
-- Compile this file into library "neorv32" in place of
-- rtl/neorv32/rtl/core/neorv32_cpu_alu_cfu.vhd.
-- ================================================================================

library ieee;
use ieee.std_logic_1164.all;

entity neorv32_cpu_alu_cfu is
  port (
    clk_i    : in  std_ulogic;                     -- global clock, rising edge
    rstn_i   : in  std_ulogic;                     -- global reset, low-active, async
    start_i  : in  std_ulogic;                     -- start trigger, single-shot
    type_i   : in  std_ulogic;                     -- instruction type (0 = R-type, 1 = I-type)
    funct3_i : in  std_ulogic_vector(2 downto 0);  -- funct3 bit-field
    funct7_i : in  std_ulogic_vector(6 downto 0);  -- funct7 bit-field (R-type only)
    imm12_i  : in  std_ulogic_vector(11 downto 0); -- imm12 bit-field (I-type only)
    rs1_i    : in  std_ulogic_vector(31 downto 0); -- source register 1
    rs2_i    : in  std_ulogic_vector(31 downto 0); -- source register 2
    result_o : out std_ulogic_vector(31 downto 0); -- operation result
    valid_o  : out std_ulogic                      -- operation done
  );
end neorv32_cpu_alu_cfu;

architecture neorv32_cpu_alu_cfu_rtl of neorv32_cpu_alu_cfu is

  component neurisa_cfu
    port (
      clk_i    : in  std_logic;
      rstn_i   : in  std_logic;
      start_i  : in  std_logic;
      type_i   : in  std_logic;
      funct3_i : in  std_logic_vector(2 downto 0);
      funct7_i : in  std_logic_vector(6 downto 0);
      imm12_i  : in  std_logic_vector(11 downto 0);
      rs1_i    : in  std_logic_vector(31 downto 0);
      rs2_i    : in  std_logic_vector(31 downto 0);
      result_o : out std_logic_vector(31 downto 0);
      valid_o  : out std_logic
    );
  end component;

  signal result : std_logic_vector(31 downto 0);
  signal valid  : std_logic;

begin

  neurisa_cfu_inst: neurisa_cfu
    port map (
      clk_i    => clk_i,
      rstn_i   => rstn_i,
      start_i  => start_i,
      type_i   => type_i,
      funct3_i => std_logic_vector(funct3_i),
      funct7_i => std_logic_vector(funct7_i),
      imm12_i  => std_logic_vector(imm12_i),
      rs1_i    => std_logic_vector(rs1_i),
      rs2_i    => std_logic_vector(rs2_i),
      result_o => result,
      valid_o  => valid
    );

  result_o <= std_ulogic_vector(result);
  valid_o  <= valid;

end neorv32_cpu_alu_cfu_rtl;
