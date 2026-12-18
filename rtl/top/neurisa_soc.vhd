-- ================================================================================
-- NeurISA - NEORV32 processor configuration
-- ================================================================================
-- Instantiates NEORV32 (VHDL) with the NeurISA configuration and exposes plain
-- std_logic ports, so the Verilog top level (rtl/top/neurisa_top.v) can
-- instantiate it without passing VHDL-typed generics across the language
-- boundary. No logic of its own.
--
--   CPU   : rv32imc + Zicntr + Zihpm + Xcfu (NeurISA CFU, rtl/neurisa/neurisa_cfu.v)
--   CFS   : NeurISA CNN accelerator (rtl/neurisa/neurisa_cfs_cnn.v) at 0xFFEB0000
--   memory: 64 KB IMEM, 64 KB DMEM; UART0; 8 GPIO
-- ================================================================================

library ieee;
use ieee.std_logic_1164.all;

library neorv32;
use neorv32.neorv32_package.all;

entity neurisa_soc is
  generic (
    CLOCK_FREQUENCY  : natural := 50_000_000;  -- Hz
    BOOT_MODE_SELECT : natural := 0;           -- 0: UART bootloader (board), 2: program preloaded in IMEM (simulation)
    IMEM_SIZE        : natural := 64*1024;
    DMEM_SIZE        : natural := 64*1024;
    CPU_FAST_MUL_EN  : boolean := false        -- board build: bit-serial multiplier; true: DSP multiplier (comparison only)
  );
  port (
    clk_i       : in  std_logic;
    rstn_i      : in  std_logic;                     -- low-active, async
    gpio_o      : out std_logic_vector(7 downto 0);
    gpio_i      : in  std_logic_vector(7 downto 0);
    uart0_txd_o : out std_logic;
    uart0_rxd_i : in  std_logic
  );
end neurisa_soc;

architecture rtl of neurisa_soc is

  signal gpio_out : std_ulogic_vector(31 downto 0);
  signal gpio_in  : std_ulogic_vector(31 downto 0);
  signal txd      : std_ulogic;

begin

  gpio_in <= x"000000" & std_ulogic_vector(gpio_i);

  neorv32_inst: entity neorv32.neorv32_top
    generic map (
      CLOCK_FREQUENCY  => CLOCK_FREQUENCY,
      BOOT_MODE_SELECT => BOOT_MODE_SELECT,
      IMEM_EN          => true,
      IMEM_SIZE        => IMEM_SIZE,
      DMEM_EN          => true,
      DMEM_SIZE        => DMEM_SIZE,
      RISCV_ISA_C      => true,
      RISCV_ISA_M      => true,
      RISCV_ISA_U      => false,
      RISCV_ISA_Zicntr => true,
      RISCV_ISA_Zihpm  => true,
      RISCV_ISA_Xcfu   => true,   -- NeurISA custom instructions
      CPU_FAST_MUL_EN  => CPU_FAST_MUL_EN,
      IO_GPIO_NUM      => 8,
      IO_UART0_EN      => true,
      IO_CFS_EN        => true    -- NeurISA CNN accelerator
    )
    port map (
      clk_i       => clk_i,
      rstn_i      => rstn_i,
      gpio_o      => gpio_out,
      gpio_i      => gpio_in,
      uart0_txd_o => txd,
      uart0_rxd_i => uart0_rxd_i
    );

  gpio_o      <= std_logic_vector(gpio_out(7 downto 0));
  uart0_txd_o <= txd;

end rtl;
