-- ================================================================================
-- NeurISA - NEORV32 CFS slot binding
-- ================================================================================
-- NEORV32 (VHDL) instantiates "neorv32.neorv32_cfs" when IO_CFS_EN = true and
-- maps it at 0xFFEB0000. This file replaces NEORV32's template CFS with a thin
-- pass-through to the NeurISA CNN accelerator, which is written in Verilog
-- (rtl/neurisa/neurisa_cfs_cnn.v). It unpacks NEORV32's bus records into plain
-- signals and holds no logic of its own.
--
-- Compile this file into library "neorv32" in place of
-- rtl/neorv32/rtl/core/neorv32_cfs.vhd.
-- ================================================================================

library ieee;
use ieee.std_logic_1164.all;

library neorv32;
use neorv32.neorv32_package.all;

entity neorv32_cfs is
  port (
    clk_i     : in  std_ulogic;                      -- global clock line
    rstn_i    : in  std_ulogic;                      -- global reset line, low-active, async
    bus_req_i : in  bus_req_t;                       -- bus request
    bus_rsp_o : out bus_rsp_t;                       -- bus response
    irq_o     : out std_ulogic;                      -- interrupt request (FIRQ1)
    cfs_in_i  : in  std_ulogic_vector(255 downto 0); -- custom inputs conduit (unused)
    cfs_out_o : out std_ulogic_vector(255 downto 0)  -- custom outputs conduit (unused)
  );
end neorv32_cfs;

architecture neorv32_cfs_rtl of neorv32_cfs is

  component neurisa_cfs_cnn
    port (
      clk_i       : in  std_logic;
      rstn_i      : in  std_logic;
      bus_req_i   : in  std_logic;
      bus_we_i    : in  std_logic;
      bus_addr_i  : in  std_logic_vector(15 downto 0);
      bus_wdata_i : in  std_logic_vector(31 downto 0);
      bus_rdata_o : out std_logic_vector(31 downto 0);
      bus_ack_o   : out std_logic;
      irq_o       : out std_logic
    );
  end component;

  signal rdata : std_logic_vector(31 downto 0);
  signal ack   : std_logic;
  signal irq   : std_logic;

begin

  neurisa_cfs_cnn_inst: neurisa_cfs_cnn
    port map (
      clk_i       => clk_i,
      rstn_i      => rstn_i,
      bus_req_i   => bus_req_i.stb,
      bus_we_i    => bus_req_i.rw,
      bus_addr_i  => std_logic_vector(bus_req_i.addr(15 downto 0)),
      bus_wdata_i => std_logic_vector(bus_req_i.data),
      bus_rdata_o => rdata,
      bus_ack_o   => ack,
      irq_o       => irq
    );

  bus_rsp_o.data <= std_ulogic_vector(rdata);
  bus_rsp_o.ack  <= ack;
  bus_rsp_o.err  <= '0';
  irq_o          <= irq;
  cfs_out_o      <= (others => '0');

end neorv32_cfs_rtl;
