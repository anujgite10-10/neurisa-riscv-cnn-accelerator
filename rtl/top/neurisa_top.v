// =============================================================================
// NeurISA - ZC706 top level
// =============================================================================
// 200 MHz LVDS system clock -> MMCM -> 50 MHz; NEORV32 + NeurISA (neurisa_soc);
// UART0 on PMOD1 (the ZC706 has no PL-side USB-UART bridge); four LEDs and four
// DIP switches. Port names match vivado/constraints/zc706.xdc.
//   LED left   : heartbeat (~1.3 s)      LED right : MMCM locked
//   LED center : NEORV32 GPIO[0]         LED 0     : NEORV32 GPIO[1]
// =============================================================================
`timescale 1ns / 1ps

module neurisa_top (
  input  wire       clk_p,            // SYSCLK_P (H9), 200 MHz LVDS
  input  wire       clk_n,            // SYSCLK_N (G9)
  input  wire       rstn_i,           // GPIO_SW_CENTER (K15); active-high push button
  output wire       uart0_txd_o,      // PMOD1_0 (AJ21)
  input  wire       uart0_rxd_i,      // PMOD1_1 (AK21)
  output wire       gpio_led_left,    // Y21
  output wire       gpio_led_right,   // W21
  output wire       gpio_led_center,  // G2
  output wire       gpio_led_0,       // A17
  input  wire [3:0] gpio_dip_sw       // AB17, AC16, AC17, AJ13
);

  wire clk_ibuf, clk_mmcm, clk_50mhz, mmcm_fb, mmcm_locked;

  // ---------------------------------------------------------------------------
  // clocking: 200 MHz LVDS -> 50 MHz (VCO 1000 MHz)
  // ---------------------------------------------------------------------------
  IBUFDS #(
    .DIFF_TERM  ("TRUE"),
    .IOSTANDARD ("LVDS")
  ) ibufds_inst (
    .I  (clk_p),
    .IB (clk_n),
    .O  (clk_ibuf)
  );

  MMCME2_BASE #(
    .CLKIN1_PERIOD    (5.0),
    .CLKFBOUT_MULT_F  (5.0),
    .CLKOUT0_DIVIDE_F (20.0),
    .STARTUP_WAIT     ("TRUE")
  ) mmcm_inst (
    .CLKIN1   (clk_ibuf),
    .CLKFBIN  (mmcm_fb),
    .CLKFBOUT (mmcm_fb),
    .CLKOUT0  (clk_mmcm),
    .LOCKED   (mmcm_locked),
    .PWRDWN   (1'b0),
    .RST      (1'b0),
    .CLKOUT0B (), .CLKOUT1 (), .CLKOUT1B (), .CLKOUT2 (), .CLKOUT2B (),
    .CLKOUT3  (), .CLKOUT3B (), .CLKOUT4 (), .CLKOUT5 (), .CLKOUT6 (),
    .CLKFBOUTB ()
  );

  BUFG bufg_inst (
    .I (clk_mmcm),
    .O (clk_50mhz)
  );

  // ---------------------------------------------------------------------------
  // reset (button pressed = reset) and heartbeat
  // ---------------------------------------------------------------------------
  wire sys_rstn = mmcm_locked & ~rstn_i;

  reg [25:0] heartbeat_cnt = 26'd0;
  always @(posedge clk_50mhz)
    heartbeat_cnt <= heartbeat_cnt + 26'd1;

  // ---------------------------------------------------------------------------
  // processor
  // ---------------------------------------------------------------------------
  wire [7:0] gpio_out;

  neurisa_soc soc_inst (
    .clk_i       (clk_50mhz),
    .rstn_i      (sys_rstn),
    .gpio_o      (gpio_out),
    .gpio_i      ({4'b0000, gpio_dip_sw}),
    .uart0_txd_o (uart0_txd_o),
    .uart0_rxd_i (uart0_rxd_i)
  );

  assign gpio_led_left   = heartbeat_cnt[25];
  assign gpio_led_right  = mmcm_locked;
  assign gpio_led_center = gpio_out[0];
  assign gpio_led_0      = gpio_out[1];

endmodule
