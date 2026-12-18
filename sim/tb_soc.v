`timescale 1ns / 1ps
// Full-SoC testbench: NEORV32 netlist (GHDL) + NeurISA Verilog CFU and CNN accelerator.
// Prints UART0 output; stops at "[DEMO COMPLETE]" or "[DONE]".
module tb_soc;
  parameter integer BIT_CYCLES = 16;          // UART bit time for CLOCK_FREQUENCY = 307200
  parameter integer MAX_CYCLES = 400000000;
  reg clk = 1'b0, rstn = 1'b0;
  wire txd;
  wire [7:0] gpio;
  always #10 clk = ~clk;
  neurisa_soc dut (.clk_i(clk), .rstn_i(rstn), .gpio_o(gpio), .gpio_i(8'h00), .uart0_txd_o(txd), .uart0_rxd_i(1'b1));
  integer cyc = 0;
  always @(posedge clk) begin
    cyc <= cyc + 1;
    if (cyc == MAX_CYCLES) begin $display("\nSIM: TIMEOUT at %0d cycles", cyc); $finish; end
  end
  initial begin
    repeat (20) @(posedge clk);
    rstn = 1'b1;
  end
  reg [7:0] ch;
  reg [8*32-1:0] tail;   // last 32 characters of the current line
  integer i;
  initial begin
    tail = 0;
    @(posedge rstn);
    forever begin
      @(negedge txd);
      repeat (BIT_CYCLES / 2) @(posedge clk);
      if (txd == 1'b0) begin
        for (i = 0; i < 8; i = i + 1) begin
          repeat (BIT_CYCLES) @(posedge clk);
          ch[i] = txd;
        end
        repeat (BIT_CYCLES) @(posedge clk);
        if (ch == 8'd10) begin
          $write("\n");
          if ((tail[8*15-1:0] == "[DEMO COMPLETE]") || (tail[8*6-1:0] == "[DONE]")) begin
            $display("SIM: program finished at cycle %0d", cyc);
            $finish;
          end
          tail = 0;
        end else if (ch != 8'd13) begin
          $write("%c", ch);
          tail = {tail[8*31-1:0], ch};
        end
      end
    end
  end
endmodule
