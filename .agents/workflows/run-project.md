---
description: How to build, simulate, and run the NeurISA project
---

# NeurISA — Build & Run Workflow

## Prerequisites

1. **NEORV32 v1.12.9** sources: `git submodule update --init` (fills `rtl/neorv32`)
2. **Vivado 2025.1** — synthesis, implementation, xsim, board programming
3. **xPack riscv-none-elf GCC** — firmware (`make selftest | mnist | bench`)
4. Optional, for the open-source flow: **Icarus Verilog**, **GHDL ≥ 4.1**, **Verilator ≥ 5**
5. Optional: **Vitis 2025.1** for the HLS kernel in `hls/`

## Step 1: Unit testbenches

```bash
sim/run_tests.sh                               # Icarus Verilog
vivado -mode batch -source vivado/sim.tcl      # Vivado xsim (after Step 2 created the project)
```

## Step 2: Build the bitstream for the ZC-706

```bash
vivado -mode batch -source vivado/neurisa_zc706.tcl
```

Reports land in `vivado/reports/`, the bitstream in
`vivado/build/neurisa_zc706/neurisa_zc706.runs/impl_1/neurisa_top.bit`.

## Step 3: Firmware

```bash
make selftest     # board self-test, sw/app/selftest/neorv32_exe.bin
make mnist        # MNIST in three modes, sw/app/mnist_demo/neorv32_exe.bin
make bench        # conv layer benchmark, sw/app/benchmark/neorv32_exe.bin
```

## Step 4: Program the board and run

1. Program `neurisa_top.bit` from the Vivado Hardware Manager.
2. USB-UART adapter on PMOD1 (J58): pin 1 = FPGA TX, pin 2 = FPGA RX, 19200 baud 8N1.
3. Press GPIO_SW_CENTER (reset), then upload: `python upload_uart.py COM4 sw/app/mnist_demo/neorv32_exe.bin`.

## Step 5: Cycle-accurate simulation of the whole SoC

```bash
sim/run_mnist.sh                    # MNIST benchmark, ~8 minutes
sim/run_soc.sh neurisa_demo.bin     # any NEORV32 executable
```

## Step 6: Vitis HLS kernel

```bash
vitis-run --mode hls --tcl hls/run_hls.tcl
```
