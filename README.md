# NeurISA: RISC-V custom instructions and a CNN accelerator for INT8 inference

<p align="center">
  <img src="https://img.shields.io/badge/ISA-RV32IMC%20%2B%20Xcfu-22D3EE" alt="RV32IMC + Xcfu">
  <img src="https://img.shields.io/badge/core-NEORV32%20v1.12.9-A78BFA" alt="NEORV32 v1.12.9">
  <img src="https://img.shields.io/badge/HDL-Verilog%20%2B%20VHDL%20(NEORV32)-F472B6" alt="Verilog, with NEORV32 in VHDL">
  <img src="https://img.shields.io/badge/FPGA-Zynq--7045%20%C2%B7%20ZC706-F97316" alt="Zynq-7045 on the ZC706">
  <img src="https://img.shields.io/badge/MNIST-19.03%C3%97%20faster%20%C2%B7%2096.7%25%20INT8-34D399" alt="MNIST: 19.03× faster, 96.7 % INT8 accuracy">
</p>

**NeurISA** extends the NEORV32 RISC-V soft-core in two ways:

- **14 custom instructions for INT8 inference**, 10 of them four-lane SIMD on packed INT8, decoded and executed by a Custom Functions Unit (CFU) inside the CPU's ALU: multiply-accumulate and dot product, ReLU, max-pool, quantise and dequantise, saturating add, subtract and multiply, absolute value, scale and shift.
- **A CNN accelerator** in the SoC, memory-mapped through NEORV32's Custom Functions Subsystem (CFS): a 3×3 convolution engine with nine parallel MACs, requantisation, ReLU / leaky ReLU and 2×2 max / average pooling, fed from local weight, feature and output buffers.

**MNIST inference: 19.03× faster on the CNN accelerator than in software** (bit-identical logits in all three modes).

<p align="center">
  <img src="docs/ZC706.jpeg" alt="ZC706 board running NeurISA, with a USB-UART adapter wired to PMOD1" width="72%">
</p>

<p align="center"><b>Demo video:</b> <a href="https://drive.google.com/file/d/1WF1fo0gC25QvVCmSSvqPZtSnBMPKM1FI/view?usp=drive_link">NeurISA on the ZC706</a></p>

---

## 📊 Results

### MNIST inference

<p align="center">
  <img src="docs/images/neurisa_mnist_cycles.png" alt="Cycles per MNIST inference. Bit-serial multiplier (board): software 10.43 M, custom instructions 5.65 M, CNN accelerator 0.55 M. DSP multiplier: 5.01 M, 5.43 M, 0.55 M" width="92%">
</p>

| Mode | What runs the layers | Cycles per digit (avg. of 20) | Time at 50 MHz | Speedup | Correct | Logits bit-exact |
|---|---|---:|---:|---:|---:|---:|
| Software | plain C on the RV32 core | 10,429,858 | 208.6 ms | 1.00× | 18 / 20 | 20 / 20 |
| Custom instructions | VDOT, VQUANT, VRELU, VPOOL | 5,649,556 | 113.0 ms | 1.85× | 18 / 20 | 20 / 20 |
| **CNN accelerator** | conv layers on the accelerator, dense layer with VDOT | **548,044** | **11.0 ms** | **19.03×** | 18 / 20 | 20 / 20 |

#### Per layer (cycles per digit)

| Layer | Software | Custom instructions | Speedup | CNN accelerator | Speedup |
|---|---:|---:|---:|---:|---:|
| conv1 · 28×28×1 → 13×13×8 | 3,776,292 | 2,361,172 | 1.60× | 138,798 | 27.21× |
| conv2 · 13×13×8 → 5×5×16 | 6,400,406 | 3,248,376 | 1.97× | 369,238 | 17.33× |
| dense · 400 → 10 | 253,158 | 40,008 | 6.33× | 40,008 | 6.33× |
| **total** | **10,429,858** | **5,649,556** | **1.85×** | **548,044** | **19.03×** |

#### CPU multiplier configurations

| CPU configuration | Software | Custom instructions | CNN accelerator |
|---|---:|---:|---:|
| Board build: bit-serial multiplier | 10,429,858 cycles · 1.00× | 5,649,556 · 1.85× | 548,044 · **19.03×** |
| DSP multiplier (`CPU_FAST_MUL_EN`) | 5,008,330 cycles · 1.00× | 5,431,936 · 0.92× | 547,672 · **9.14×** |

### Model

| Layer | Output | Weights | Biases | Requantisation |
|---|---|---:|---:|---|
| input | 28×28×1 INT8 (pixel >> 1) | | | |
| conv 3×3, 8 filters, ReLU, 2×2 max-pool | 13×13×8 | 72 | 8 | `>> 8` |
| conv 3×3, 16 filters, ReLU, 2×2 max-pool | 5×5×16 | 1,152 | 16 | `>> 7` |
| dense | 10 logits (INT32) | 4,000 | 10 | argmax |

| | Value |
|---|---|
| Data | 10,000 MNIST digits from the `mnist` npm package: 800 per class for training, the remaining 2,000 held out |
| Accuracy on the 2,000 held-out digits | 96.65 % float, **96.70 % INT8** |
| Quantisation | INT8 weights and activations, INT32 biases and accumulators; `y = sat8((acc + bias) >> shift)`, the accelerator's arithmetic |
| Digits in the firmware | 20, a fixed pseudo-random sample of the held-out set; 18 / 20 correct |
| Training and export | `sw/tools/train_mnist.py` (NumPy) writes `sw/app/mnist_demo/mnist_model.h` |

### Other benchmarks (cycles)

| Benchmark | Software | NeurISA | Speedup |
|---|---:|---:|---:|
| 8×8×1 → 6×6×1 conv layer, accelerator (`sw/app/benchmark`) | 26,506 | 3,004 | 8.82× |
| 8×8×1 → 6×6×1 conv layer, custom instructions | 26,506 | 17,140 | 1.55× |
| Template classifier, 8×8 digit vs 10 templates, VMAC (`sw/app/selftest`) | 38,652 | 29,875 | 1.29× |
| 64-element INT8 dot product, VMAC | 398,908 | 299,308 | 1.33× |

### Setup

| | |
|---|---|
| Platform | NEORV32 v1.12.9 in the board's configuration with the NeurISA CFU and accelerator; cycle-accurate simulation of the whole SoC (GHDL + Verilator) |
| Compiler | xPack `riscv-none-elf-gcc` 15.2, `-Os` |
| Logs | [`mnist_board.log`](docs/results/mnist_board.log), [`mnist_fast_multiplier.log`](docs/results/mnist_fast_multiplier.log), [all runs](docs/results/) |

---

## 🔭 Architecture

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Inter, Segoe UI, Helvetica, Arial, sans-serif", "fontSize": "14px", "primaryColor": "#ffffff", "primaryTextColor": "#1f2328", "primaryBorderColor": "#1f2328", "lineColor": "#57606a", "edgeLabelBackground": "#eaeef2", "tertiaryColor": "#f6f8fa"}}}%%
flowchart TB
    SYSCLK["<b>200 MHz LVDS SYSCLK</b>"] --> MMCM["MMCM · 50 MHz"]

    subgraph PL["XC7Z045 programmable logic · 50 MHz"]
        direction TB
        subgraph CPU["NEORV32 CPU · rv32imc_zicntr_zihpm_xcfu"]
            direction LR
            FE["Fetch +<br/>decompressor"] --> CTL["Decode +<br/>control"]
            CTL --> RF["Register file<br/>32 × 32-bit"]
            RF --> ALU["Integer ALU<br/>bit-serial MUL/DIV"]
            RF --> CFU["<b>NeurISA CFU</b><br/>14 instructions<br/>4 × INT8 lanes"]
            CTL --> LSU["Load/store unit"]
        end
        LSU <--> BUS["Bus switch"]
        BUS <--> IMEM["IMEM · 64 KB"]
        BUS <--> DMEM["DMEM · 64 KB"]
        BUS <--> BOOT["Bootloader ROM"]
        BUS <--> UART["UART0 · 19,200 baud"]
        BUS <--> GPIO["GPIO"]
        BUS <--> CFS["<b>NeurISA CNN accelerator</b><br/>CFS · 0xFFEB0000"]
    end

    MMCM --> PL
    UART <--> PMOD["<b>PMOD1</b> · USB-UART adapter"]
    GPIO --> LED["<b>LEDs</b>"]
    DIP["<b>DIP switches</b>"] --> GPIO

    classDef pins fill:#eaeef2,stroke:#57606a,color:#1f2328
    classDef ext fill:#e3eefa,stroke:#1f4e79,color:#1f2328
    class SYSCLK,PMOD,LED,DIP pins
    class CFU,CFS ext
```

| Part | File | Language |
|---|---|---|
| Custom instruction unit: encodings, decode, datapath | `rtl/neurisa/neurisa_cfu.v` | Verilog |
| CNN accelerator: bus registers, buffers | `rtl/neurisa/neurisa_cfs_cnn.v` | Verilog |
| Layer controller | `rtl/neurisa/cnn_controller.v` | Verilog |
| 3×3 convolution engine, 9 MACs | `rtl/neurisa/cnn_conv_engine.v` | Verilog |
| Activation unit | `rtl/neurisa/cnn_activation.v` | Verilog |
| 2×2 pooling engine | `rtl/neurisa/cnn_pool_engine.v` | Verilog |
| Bindings into NEORV32's CFU and CFS slots | `rtl/neurisa/neorv32_cpu_alu_cfu.vhd`, `neorv32_cfs.vhd` | VHDL, no logic |
| NEORV32 configuration | `rtl/top/neurisa_soc.vhd` | VHDL, no logic |
| ZC706 top level: clocking, reset, LEDs | `rtl/top/neurisa_top.v` | Verilog |
| NEORV32 v1.12.9 | `rtl/neorv32` (submodule) | VHDL |

---

## 🧮 Instruction set

<p align="center">
  <img src="docs/images/neurisa_formats.png" alt="Bit-field layouts: R-type on the custom-0 opcode 0001011, I-type on the custom-1 opcode 0101011, and a 32-bit register as four INT8 lanes" width="92%">
</p>

| Instruction | Format | funct3 | funct7 | Operation, i = 0…3 | Cycles in the CFU |
|---|---|---|---|---|---:|
| `VMAC` | R | `000` | — | rd = Σ rs1[i] · rs2[i] | 2 |
| `VDOT` | R | `001` | — | acc += Σ rs1[i] · rs2[i]; rd = acc | 2 |
| `VRELU` | R | `010` | — | rd[i] = max(rs1[i], 0) | 1 |
| `VPOOL` | R | `011` | — | rd = max(rs1[0], rs1[1], rs1[2], rs1[3]) | 1 |
| `VQUANT` | R | `100` | `0000000` | rd = sat8(rs1 >> rs2[4:0]) | 1 |
| `VDEQUANT` | R | `100` | `0000001` | rd = sext(rs1[7:0]) << rs2[4:0] | 1 |
| `VADD` | R | `101` | `0000000` | rd[i] = sat8(rs1[i] + rs2[i]) | 1 |
| `VSUB` | R | `101` | `0000001` | rd[i] = sat8(rs1[i] − rs2[i]) | 1 |
| `VMUL` | R | `110` | — | rd[i] = low byte of rs1[i] · rs2[i] | 1 |
| `VABS` | R | `111` | — | rd[i] = abs(rs1[i]), with −128 → 127 | 1 |
| `CNN_CFG` | I | `000` | — | cfg[imm[3:0]] = rs1; cfg[15] also loads the VDOT accumulator | 1 |
| `CNN_STATUS` | I | `001` | — | rd = cfg[imm[3:0]] | 1 |
| `VSCALE` | I | `010` | — | rd[i] = (rs1[i] · imm[7:0]) >> 8 | 1 |
| `VSHIFT` | I | `011` | — | rd[i] = rs1[i] >> imm[2:0], arithmetic | 1 |

### CFU datapath

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Inter, Segoe UI, Helvetica, Arial, sans-serif", "fontSize": "14px", "primaryColor": "#ffffff", "primaryTextColor": "#1f2328", "primaryBorderColor": "#1f2328", "lineColor": "#57606a", "edgeLabelBackground": "#eaeef2", "tertiaryColor": "#f6f8fa"}}}%%
flowchart LR
    OPS["<b>rs1 · rs2 · imm</b><br/>four INT8 lanes"]
    DEC["<b>Decode</b><br/>type · funct3 · funct7<br/>→ one-hot op select"]

    subgraph MAC["VMAC · VDOT · 2 cycles"]
        direction LR
        MUL["4 × 8×8<br/>multipliers"] --> R1["Stage 1<br/>products"] --> ADD["Adder tree<br/>+ VDOT accumulator"] --> R2["Stage 2<br/>result"]
    end

    subgraph ONE["1 cycle"]
        direction TB
        SIMD["VRELU · VPOOL · VADD · VSUB<br/>VMUL · VABS · VSCALE · VSHIFT"]
        Q["VQUANT · VDEQUANT"]
        CFG["CNN_CFG · CNN_STATUS<br/>16 × 32-bit registers"]
    end

    OPS --> DEC
    DEC --> MUL
    DEC --> SIMD
    DEC --> Q
    DEC --> CFG
    R2 --> MUX["Result select"]
    SIMD --> MUX
    Q --> MUX
    CFG --> MUX
    MUX --> RD["<b>rd · valid</b>"]

    classDef pins fill:#eaeef2,stroke:#57606a,color:#1f2328
    classDef mac fill:#e3eefa,stroke:#1f4e79,color:#1f2328
    class OPS,RD pins
    class MUL,R1,ADD,R2 mac
```

---

## 🧱 CNN accelerator

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Inter, Segoe UI, Helvetica, Arial, sans-serif", "fontSize": "14px", "primaryColor": "#ffffff", "primaryTextColor": "#1f2328", "primaryBorderColor": "#1f2328", "lineColor": "#57606a", "edgeLabelBackground": "#eaeef2", "tertiaryColor": "#f6f8fa"}}}%%
flowchart LR
    BUSIF["<b>CFS bus</b><br/>registers"] --> WB["Weight buffer<br/>4 KB"]
    BUSIF --> FB["Feature buffer<br/>8 KB"]
    BUSIF --> BB["Biases<br/>64 × INT32"]
    CTRL["<b>Layer controller</b><br/>positions · channels · pooling windows"]
    WB --> CONV["<b>3×3 conv engine</b><br/>9 MACs + adder tree<br/>INT32 accumulator"]
    FB --> CONV
    CTRL --> CONV
    CONV --> RQ["bias · shift · sat8"]
    BB --> RQ
    RQ --> ACT["Activation<br/>ReLU · leaky · none"]
    ACT --> POOL["2×2 pool<br/>max · average"]
    ACT --> OB["Output buffer<br/>8 KB"]
    POOL --> OB
    OB --> BUSIF

    classDef ext fill:#e3eefa,stroke:#1f4e79,color:#1f2328
    class CONV,CTRL ext
```

| | |
|---|---|
| Arithmetic | INT8 × INT8 → INT32 accumulate over all input channels; `y = act(sat8((acc + bias) >> shift))` |
| Throughput | one 3×3 patch every 22 cycles with one input channel, 27 cycles per patch and channel with several |
| Driver | `sw/lib/neurisa_cnn.c`: `neurisa_conv2d(..., NEURISA_MODE_CFS_ACCEL)` |
| Register map | [`docs/isa_spec.md`](docs/isa_spec.md#7-cnn-accelerator-cfs-register-map) |

---

## 🧪 Verification

| Check | Tool | Result |
|---|---|---|
| Verilog CFU vs the original VHDL CFU, cycle by cycle, 200,000 random and corner-case cycles | Icarus Verilog + GHDL | 0 mismatches |
| Verilog conv, pool and activation engines vs their VHDL originals, 150,000 cycles each | Icarus Verilog + GHDL | 0 mismatches |
| CFU testbench `tb/sim/cfu_tb.v`: all 14 instructions, saturation corners, MAC latency, reserved encodings, 240,000 random operations, 20,000-step VDOT chain | Icarus Verilog | 25 / 25 pass |
| Accelerator testbench `tb/sim/cnn_cfs_tb.v`: register interface, then 48 layers vs a reference model (channels, stride 1–3, pooling, activations, shifts) | Icarus Verilog | 61 / 61 pass |
| Board self-test `sw/app/selftest` on the simulated SoC | GHDL + Verilator | 21 / 21 checks pass, same cycle counts as with the VHDL CFU |
| MNIST in three modes on the simulated SoC | GHDL + Verilator | logits bit-exact with the integer model, 20 / 20 digits |
| Vitis HLS kernel, C simulation: 300 random layers and the MNIST network | g++ | 300 / 300 match; MNIST logits bit-exact, 20 / 20 |
| Earlier VHDL design in Vivado: CFU testbench, CFS register testbench | Vivado xsim | 8 / 8, 9 / 9 pass (waveforms: [CFU](docs/waveforms/cfu_pipeline.jpeg), [CFS](docs/waveforms/bus_cnn_activity.jpeg)) |

---

## 🔬 FPGA implementation

| | |
|---|---|
| Design | NEORV32 + VHDL CFU, without the CNN accelerator |
| Device | xc7z045ffg900-2 on the ZC706 |
| Tool | Vivado 2025.1 |
| Clock | 50 MHz; setup slack +11.082 ns, 0 of 7,075 endpoints failing; hold slack +0.087 ns |
| Worst path | register file (RAMB36) to the CFU result register, 8.743 ns |
| On-chip power | 0.334 W: 0.207 W static, 0.127 W dynamic |
| Reports | [`docs/results/vivado_earlier_build/`](docs/results/vivado_earlier_build/) |

| Resource | Used | Available | Utilisation |
|---|---:|---:|---:|
| Slice LUTs | 3,542 | 218,600 | 1.62 % |
| Slice registers | 2,344 | 437,200 | 0.54 % |
| Block RAM tiles, 36 Kb | 34 | 545 | 6.24 % |
| DSP48E1 | 0 | 900 | 0.00 % |

---

## 🧩 Vitis HLS convolution layer

| | |
|---|---|
| Kernel | `hls/cnn_conv3x3.cpp`: 3×3 convolution, ReLU, 2×2 max-pool; AXI4 master and AXI4-Lite interfaces |
| Target | xc7z045ffg900-2 at 100 MHz (`hls/run_hls.tcl`) |
| C simulation (g++) | 300 / 300 random layers match; MNIST logits bit-exact on 20 / 20 digits ([log](docs/results/hls_csim.log)) |

---

## 🛠️ Build and run

| Task | Command |
|---|---|
| Fetch NEORV32 v1.12.9 | `git submodule update --init` |
| Bitstream for the ZC706 | `vivado -mode batch -source vivado/neurisa_zc706.tcl` |
| Testbenches in Vivado xsim | `vivado -mode batch -source vivado/sim.tcl` |
| Testbenches in Icarus Verilog | `sim/run_tests.sh` or `make tests` |
| Firmware | `make selftest`, `make mnist`, `make bench` → `sw/app/<app>/neorv32_exe.bin` |
| Run on the board | program the bitstream, press GPIO_SW_CENTER, `python upload_uart.py COM4 sw/app/mnist_demo/neorv32_exe.bin` (19,200 baud) |
| UART wiring | USB-UART adapter on PMOD1 (J58): pin 1 FPGA TX, pin 2 FPGA RX, pin 5 GND |
| MNIST on the simulated SoC | `sim/run_mnist.sh` or `make sim-mnist`; add `FAST_MUL=1` for the DSP-multiplier comparison |
| Any program on the simulated SoC | `sim/run_soc.sh <program.bin>` |
| Retrain and re-export the model | `python3 sw/tools/train_mnist.py <mnist package>/src/digits sw/app/mnist_demo/mnist_model.h` |
| Vitis HLS kernel | `vitis-run --mode hls --tcl hls/run_hls.tcl` |

| Tool | Used for |
|---|---|
| Vivado 2025.1 | synthesis, implementation, xsim, programming |
| xPack `riscv-none-elf-gcc` | firmware |
| Vitis 2025.1 | the HLS kernel (`hls/run_hls.tcl`) |
| Icarus Verilog 12, GHDL ≥ 4.1, Verilator ≥ 5 | open-source simulation |
| Python 3 with NumPy | model training, image tools |

---

## 🗂️ Repository

| Path | Contents |
|---|---|
| `rtl/neurisa/` | NeurISA Verilog (CFU, accelerator, engines) and the two VHDL bindings |
| `rtl/top/` | ZC706 top level (Verilog) and NEORV32 configuration (VHDL) |
| `rtl/neorv32/` | NEORV32 v1.12.9, git submodule |
| `tb/sim/` | self-checking Verilog testbenches |
| `sw/lib/` | intrinsics (`neurisa_intrinsics.h`) and the CNN runtime (`neurisa_cnn.c`) |
| `sw/app/` | `selftest` (board demo), `mnist_demo`, `benchmark` |
| `sw/tools/` | `train_mnist.py`, `image_gen.py` |
| `sim/` | whole-SoC simulation and firmware build scripts |
| `hls/` | Vitis HLS convolution kernel |
| `vivado/` | build and simulation scripts, ZC706 constraints |
| `docs/` | ISA specification, board photo, waveforms, figures, result logs, reports of the earlier Vivado build |

---

## 📚 References

1. S. Nolting, *The NEORV32 RISC-V Processor*. https://github.com/stnolting/neorv32
2. *The NEORV32 RISC-V Processor: Data Sheet*. https://stnolting.github.io/neorv32/
3. *The RISC-V Instruction Set Manual, Volume I: Unprivileged Architecture*. https://github.com/riscv/riscv-isa-manual
4. Y. LeCun, C. Cortes, C. J. C. Burges, *The MNIST database of handwritten digits*; data via the `mnist` npm package, https://github.com/cazala/mnist
5. AMD, *Vitis High-Level Synthesis User Guide* (UG1399)
