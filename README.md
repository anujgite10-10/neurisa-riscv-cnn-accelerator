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

On a real INT8 MNIST network, **the accelerator runs inference 19.03× faster than the same network in software** on the board's CPU configuration. The software, custom-instruction and accelerator paths produce bit-identical logits.

<p align="center">
  <img src="docs/ZC706.jpeg" alt="ZC706 board running NeurISA, with a USB-UART adapter wired to PMOD1" width="34%">
</p>

<p align="center"><b>Demo video:</b> <a href="https://drive.google.com/file/d/1WF1fo0gC25QvVCmSSvqPZtSnBMPKM1FI/view?usp=drive_link">NeurISA on the ZC706</a></p>

---

## 📊 Results

### MNIST inference

<p align="center">
  <img src="docs/images/neurisa_mnist_cycles.png" alt="Cycles per MNIST inference: software 10.43 million, custom instructions 5.65 million, CNN accelerator 0.55 million on the board CPU; 5.01, 5.43 and 0.55 million with a fast multiplier" width="92%">
</p>

The network is a quantised CNN shaped for the accelerator, run on 20 held-out MNIST digits in three modes. The table below averages over those 20 digits, on the board's CPU configuration.

| Mode | What runs the layers | Cycles per digit | Time at 50 MHz | Speedup | Correct | Logits bit-exact |
|---|---|---:|---:|---:|---:|---:|
| Software | plain C on the RV32 core | 10,429,858 | 208.6 ms | 1.00× | 18 / 20 | 20 / 20 |
| Custom instructions | VDOT, VQUANT, VRELU, VPOOL | 5,649,556 | 113.0 ms | 1.85× | 18 / 20 | 20 / 20 |
| **CNN accelerator** | conv layers on the accelerator, dense layer with VDOT | **548,044** | **11.0 ms** | **19.03×** | 18 / 20 | 20 / 20 |

Per layer, in cycles per digit:

| Layer | Software | Custom instructions | Speedup | CNN accelerator | Speedup |
|---|---:|---:|---:|---:|---:|
| conv1 · 28×28×1 → 13×13×8 | 3,776,292 | 2,361,172 | 1.60× | 138,798 | 27.21× |
| conv2 · 13×13×8 → 5×5×16 | 6,400,406 | 3,248,376 | 1.97× | 369,238 | 17.33× |
| dense · 400 → 10 | 253,158 | 40,008 | 6.33× | 40,008 | 6.33× |
| **total** | **10,429,858** | **5,649,556** | **1.85×** | **548,044** | **19.03×** |

Accelerator cycles include moving data over the bus: weights, biases and the feature map in, the output feature map back. The dense layer runs on the CPU with VDOT in both accelerated modes.

How the CPU's multiplier changes the picture: the board's NEORV32 uses its default bit-serial multiplier, which handles one bit per cycle, so every software multiply is slow. With NEORV32's DSP multiplier option (`CPU_FAST_MUL_EN`, not used in the board build), the same firmware measures:

| CPU configuration | Software | Custom instructions | CNN accelerator |
|---|---:|---:|---:|
| Board build: bit-serial multiplier | 10,429,858 cycles · 1.00× | 5,649,556 · 1.85× | 548,044 · **19.03×** |
| DSP multiplier (`CPU_FAST_MUL_EN = true`) | 5,008,330 cycles · 1.00× | 5,431,936 · 0.92× | 547,672 · **9.14×** |

With a fast multiplier the custom-instruction path is no faster than plain C: packing bytes into words for VDOT costs about as much as the multiplies it saves. The accelerator keeps a large lead in both configurations.

### The network and its accuracy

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

### Other measurements

| Benchmark | Software | NeurISA | Speedup |
|---|---:|---:|---:|
| 8×8×1 → 6×6×1 conv layer, accelerator (`sw/app/benchmark`) | 26,506 | 3,004 | 8.82× |
| 8×8×1 → 6×6×1 conv layer, custom instructions | 26,506 | 17,140 | 1.55× |
| Template classifier, 8×8 digit vs 10 templates, VMAC (`neurisa_demo.bin`) | 38,652 | 29,875 | 1.29× |
| 64-element INT8 dot product, VMAC | 398,908 | 299,308 | 1.33× |
| Single-instruction loops, 1,000 iterations | 20,002 – 21,001 | 23,010 – 25,013 | 0.80 – 0.87× |

All values are cycles. On a layer this small, bus transfers dominate the accelerator's time. In the single-instruction loops the compiler folds the software side's constant arithmetic away, so they measure loop overhead rather than arithmetic.

### How these numbers were measured

| | |
|---|---|
| Hardware model | NEORV32 v1.12.9 with the board's configuration (`rtl/top/neurisa_soc.vhd`), NeurISA Verilog CFU and accelerator; GHDL 4.1 converts NEORV32 to a netlist, Verilator 5 simulates the whole SoC cycle by cycle (`sim/run_soc.sh`) |
| Software | xPack `riscv-none-elf-gcc` 15.2, `-Os`, NEORV32's build flags (`sim/build_fw.sh`, the app makefiles) |
| Timing | the firmware's own `mcycle` reads around each layer, printed over the UART |
| Correctness | each run's logits are compared with the integer model from `sw/tools/train_mnist.py` |
| Reproduce | `sim/run_mnist.sh` (about 8 minutes) or `make sim-mnist`; `FAST_MUL=1 sim/run_mnist.sh` for the DSP-multiplier row; on the board, `make mnist` and upload the binary |
| Logs | [`docs/results/mnist_board.log`](docs/results/mnist_board.log), [`docs/results/mnist_fast_multiplier.log`](docs/results/mnist_fast_multiplier.log); the other runs are in [`docs/results/`](docs/results/) |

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

I-type `funct3` `1xx` is reserved: the CFU never signals completion and NEORV32 raises an illegal-instruction exception. Full specification: [`docs/isa_spec.md`](docs/isa_spec.md). C intrinsics: [`sw/lib/neurisa_intrinsics.h`](sw/lib/neurisa_intrinsics.h).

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

The CPU writes weights, biases and the input feature map through the data registers, writes the layer shape and options, sets START, polls DONE (or takes the interrupt) and reads the output feature map back. One layer covers any number of input and output channels up to the buffer sizes, stride 1 to 3, and optionally fuses 2×2 pooling.

| | |
|---|---|
| Arithmetic | INT8 × INT8 → INT32 accumulate over all input channels; `y = act(sat8((acc + bias) >> shift))` |
| Throughput | one 3×3 patch every 22 cycles with one input channel, 27 cycles per patch and channel with several |
| Driver | `sw/lib/neurisa_cnn.c`: `neurisa_conv2d(..., NEURISA_MODE_CFS_ACCEL)` |
| Register map | [`docs/isa_spec.md`](docs/isa_spec.md#7-cnn-accelerator-cfs-register-map) |

The engine computes a patch's nine MACs in one cycle but loads the patch one byte per cycle, so patch loading sets the throughput. A line buffer that reuses rows between neighbouring positions is the next step.

---

## 🧪 Verification

| Check | Tool | Result |
|---|---|---|
| Verilog CFU vs the original VHDL CFU, cycle by cycle, 200,000 random and corner-case cycles | Icarus Verilog + GHDL | 0 mismatches |
| Verilog conv, pool and activation engines vs their VHDL originals, 150,000 cycles each | Icarus Verilog + GHDL | 0 mismatches |
| CFU testbench `tb/sim/cfu_tb.v`: all 14 instructions, saturation corners, MAC latency, reserved encodings, 240,000 random operations, 20,000-step VDOT chain | Icarus Verilog | 25 / 25 pass |
| Accelerator testbench `tb/sim/cnn_cfs_tb.v`: register interface, then 48 layers vs a reference model (channels, stride 1–3, pooling, activations, shifts) | Icarus Verilog | 61 / 61 pass |
| Board binary `neurisa_demo.bin` on the simulated SoC | GHDL + Verilator | 21 / 21 checks pass, same cycle counts as with the VHDL CFU |
| MNIST in three modes on the simulated SoC | GHDL + Verilator | logits bit-exact with the integer model, 20 / 20 digits |
| Vitis HLS kernel, C simulation: 300 random layers and the MNIST network | g++ | 300 / 300 match; MNIST logits bit-exact, 20 / 20 |
| Earlier VHDL design in Vivado: CFU testbench, CFS register testbench | Vivado xsim | 8 / 8, 9 / 9 pass ([waveform](docs/waveforms/cfu_pipeline.jpeg)) |

The logs of these runs are in [`docs/results/`](docs/results/). Run the Verilog testbenches with `sim/run_tests.sh` (Icarus) or, after creating the Vivado project, `vivado -mode batch -source vivado/sim.tcl` (xsim). Each prints `ALL TESTS PASSED`.

Porting to Verilog and integrating the accelerator also fixed bugs in the earlier code:

| Area | Problem | Fix |
|---|---|---|
| Layer controller | read addresses were advanced in the same cycle as data was taken, so weights and pixels landed one position late | streaming reads with a fixed one-cycle latency |
| Layer controller | weight and pixel reads shared one address space with no way to tell them apart | separate weight and feature read ports |
| Layer controller | with pooling, the controller sent one pixel to the 2×2 pool engine and waited for four forever | traversal over pooled positions, four convolutions per window |
| Driver | accelerator registers addressed at an old NEORV32 CFS address | `NEORV32_CFS->REG[]` (0xFFEB0000) |
| Driver | convolution and dense layers read `CNN_STATUS(15)` as the VDOT sum, which returns the stored bias | use the value VDOT returns |

---

## 🔬 FPGA implementation

These results are from the earlier Vivado 2025.1 build, which held NEORV32 and the VHDL CFU (functionally identical to `neurisa_cfu.v`) and NEORV32's template CFS. The accelerator was not in that build.

| Resource | Used | Available | Utilisation |
|---|---:|---:|---:|
| Slice LUTs | 3,542 | 218,600 | 1.62 % |
| Slice registers | 2,344 | 437,200 | 0.54 % |
| Block RAM tiles, 36 Kb | 34 | 545 | 6.24 % |
| DSP48E1 | 0 | 900 | 0.00 % |

| | |
|---|---|
| Device | xc7z045ffg900-2 on the ZC706 |
| Clock | 50 MHz; setup slack +11.082 ns, 0 of 7,075 endpoints failing; hold slack +0.087 ns |
| Worst path | register file (RAMB36) to the CFU result register, 8.743 ns |
| On-chip power | 0.334 W: 0.207 W static, 0.127 W dynamic |

To build the current design with the accelerator, run `vivado -mode batch -source vivado/neurisa_zc706.tcl`. The project is created in `vivado/build/` and the reports go to `vivado/reports/`, including a hierarchical utilisation report with the accelerator's share. The earlier run in `vivado/neurisa_zc706/` is left as it is.

---

## 🧩 Vitis HLS version of the convolution layer

`hls/` holds a Vitis HLS implementation of the convolution layer the MNIST network uses: 3×3 kernel, stride 1, ReLU, optional 2×2 max-pooling, with the accelerator's arithmetic. It has AXI4 master ports for the tensors and an AXI4-Lite control interface, so the exported IP can go into a Vivado block design. The SoC uses the RTL accelerator; the HLS kernel is a separate, standalone IP of the same layer.

| File | |
|---|---|
| `hls/cnn_conv3x3.cpp` | kernel: local buffers, feature map partitioned 3 × 3 so a whole window is read at once; the channel loop is pipelined for nine MACs per cycle (II = 1 target) |
| `hls/cnn_conv3x3_tb.cpp` | C testbench: 300 random layers, plus the MNIST network's logits |
| `hls/run_hls.tcl` | C simulation, C synthesis for xc7z045ffg900-2 at 100 MHz, export to the Vivado IP catalog |

| Status | |
|---|---|
| C simulation, run with g++ | passes: 300 / 300 random layers, MNIST logits bit-exact on 20 / 20 digits ([log](docs/results/hls_csim.log)) |
| C synthesis, IP export | produced by `hls/run_hls.tcl` in `cnn_conv3x3_hls/`; the synthesis report is copied to `hls/reports/` |

```bash
vitis-run --mode hls --tcl hls/run_hls.tcl      # Vitis 2025.1, from the repository root
vitis_hls -f hls/run_hls.tcl                    # Vitis HLS 2024.2 or older
```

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

The board needs a USB-UART adapter on PMOD1 (J58): pin 1 is FPGA TX, pin 2 is FPGA RX, pin 5 is ground.

---

## 🗂️ Repository

| Path | Contents |
|---|---|
| `rtl/neurisa/` | NeurISA Verilog (CFU, accelerator, engines) and the two VHDL bindings |
| `rtl/top/` | ZC706 top level (Verilog) and NEORV32 configuration (VHDL) |
| `rtl/neorv32/` | NEORV32 v1.12.9, git submodule |
| `tb/sim/` | self-checking Verilog testbenches |
| `tb/uvm/` | UVM components for the CFU and the CNN interface (Questa); no top-level harness yet |
| `sw/lib/` | intrinsics (`neurisa_intrinsics.h`) and the CNN runtime (`neurisa_cnn.c`) |
| `sw/app/` | `selftest` (board demo), `mnist_demo`, `benchmark` |
| `sw/tools/` | `train_mnist.py`, `image_gen.py` |
| `sim/` | whole-SoC simulation and firmware build scripts |
| `hls/` | Vitis HLS convolution kernel |
| `vivado/` | build and simulation scripts, ZC706 constraints; `neurisa_zc706/` holds the earlier Vivado run |
| `docs/` | ISA specification, board photo, waveforms, figures, result logs |

---

## 📚 References

1. S. Nolting, *The NEORV32 RISC-V Processor*. https://github.com/stnolting/neorv32
2. *The NEORV32 RISC-V Processor: Data Sheet*. https://stnolting.github.io/neorv32/
3. *The RISC-V Instruction Set Manual, Volume I: Unprivileged Architecture*. https://github.com/riscv/riscv-isa-manual
4. Y. LeCun, C. Cortes, C. J. C. Burges, *The MNIST database of handwritten digits*; data via the `mnist` npm package, https://github.com/cazala/mnist
5. AMD, *Vitis High-Level Synthesis User Guide* (UG1399)
