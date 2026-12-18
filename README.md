# NeurISA: RISC-V custom instructions for INT8 neural-network kernels

<p align="center">
  <img src="https://img.shields.io/badge/ISA-RV32IMC%20%2B%20Xcfu-22D3EE" alt="RV32IMC + Xcfu">
  <img src="https://img.shields.io/badge/core-NEORV32%20v1.12.9-A78BFA" alt="NEORV32 v1.12.9">
  <img src="https://img.shields.io/badge/FPGA-Zynq--7045%20%C2%B7%20ZC706-F97316" alt="Zynq-7045 on the ZC706">
  <img src="https://img.shields.io/badge/HDL-VHDL--2008-F472B6" alt="VHDL-2008">
</p>

> *Four INT8 lanes in every RISC-V register, on a ZC706.*

**NeurISA** adds 14 packed-INT8 instructions to the NEORV32 RISC-V core through its Custom Functions Unit (CFU):
a four-lane multiply-accumulate and dot product, ReLU, max-pool, saturating add and subtract, multiply,
absolute value, quantise, scale and shift. The design runs on the Zynq-7000 ZC706 board at 50 MHz and uses
3,542 LUTs and no DSP slices. On the board's demo, a template-matching digit classifier, the custom
instructions make the classifier 1.29× faster, measured in a cycle-accurate simulation of the board binary.

<p align="center">
  <img src="docs/ZC706.jpeg" alt="ZC706 board running NeurISA, with a USB-UART adapter wired to PMOD1" width="34%">
</p>

<p align="center"><b>Demo video:</b> <a href="https://drive.google.com/file/d/1WF1fo0gC25QvVCmSSvqPZtSnBMPKM1FI/view?usp=drive_link">NeurISA on the ZC706</a></p>

---

## 🧩 At a glance

| | |
|---|---|
| **Core** | NEORV32 v1.12.9: RV32IMC with Zicntr and Zihpm, bit-serial multiplier and shifter |
| **Extension** | Xcfu: 10 R-type instructions on custom-0, 4 I-type instructions on custom-1 |
| **Data** | 32-bit registers as four signed INT8 lanes; 32-bit dot-product results |
| **Latency** | VMAC and VDOT 2 cycles, pipelined; all other instructions 1 cycle |
| **Memory** | 64 KB IMEM, 64 KB DMEM, UART bootloader |
| **Clock** | 50 MHz from the 200 MHz LVDS SYSCLK through an MMCM |
| **FPGA** | XC7Z045: 3,542 LUTs, 2,344 flip-flops, 34 block RAMs, 0 DSPs; +11.08 ns setup slack |
| **Speedup** | 1.29× on the template classifier, 1.33× on a 64-element dot product |
| **I/O** | UART0 at 19,200 baud on PMOD1, 4 LEDs, 4 DIP switches |
| **CNN engine** | 3×3 convolution, pooling, activation and layer-controller RTL in `rtl/neurisa`; not in the FPGA build |

---

## ⏱️ Measured speedup

<p align="center">
  <img src="docs/images/neurisa_speedup.png" alt="Speedup of NeurISA over software: 1.29 times on the template classifier, 1.33 times on a 64-element dot product, 0.80 to 0.87 times on 1000-iteration single-instruction loops" width="92%">
</p>

| Kernel | Software cycles | NeurISA cycles | Speedup |
|---|---:|---:|---:|
| Template classifier, one 8×8 image against 10 templates | 38,652 | 29,875 | **1.29×** |
| Template classifier, three images | 115,954 | 89,625 | 1.29× |
| 64-element dot product, 100 calls | 398,908 | 299,308 | 1.33× |
| VMAC loop, 1,000 iterations | 20,002 | 25,010 | 0.80× |
| VRELU loop, 1,000 iterations | 20,002 | 25,008 | 0.80× |
| VADD loop, 1,000 iterations | 21,001 | 25,013 | 0.84× |
| VMUL loop, 1,000 iterations | 20,002 | 23,010 | 0.87× |
| VABS loop, 1,000 iterations | 20,002 | 25,008 | 0.80× |

| | |
|---|---|
| **Binary** | `neurisa_demo.bin`, built from `sw/app/selftest`, as committed |
| **Hardware model** | NEORV32 v1.12.9 with `rtl/neurisa/neorv32_cpu_alu_cfu.vhd` and the `neurisa_top` generics, simulated in GHDL 4.1 |
| **Counter** | the program's own `mcycle` reads, printed over the UART |
| **Loops** | the software side's products are folded at compile time: 20 cycles per iteration, less than one bit-serial multiply |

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
            RF --> ALU["Integer ALU<br/>bit-serial MUL/DIV<br/>bit-serial shifter"]
            RF --> CFU["<b>NeurISA CFU</b><br/>14 instructions<br/>4 × INT8 lanes"]
            CTL --> LSU["Load/store unit"]
        end
        LSU <--> BUS["Bus switch"]
        BUS <--> IMEM["IMEM · 64 KB"]
        BUS <--> DMEM["DMEM · 64 KB"]
        BUS <--> BOOT["Bootloader ROM"]
        BUS <--> UART["UART0 · 19,200 baud"]
        BUS <--> GPIO["GPIO"]
        BUS <--> CFS["CFS · NEORV32 template"]
    end

    MMCM --> PL
    UART <--> PMOD["<b>PMOD1</b> · USB-UART adapter"]
    GPIO --> LED["<b>LEDs</b>"]
    DIP["<b>DIP switches</b>"] --> GPIO
    ENG["CNN engine RTL<br/>3×3 conv · pool · activation · controller"] -.->|"not in this build"| CFS

    classDef pins fill:#eaeef2,stroke:#57606a,color:#1f2328
    classDef ext fill:#e3eefa,stroke:#1f4e79,color:#1f2328
    classDef rtl fill:#ffffff,stroke:#8c959f,stroke-dasharray:4 3,color:#57606a
    class SYSCLK,PMOD,LED,DIP pins
    class CFU ext
    class ENG rtl
```

---

## 🧮 Instruction set

<p align="center">
  <img src="docs/images/neurisa_formats.png" alt="Bit-field layouts: R-type on the custom-0 opcode 0001011, I-type on the custom-1 opcode 0101011, and a 32-bit register as four INT8 lanes" width="92%">
</p>

| Instruction | Format | funct3 | funct7 | Operation, i = 0…3 | Cycles |
|---|---|---|---|---|---:|
| `VMAC` | R | `000` | `0000000` | rd = Σ rs1[i] · rs2[i] | 2 |
| `VDOT` | R | `001` | `0000000` | acc += Σ rs1[i] · rs2[i]; rd = acc | 2 |
| `VRELU` | R | `010` | `0000000` | rd[i] = max(rs1[i], 0) | 1 |
| `VPOOL` | R | `011` | `0000000` | rd = max(rs1[0], rs1[1], rs1[2], rs1[3]) | 1 |
| `VQUANT` | R | `100` | `0000000` | rd = sat8(rs1 >> rs2[4:0]) | 1 |
| `VDEQUANT` | R | `100` | `0000001` | rd = sext(rs1[7:0]) << rs2[4:0] | 1 |
| `VADD` | R | `101` | `0000000` | rd[i] = sat8(rs1[i] + rs2[i]) | 1 |
| `VSUB` | R | `101` | `0000001` | rd[i] = sat8(rs1[i] − rs2[i]) | 1 |
| `VMUL` | R | `110` | `0000000` | rd[i] = low byte of rs1[i] · rs2[i] | 1 |
| `VABS` | R | `111` | `0000000` | rd[i] = abs(rs1[i]), with −128 → 127 | 1 |
| `CNN_CFG` | I | `000` | — | cfg[imm[3:0]] = rs1; cfg[15] also loads the VDOT accumulator | 1 |
| `CNN_STATUS` | I | `001` | — | rd = cfg[imm[3:0]] | 1 |
| `VSCALE` | I | `010` | — | rd[i] = (rs1[i] · imm[7:0]) >> 8 | 1 |
| `VSHIFT` | I | `011` | — | rd[i] = rs1[i] >> imm[2:0], arithmetic | 1 |

---

## ⚙️ CFU datapath

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Inter, Segoe UI, Helvetica, Arial, sans-serif", "fontSize": "14px", "primaryColor": "#ffffff", "primaryTextColor": "#1f2328", "primaryBorderColor": "#1f2328", "lineColor": "#57606a", "edgeLabelBackground": "#eaeef2", "tertiaryColor": "#f6f8fa"}}}%%
flowchart LR
    OPS["<b>rs1 · rs2</b><br/>four INT8 lanes each"]

    subgraph MAC["VMAC · VDOT · 2 cycles"]
        direction LR
        MUL["4 × 8×8<br/>multipliers"] --> R1["Stage 1<br/>products"] --> ADD["Sum of 4 products<br/>+ VDOT accumulator"] --> R2["Stage 2<br/>result"]
    end

    subgraph ONE["1 cycle"]
        direction TB
        SIMD["VRELU · VPOOL · VADD · VSUB<br/>VMUL · VABS · VSCALE · VSHIFT"]
        Q["VQUANT · VDEQUANT"]
        CFG["CNN_CFG · CNN_STATUS<br/>16 × 32-bit registers"]
    end

    OPS --> MUL
    OPS --> SIMD
    OPS --> Q
    OPS --> CFG
    R2 --> MUX["Result mux<br/>type · funct3 · funct7"]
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

## 🔬 FPGA implementation

| Resource | Used | Available | Utilisation |
|---|---:|---:|---:|
| Slice LUTs | 3,542 | 218,600 | 1.62% |
| Slice registers | 2,344 | 437,200 | 0.54% |
| Block RAM tiles, 36 Kb | 34 | 545 | 6.24% |
| DSP48E1 | 0 | 900 | 0.00% |
| MMCM | 1 | 8 | 12.50% |
| Bonded I/O | 13 | 362 | 3.59% |

| | |
|---|---|
| **Device** | xc7z045ffg900-2 on the ZC706, Vivado 2025.1 |
| **Clock** | 50 MHz (20 ns) from the 200 MHz SYSCLK |
| **Setup** | WNS +11.082 ns; 0 of 7,075 endpoints failing |
| **Hold** | WHS +0.087 ns |
| **Worst path** | register file (RAMB36) to the CFU result register: 8.743 ns, 9 logic levels |
| **On-chip power** | 0.334 W, vectorless: 0.207 W static, 0.127 W dynamic, of which the MMCM is 0.107 W |

---

## 🧪 Verification

| Check | Tool | Result |
|---|---|---|
| CFU unit tests (`tb/sim/cfu_tb_simple.vhd`): VRELU, VADD, VADD saturation, VSUB, VMAC, VPOOL, VMUL, VABS | Vivado xsim | 8 pass, 0 fail |
| Board self-test (`sw/app/selftest`) | GHDL, NEORV32 v1.12.9, board settings | 16 instruction checks pass; the 5 CFS register checks fail on NEORV32's CFS template |
| Template classifier: digits 7, 3 and 1 | same run | software and NeurISA both classify all three correctly |
| CNN CFS testbench (`tb/sim/cnn_tb_simple.vhd`) | Vivado xsim | 9 pass in the committed waveform; needs `neorv32_cfs_cnn.vhd`, which is not in the repository |
| UVM environments (`tb/uvm`) | Questa | CFU agent, driver, monitor, scoreboard and sequences; CNN interface and base test |

<p align="center">
  <img src="docs/waveforms/cfu_pipeline.jpeg" alt="Vivado simulation of the CFU unit testbench: eight tests pass, with VMAC's result arriving two cycles after its start pulse" width="92%">
</p>

---

## 🗂️ Repository

| Path | Contents |
|---|---|
| `rtl/neurisa/neorv32_cpu_alu_cfu.vhd` | NeurISA CFU: the 14 custom instructions |
| `rtl/neurisa/cnn_*.vhd` | CNN engine: 3×3 convolution, pooling, activation, layer controller |
| `rtl/top/neurisa_top.vhd` | ZC706 top level: MMCM, NEORV32 instance, LEDs, UART on PMOD1 |
| `rtl/neorv32` | NEORV32 v1.12.9 (submodule) |
| `sw/lib` | intrinsics (`neurisa_intrinsics.h`) and the CNN layer library (`neurisa_cnn.c`) |
| `sw/app/selftest` | board demo: instruction checks, template classifier, cycle counts (`neurisa_demo.bin`) |
| `sw/app/mnist_demo`, `sw/app/benchmark` | LeNet-5-shaped layer pipeline with placeholder weights; benchmark harness |
| `tb/sim`, `tb/uvm` | VHDL testbenches; UVM environments |
| `vivado` | build script, ZC706 constraints, Vivado run and reports |
| `docs` | ISA specification, board photo, waveforms, figures |

---

## 📚 References

1. S. Nolting, *The NEORV32 RISC-V Processor*. https://github.com/stnolting/neorv32
2. *The NEORV32 RISC-V Processor: Data Sheet*. https://stnolting.github.io/neorv32/
3. *The RISC-V Instruction Set Manual, Volume I: Unprivileged Architecture*. https://github.com/riscv/riscv-isa-manual
4. GHDL, an open-source VHDL simulator. https://github.com/ghdl/ghdl
