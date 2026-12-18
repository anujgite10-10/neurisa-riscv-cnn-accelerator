# NeurISA — ISA Extension Specification

## 1. Overview

NeurISA defines 14 custom RISC-V instructions for CNN/ML inference acceleration, implemented as the NEORV32 `Xcfu` ISA extension in `rtl/neurisa/neurisa_cfu.v` (Verilog). All instructions use the RISC-V reserved `custom-0` and `custom-1` opcode spaces. NEORV32 routes both opcodes to the CFU slot of its ALU; the CFU decodes the instruction type, `funct3` and `funct7` and returns the result with a `valid` handshake.

Decode rules:
- `funct7` is decoded only for `funct3 = 100` and `101`, where `0000001` selects VDEQUANT and VSUB; any other value selects VQUANT and VADD. For the other R-type instructions `funct7` is ignored.
- I-type `funct3 = 100`…`111` are reserved: the CFU never asserts `valid`, so NEORV32's execution monitor times out and raises an illegal-instruction exception.

## 2. Instruction Encoding

### 2.1 R-Type (custom-0, opcode = `0001011`)

```
 31       25 24   20 19   15 14  12 11    7 6      0
┌──────────┬───────┬───────┬──────┬───────┬────────┐
│  funct7  │  rs2  │  rs1  │funct3│  rd   │0001011 │
│  [6:0]   │ [4:0] │ [4:0] │[2:0] │ [4:0] │        │
└──────────┴───────┴───────┴──────┴───────┴────────┘
```

### 2.2 I-Type (custom-1, opcode = `0101011`)

```
 31              20 19   15 14  12 11    7 6      0
┌─────────────────┬───────┬──────┬───────┬────────┐
│     imm[11:0]   │  rs1  │funct3│  rd   │0101011 │
│                 │ [4:0] │[2:0] │ [4:0] │        │
└─────────────────┴───────┴──────┴───────┴────────┘
```

## 3. R-Type Instructions

### 3.1 VMAC — Vector Multiply-Accumulate
- **funct3**: `000`, **funct7**: `0000000`
- **Operation**: `rd = Σ(rs1[i] * rs2[i])` for i=0..3 (INT8 packed)
- **Latency**: 2 cycles (pipelined)
- **Description**: Performs 4 parallel INT8 multiplications on packed bytes, then sums all products into a 32-bit result.

### 3.2 VDOT — Vector Dot Product with Accumulate
- **funct3**: `001`, **funct7**: `0000000`
- **Operation**: `accum += Σ(rs1[i] * rs2[i])`; `rd = accum`
- **Latency**: 2 cycles
- **Description**: Like VMAC but accumulates into persistent register.

### 3.3 VRELU — Packed ReLU Activation
- **funct3**: `010`, **funct7**: `0000000`
- **Operation**: `rd[i] = max(0, rs1[i])` for each packed INT8 byte
- **Latency**: 1 cycle (combinatorial)

### 3.4 VPOOL — Packed Max-Pool
- **funct3**: `011`, **funct7**: `0000000`
- **Operation**: `rd = max(rs1[byte0..3])`
- **Latency**: 1 cycle (combinatorial)

### 3.5 VQUANT — Quantize INT32→INT8
- **funct3**: `100`, **funct7**: `0000000`
- **Operation**: `rd = sat_i8(rs1 >> rs2[4:0])`
- **Latency**: 1 cycle

### 3.6 VDEQUANT — Dequantize INT8→INT32
- **funct3**: `100`, **funct7**: `0000001`
- **Operation**: `rd = sign_extend(rs1[7:0]) << rs2[4:0]`
- **Latency**: 1 cycle

### 3.7 VADD — Packed Saturating Add
- **funct3**: `101`, **funct7**: `0000000`
- **Operation**: `rd[i] = sat_add(rs1[i], rs2[i])`
- **Latency**: 1 cycle

### 3.8 VSUB — Packed Saturating Subtract
- **funct3**: `101`, **funct7**: `0000001`
- **Operation**: `rd[i] = sat_sub(rs1[i], rs2[i])`
- **Latency**: 1 cycle

### 3.9 VMUL — Packed Element-wise Multiply
- **funct3**: `110`, **funct7**: `0000000`
- **Operation**: `rd[i] = (rs1[i] * rs2[i])[7:0]`
- **Latency**: 1 cycle

### 3.10 VABS — Packed Absolute Value
- **funct3**: `111`, **funct7**: `0000000`
- **Operation**: `rd[i] = |rs1[i]|` (-128 saturates to 127)
- **Latency**: 1 cycle

## 4. I-Type Instructions

### 4.1 CNN_CFG — Configure CNN Engine
- **funct3**: `000`
- **Operation**: `cfg_reg[imm12[3:0]] = rs1`

### 4.2 CNN_STATUS — Read CNN Status
- **funct3**: `001`
- **Operation**: `rd = cfg_reg[imm12[3:0]]`

### 4.3 VSCALE — Packed Scale by Immediate
- **funct3**: `010`
- **Operation**: `rd[i] = (rs1[i] * imm12[7:0]) >> 8`

### 4.4 VSHIFT — Packed Arithmetic Right Shift
- **funct3**: `011`
- **Operation**: `rd[i] = rs1[i] >>> imm12[2:0]`

## 5. Data Format

All SIMD instructions operate on **packed INT8** format:
```
 31      24 23     16 15      8 7       0
┌─────────┬─────────┬─────────┬─────────┐
│ byte[3]  │ byte[2]  │ byte[1]  │ byte[0]  │
│  INT8    │  INT8    │  INT8    │  INT8    │
└─────────┴─────────┴─────────┴─────────┘
```

Signed INT8 range: -128 to +127. Saturation arithmetic prevents overflow.

## 6. VDOT Accumulator

VDOT adds into a 32-bit accumulator inside the CFU and returns the new value, so a dot product of `n` words is `CNN_CFG(0xF, bias)` followed by `n` VDOT instructions; the last result is the sum. VMAC does not touch the accumulator. Writing `CNN_CFG` register 15 loads the accumulator; `CNN_STATUS(15)` returns the value last written to register 15, not the running sum.

## 7. CNN Accelerator (CFS) Register Map

The CNN accelerator (`rtl/neurisa/neurisa_cfs_cnn.v`) sits in NEORV32's Custom Functions Subsystem at `0xFFEB0000` (`NEORV32_CFS->REG[]` in C). Word accesses only; offsets in bytes.

| Offset | Name | Access | Description |
|---|---|---|---|
| `0x00` | CTRL | r/w | `[0]` START (write 1, reads 0), `[1]` RESET (engine and buffer pointers), `[3:2]` activation: `00` ReLU, `01` leaky ReLU, `1x` none, `[4]` POOL_EN, `[5]` POOL_MODE: `0` max, `1` average, `[6]` IRQ_EN |
| `0x04` | STATUS | r | `[0]` BUSY, `[1]` DONE (cleared by START, RESET or any write to STATUS) |
| `0x08` | IH | r/w | input height, 3…255 |
| `0x0C` | IW | r/w | input width, 3…255 |
| `0x10` | IC | r/w | input channels |
| `0x14` | OC | r/w | output channels |
| `0x18` | KS | r | kernel size, always 3 |
| `0x1C` | STRIDE | r/w | `[1:0]` stride 1…3 (0 means 1), `[2]` padding bit (stored, not implemented) |
| `0x20` | PERF_CYC | r | cycles of the last layer |
| `0x24` | PERF_OPS | r | operations of the last layer: 18 per 3×3 patch and input channel |
| `0x28` | WDATA | w | 4 packed INT8 weights to the weight buffer; pointer += 4 |
| `0x2C` | FDATA | w | 4 packed INT8 input values to the feature buffer; pointer += 4 |
| `0x30` | RESULT | r | 4 packed INT8 outputs from output word RADDR; RADDR += 1 |
| `0x34` | RADDR | r/w | output read pointer, word index |
| `0x38` | QUANT | r/w | `[4:0]` requantisation shift, reset value 8 |
| `0x3C` | BDATA | w | one INT32 bias to the bias buffer; pointer += 1 |
| `0x40` | WADDR | r/w | weight write pointer, bytes |
| `0x44` | FADDR | r/w | feature write pointer, bytes |
| `0x48` | BADDR | r/w | bias write pointer, index |

Layer computed for each output channel `oc` and output position:

```
acc = bias[oc] + Σ_ic Σ_kr Σ_kc  w[oc][ic][kr][kc] · x[ic][r·S + kr][c·S + kc]
y   = act( sat8( acc >>> shift ) )
out = y, or the 2×2 max / average of four neighbouring y when POOL_EN = 1
```

Buffers: weights 4 KB `[oc][ic][3][3]`, input feature map 8 KB `[ic][h][w]`, output feature map 8 KB `[oc][h][w]`, 64 biases. Valid convolution only.
