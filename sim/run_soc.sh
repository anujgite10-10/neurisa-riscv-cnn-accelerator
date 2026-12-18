#!/usr/bin/env bash
# =============================================================================
# NeurISA - cycle-accurate simulation of the whole SoC running a program
# =============================================================================
# NEORV32 (VHDL) and the two NeurISA bindings are converted to a Verilog netlist
# with GHDL's synthesis; the NeurISA modules stay black boxes there. Verilator
# then simulates the netlist together with the NeurISA Verilog (custom
# instruction unit and CNN accelerator) and prints the program's UART output.
#
# The processor configuration is the board's (rtl/top/neurisa_soc.vhd). Two
# settings differ, neither of which changes cycle counts: the program is
# preloaded into IMEM instead of uploaded through the bootloader, and the clock
# frequency reported to software is lowered so UART output takes fewer cycles.
#
# usage:  sim/run_soc.sh <program.bin>   (NEORV32 executable, e.g. from sim/build_fw.sh)
# needs:  GHDL >= 4.1 with --synth, Verilator >= 5.0, Python 3
# env:    NEORV32_HOME (default rtl/neorv32), BUILD (default sim/build), GHDL (default ghdl)
#         FAST_MUL=1 simulates NEORV32 with its DSP multiplier instead of the board's
#         bit-serial one (CPU_FAST_MUL_EN), for comparison
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NEO="${NEORV32_HOME:-$ROOT/rtl/neorv32}"
BUILD="${BUILD:-$ROOT/sim/build}"
GHDL="${GHDL:-ghdl}"
BIN="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
NAME="$(basename "$BIN" .bin)"
FCLK=307200  # clock value reported to software: one UART bit = 16 cycles
FASTMUL_GENERIC=""
if [ "${FAST_MUL:-0}" = "1" ]; then
  FASTMUL_GENERIC="-gCPU_FAST_MUL_EN=true"
  NAME="${NAME}_fastmul"
fi
W="$BUILD/ghdl_$NAME"
RN="$ROOT/rtl/neurisa"

if [ ! -f "$NEO/rtl/core/neorv32_top.vhd" ]; then
  echo "NEORV32 not found in $NEO (git submodule update --init, or set NEORV32_HOME)" >&2
  exit 1
fi
mkdir -p "$BUILD"
rm -rf "$W"
mkdir -p "$W"

python3 "$ROOT/sim/mkimage.py" "$BIN" "$W/neorv32_imem_image.vhd" > /dev/null

for f in "$NEO"/rtl/core/*.vhd; do
  case "$(basename "$f")" in
    neorv32_cpu_alu_cfu.vhd|neorv32_cfs.vhd|neorv32_imem_image.vhd) continue ;;
  esac
  "$GHDL" -i --std=08 --workdir="$W" --work=neorv32 "$f"
done
"$GHDL" -i --std=08 --workdir="$W" --work=neorv32 \
  "$RN/neorv32_cpu_alu_cfu.vhd" "$RN/neorv32_cfs.vhd" "$W/neorv32_imem_image.vhd"
"$GHDL" -i --std=08 --workdir="$W" --work=work "$ROOT/rtl/top/neurisa_soc.vhd"
"$GHDL" -m --std=08 --workdir="$W" -P"$W" --work=work neurisa_soc > "$W/analyze.log" 2>&1 || true
"$GHDL" --synth --std=08 --workdir="$W" -P"$W" --work=work --out=verilog \
  -gBOOT_MODE_SELECT=2 -gCLOCK_FREQUENCY=$FCLK $FASTMUL_GENERIC neurisa_soc > "$W/neurisa_soc_netlist.v" 2> "$W/synth.log"

verilator --binary --timing -j 0 -O2 -Wno-fatal -Wno-lint -Wno-style -Wno-MULTIDRIVEN -Wno-UNOPTFLAT \
  --top-module tb_soc --Mdir "$BUILD/obj_$NAME" -o "sim_$NAME" \
  "$ROOT/sim/tb_soc.v" "$W/neurisa_soc_netlist.v" \
  "$RN/neurisa_cfu.v" "$RN/neurisa_cfs_cnn.v" "$RN/cnn_controller.v" \
  "$RN/cnn_conv_engine.v" "$RN/cnn_activation.v" "$RN/cnn_pool_engine.v" > "$BUILD/verilator_$NAME.log" 2>&1

"$BUILD/obj_$NAME/sim_$NAME"
