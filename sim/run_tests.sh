#!/usr/bin/env bash
# =============================================================================
# NeurISA - unit testbenches in Icarus Verilog (the same files run in Vivado
# xsim through vivado/sim.tcl). Exits non-zero if any check fails.
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${BUILD:-$ROOT/sim/build}"
RN="$ROOT/rtl/neurisa"
mkdir -p "$BUILD"

iverilog -g2005 -o "$BUILD/cfu_tb" "$ROOT/tb/sim/cfu_tb.v" "$RN/neurisa_cfu.v"
vvp -n "$BUILD/cfu_tb" | tee "$BUILD/cfu_tb.log"

iverilog -g2005 -o "$BUILD/cnn_cfs_tb" "$ROOT/tb/sim/cnn_cfs_tb.v" "$RN/neurisa_cfs_cnn.v" \
  "$RN/cnn_controller.v" "$RN/cnn_conv_engine.v" "$RN/cnn_activation.v" "$RN/cnn_pool_engine.v"
vvp -n "$BUILD/cnn_cfs_tb" | tee "$BUILD/cnn_cfs_tb.log"

grep -q "ALL TESTS PASSED" "$BUILD/cfu_tb.log"
grep -q "ALL TESTS PASSED" "$BUILD/cnn_cfs_tb.log"
echo "unit tests: all passed"
