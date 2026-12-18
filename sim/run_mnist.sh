#!/usr/bin/env bash
# =============================================================================
# NeurISA - MNIST benchmark: build sw/app/mnist_demo and run it on the simulated
# SoC. Prints per-digit predictions and cycles for the software, custom
# instruction and CNN accelerator paths, and the speedups. Log: sim/build/mnist.log
# (about 8 minutes on two cores; the software path dominates).
# FAST_MUL=1 sim/run_mnist.sh repeats it with NEORV32's DSP multiplier (log: mnist_fastmul.log).
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${BUILD:-$ROOT/sim/build}"
"$ROOT/sim/build_fw.sh" mnist -I "$ROOT/sw/app/mnist_demo" \
  "$ROOT/sw/app/mnist_demo/main.c" "$ROOT/sw/lib/neurisa_cnn.c"
LOG="$BUILD/mnist.log"
if [ "${FAST_MUL:-0}" = "1" ]; then LOG="$BUILD/mnist_fastmul.log"; fi
"$ROOT/sim/run_soc.sh" "$BUILD/mnist.bin" | tee "$LOG"
