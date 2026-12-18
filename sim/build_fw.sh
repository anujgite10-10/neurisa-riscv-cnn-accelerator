#!/usr/bin/env bash
# =============================================================================
# NeurISA - build a NEORV32 program (same compiler flags as NEORV32's common.mk
# and the board build), linked for the board's 64 KB IMEM and 64 KB DMEM.
# Output: sim/build/<name>.elf and sim/build/<name>.bin (NEORV32 executable,
# uploadable through the bootloader or simulated with sim/run_soc.sh).
#
# usage:  sim/build_fw.sh <name> <app sources and -I flags...>
# env:    RISCV_PREFIX (default riscv-none-elf-, the xPack toolchain)
#         PICOLIBC=1 for Ubuntu's riscv64-unknown-elf-gcc + picolibc
#         NEORV32_HOME (default rtl/neorv32), BUILD (default sim/build)
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NEO="${NEORV32_HOME:-$ROOT/rtl/neorv32}"
BUILD="${BUILD:-$ROOT/sim/build}"
PREFIX="${RISCV_PREFIX:-riscv-none-elf-}"
NAME="$1"
shift
mkdir -p "$BUILD"

FLAGS="-march=rv32imac_zicsr_zifencei -mabi=ilp32 -Os -Wall -ffunction-sections -fdata-sections"
FLAGS="$FLAGS -nostartfiles -mno-fdiv -mstrict-align -mbranch-cost=10 -ffp-contract=off -g"
LIBSRC=$(ls "$NEO"/sw/lib/source/*.c)
EXTRA=""
if [ "${PICOLIBC:-0}" = "1" ]; then
  FLAGS="$FLAGS --specs=picolibc.specs"
  LIBSRC=$(ls "$NEO"/sw/lib/source/*.c | grep -v neorv32_newlib.c)
  EXTRA="-L/usr/lib/picolibc/riscv64-unknown-elf/lib/release/rv32imac/ilp32"
fi

"${PREFIX}gcc" $FLAGS -I "$NEO/sw/lib/include" -I "$ROOT/sw/lib" \
  "$NEO/sw/common/crt0.S" $LIBSRC "$@" \
  -T "$NEO/sw/common/neorv32.ld" -Wl,--gc-sections \
  -Wl,--defsym,__neorv32_rom_size=64k -Wl,--defsym,__neorv32_ram_size=64k \
  $EXTRA -lm -lc -lgcc -o "$BUILD/$NAME.elf"
"${PREFIX}size" "$BUILD/$NAME.elf"
python3 "$ROOT/sw/tools/image_gen.py" -i "$BUILD/$NAME.elf" -o "$BUILD/$NAME.bin" -t exe > /dev/null
echo "$BUILD/$NAME.bin"
