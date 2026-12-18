# NeurISA - board self-test and template classifier (neurisa_demo.bin)
#   make exe      -> neorv32_exe.bin, upload through the NEORV32 bootloader (19200 baud)
# Uses NEORV32's build system and the xPack riscv-none-elf toolchain.
NEORV32_HOME ?= ../../../rtl/neorv32
MARCH        ?= rv32imac_zicsr_zifencei
APP_SRC      ?= main.c
APP_INC      ?= -I . -I ../../lib
USER_FLAGS   += -Wl,--defsym,__neorv32_rom_size=64k -Wl,--defsym,__neorv32_ram_size=64k
include $(NEORV32_HOME)/sw/common/common.mk
