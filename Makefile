# ================================================================================
# NeurISA - build and test entry points
# ================================================================================
#   make selftest    sw/app/selftest   -> neorv32_exe.bin (board demo)
#   make mnist       sw/app/mnist_demo -> neorv32_exe.bin (MNIST, three modes)
#   make bench       sw/app/benchmark  -> neorv32_exe.bin (conv layer benchmark)
#   make tests       Verilog unit testbenches in Icarus Verilog
#   make sim-mnist   MNIST benchmark on the simulated SoC (GHDL + Verilator)
#   make clean
# Software needs the xPack riscv-none-elf toolchain and the NEORV32 submodule
# (git submodule update --init). Upload a neorv32_exe.bin through the NEORV32
# bootloader at 19200 baud, for example with upload_uart.py.
# ================================================================================

APPS = selftest mnist_demo benchmark

.PHONY: all selftest mnist bench tests sim-mnist clean help

all: selftest mnist bench

selftest:
	$(MAKE) -C sw/app/selftest exe

mnist:
	$(MAKE) -C sw/app/mnist_demo exe

bench:
	$(MAKE) -C sw/app/benchmark exe

tests:
	sim/run_tests.sh

sim-mnist:
	sim/run_mnist.sh

clean:
	for a in $(APPS); do $(MAKE) -C sw/app/$$a clean_all; done
	rm -rf sim/build

help:
	@sed -n '2,13p' Makefile
