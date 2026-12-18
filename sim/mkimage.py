#!/usr/bin/env python3
"""Convert a NEORV32 executable (.bin, as made by sw/tools/image_gen.py) into a
NEORV32 v1.12.9 IMEM image package (neorv32_imem_image.vhd), so a program can be
preloaded into instruction memory for simulation (BOOT_MODE_SELECT = 2).

usage: python3 sim/mkimage.py <program.bin> <neorv32_imem_image.vhd>
"""
import struct
import sys


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    sig, base, size, checksum = struct.unpack("<4I", data[:16])
    if sig != 0x214F454E or base != 0:
        sys.exit(f"{src}: not a NEORV32 executable for address 0 (signature 0x{sig:08x}, base 0x{base:08x})")
    payload = data[16:16 + size]
    if len(payload) != size or size % 4:
        sys.exit(f"{src}: truncated or misaligned image")
    words = struct.unpack("<%dI" % (size // 4), payload)
    if (~sum(words)) & 0xFFFFFFFF != checksum:
        sys.exit(f"{src}: checksum mismatch")
    depth = 1
    while depth < len(words):  # power-of-two ROM, like NEORV32's image_gen
        depth *= 2
    with open(dst, "w") as f:
        f.write("library ieee;\nuse ieee.std_logic_1164.all;\n\npackage neorv32_imem_image is\n\n")
        f.write(f"type rom_t is array (0 to {depth - 1}) of std_ulogic_vector(31 downto 0);\n")
        f.write(f"constant image_size_c : natural := {size};\n")
        f.write("constant image_data_c : rom_t := (\n")
        f.write(",\n".join('x"%08x"' % w for w in words))
        f.write(",\nothers => (others => '0')\n);\n\nend neorv32_imem_image;\n")
    print(f"{dst}: {size} bytes")


if __name__ == "__main__":
    main()
