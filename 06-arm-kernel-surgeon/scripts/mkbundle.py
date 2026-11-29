#!/usr/bin/env python3
"""Pack a guest bundle for the ARM Kernel Surgeon.

Layout (all u64 little-endian header, blobs 4 KiB aligned):
  [0]  magic "ASURGBUN"
  [8]  kernel_off, [16] kernel_size
  [24] initrd_off, [32] initrd_size

Usage: mkbundle.py VMLINUZ INITRD OUT
"""
import struct
import sys

MAGIC = int.from_bytes(b"ASURGBUN", "little")
HDR = 4096


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    kernel = open(sys.argv[1], "rb").read()
    initrd = open(sys.argv[2], "rb").read()
    koff = HDR
    ioff = (koff + len(kernel) + 4095) & ~4095
    hdr = struct.pack("<5Q", MAGIC, koff, len(kernel), ioff, len(initrd))
    with open(sys.argv[3], "wb") as f:
        f.write(hdr.ljust(HDR, b"\0"))
        f.write(kernel)
        f.write(b"\0" * (ioff - koff - len(kernel)))
        f.write(initrd)
    print(f"bundle: kernel={len(kernel)} initrd={len(initrd)} -> {sys.argv[3]}")


if __name__ == "__main__":
    main()
