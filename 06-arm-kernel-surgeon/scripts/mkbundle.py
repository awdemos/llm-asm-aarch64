#!/usr/bin/env python3
"""Pack a guest bundle for the ARM Kernel Surgeon.

Layout (all u64 little-endian header, blobs 4 KiB aligned):
  [0]  magic "ASURGBUN"
  [8]  kernel_off, [16] kernel_size
  [24] initrd_off, [32] initrd_size
  [40] watch_va   (M2: guest VA to trap, 0 = no watch)
  [48] text_va    (M2: guest _text VA, for VA->PA of the watch point)
  [56] policy     (M2: 0 = PASS, 1 = HALT-and-wait-for-key)

Usage: mkbundle.py VMLINUZ INITRD OUT [WATCH_VA TEXT_VA POLICY]
Hex or decimal accepted for the numeric args.
"""
import struct
import sys

MAGIC = int.from_bytes(b"ASURGBUN", "little")
HDR = 4096


def main():
    if len(sys.argv) not in (4, 7):
        raise SystemExit(__doc__)
    kernel = open(sys.argv[1], "rb").read()
    initrd = open(sys.argv[2], "rb").read()
    watch_va = text_va = policy = 0
    if len(sys.argv) == 7:
        watch_va = int(sys.argv[4], 0)
        text_va = int(sys.argv[5], 0)
        policy = int(sys.argv[6], 0)
    koff = HDR
    ioff = (koff + len(kernel) + 4095) & ~4095
    hdr = struct.pack("<8Q", MAGIC, koff, len(kernel), ioff, len(initrd),
                      watch_va, text_va, policy)
    with open(sys.argv[3], "wb") as f:
        f.write(hdr.ljust(HDR, b"\0"))
        f.write(kernel)
        f.write(b"\0" * (ioff - koff - len(kernel)))
        f.write(initrd)
    print(f"bundle: kernel={len(kernel)} initrd={len(initrd)} "
          f"watch={watch_va:#x} policy={policy} -> {sys.argv[3]}")


if __name__ == "__main__":
    main()
