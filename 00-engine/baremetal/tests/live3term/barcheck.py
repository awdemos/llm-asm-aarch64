# SPDX-License-Identifier: MIT
import re
import sys
from pathlib import Path

name = sys.argv[1]
raw = Path(name + ".serial").read_text(errors="replace")
pci = Path(name + ".pci").read_text()
vid, did = "10de", "2204"
want = {0: 1 << 24, 1: 1 << 35, 3: 1 << 25}
(row,) = [
    l for l in raw.splitlines() if "device:vendor=00000000" + (did + vid).upper() in l
]
dev = pci.split("PCI device " + vid + ":" + did)[1].split("Bus  ")[0]
print(name, row)
for i, size in want.items():
    m = re.search(
        r"BAR%d: (32|64) bit (prefetchable )?memory at 0x([0-9a-f]+) \[0x([0-9a-f]+)\]"
        % i,
        dev,
    )
    assert m, dev
    base, last = int(m[3], 16), int(m[4], 16)
    assert last - base + 1 == size
    assert f"BAR{i:016X}={base:016X} size={size:016X}" in row
    print(f"BAR{i} {m[1]}-bit base={base:#x} size={size:#x} MATCH")
print("BAR match PASS", name)
