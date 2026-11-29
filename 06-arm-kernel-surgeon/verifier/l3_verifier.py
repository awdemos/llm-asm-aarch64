#!/usr/bin/env python3
"""ARM Kernel Surgeon — L3 verifier (M5b).

Applies a candidate patch to a self-contained fault stub and reruns it in a
minimal bare-metal arm64 guest (verifier/l3_harness.S) under qemu-system-aarch64.
PASS iff the patched stub runs to completion and returns the expected sentinel;
FAIL if it still faults (bad patch) or returns the wrong value.

The stub is a tiny A64 function that sets up its own bad pointer, performs the
faulting op at `patch_off`, and returns a sentinel; the harness runs it with the
MMU on and page 0 unmapped so a NULL/wild access really takes a translation fault.
"""
from __future__ import annotations
import os
import struct
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HARNESS_IMG = os.path.join(ROOT, "build", "l3_harness.img")
HARNESS_ELF = os.path.join(ROOT, "build", "l3_harness.elf")
IMAGE_BASE = 0x40080000
QEMU = ["qemu-system-aarch64", "-M", "virt", "-cpu", "max", "-m", "256",
        "-nographic", "-no-reboot", "-monitor", "none", "-nic", "none"]
MAGIC_NOPATCH = 0xFFFFFFFF


def blob_offset() -> int:
    """File offset of `blob` in the flat image (= vaddr - image base)."""
    nm = subprocess.check_output(["nm", HARNESS_ELF]).decode()
    for line in nm.splitlines():
        p = line.split()
        if len(p) >= 3 and p[-1] == "blob":
            return int(p[0], 16) - IMAGE_BASE
    raise RuntimeError("blob symbol not found in harness ELF")


def build_harness():
    """Assemble + link the harness image if missing."""
    if os.path.exists(HARNESS_IMG):
        return
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    o = os.path.join(ROOT, "build", "l3_harness.o")
    subprocess.run(["as", os.path.join(HERE, "l3_harness.S"), "-o", o], check=True)
    subprocess.run(["ld", "-T", os.path.join(HERE, "l3_harness.ld"), o, "-o", HARNESS_ELF],
                   check=True, stderr=subprocess.DEVNULL)
    subprocess.run(["objcopy", "-O", "binary", HARNESS_ELF, HARNESS_IMG], check=True)


def run_l3(stub: bytes, patch_off: int, patch_word: int, expect_out: int,
           timeout_s: float = 12.0) -> str:
    """-> 'PASS' | 'FAIL fault' | 'FAIL value' | 'ERROR ...'."""
    build_harness()
    if len(stub) > 4000:
        return "ERROR stub too large"
    blob = struct.pack("<QQIQ", len(stub), patch_off, patch_word & 0xFFFFFFFF,
                       0)  # placeholder, expect_out written below
    blob = struct.pack("<QQ", len(stub), patch_off)
    blob += struct.pack("<I", patch_word & 0xFFFFFFFF)
    blob += b"\x00" * 4                      # pad to 8
    blob += struct.pack("<Q", expect_out & 0xFFFFFFFFFFFFFFFF)
    blob += stub

    img = bytearray(open(HARNESS_IMG, "rb").read())
    off = blob_offset()
    img[off:off + len(blob)] = blob
    with tempfile.NamedTemporaryFile(suffix=".img", delete=False) as f:
        f.write(img)
        tmp = f.name
    # The harness prints a marker then idles (no clean poweroff at EL1), so read
    # the serial stream until a marker appears, then kill qemu.
    proc = subprocess.Popen(QEMU + ["-kernel", tmp], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    out = b""
    import time
    deadline = time.time() + timeout_s
    try:
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            out += line
            if b"L3 PASS" in out or b"L3 FAIL" in out:
                break
    finally:
        proc.kill()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        os.unlink(tmp)
    out = out.decode(errors="replace")
    if "L3 PASS" in out:
        return "PASS"
    if "L3 FAIL fault" in out:
        return "FAIL fault"
    if "L3 FAIL value" in out:
        return "FAIL value"
    return "ERROR no-marker: " + out.strip()[-120:]


def assemble_stub(asm_body: str) -> bytes:
    """Assemble an A64 stub body (no header) into raw bytes."""
    with tempfile.TemporaryDirectory() as d:
        s = os.path.join(d, "s.S")
        o = os.path.join(d, "s.o")
        b = os.path.join(d, "s.bin")
        open(s, "w").write(".text\n.global _s\n_s:\n" + asm_body + "\n")
        subprocess.run(["as", s, "-o", o], check=True)
        subprocess.run(["objcopy", "-O", "binary", "--only-section=.text", o, b], check=True)
        return open(b, "rb").read()


if __name__ == "__main__":
    # Self-test: a NULL-deref stub, run unpatched (must fault) and patched (must pass).
    stub_asm = """
    mov x1, xzr          // bad pointer = NULL
    ldr x0, [x1]         // <-- faulting load (patch_off = 4)
    mov x0, #0x600d      // sentinel if we survive
    ret
    """
    stub = assemble_stub(stub_asm)
    patch_off = 4
    MOVZ_X0_0 = 0xD2800000   # movz x0, #0  (the guard patch)

    r_unpatched = run_l3(stub, patch_off, MAGIC_NOPATCH, 0x600D)
    r_patched = run_l3(stub, patch_off, MOVZ_X0_0, 0x600D)
    r_nop = run_l3(stub, patch_off, 0xD503201F, 0x600D)  # nop leaves x0 stale -> wrong value path
    print(f"unpatched (expect fault): {r_unpatched}")
    print(f"movz guard (expect PASS): {r_patched}")
    print(f"nop (x0 stale -> expect PASS since sentinel overwrites): {r_nop}")
    ok = (r_unpatched == "FAIL fault") and (r_patched == "PASS")
    print("L3 SELFTEST", "PASS" if ok else "FAIL")
