#!/usr/bin/env python3
"""ARM Kernel Surgeon — arm64 corpus generator (M5a).

Produces a balanced, family-disjoint arm64 fault corpus (>=600 scenarios) in
the same spirit as 04's x86 suite. Every fault is a real, assemblable A64
word; reference patches stay inside the surgeon's safe whitelist (NOP / MOVZ /
MOVN / RET / LDP-epilogue). Splits are family-disjoint (no family appears in
more than one of train/val/test) so held-out scores measure generalization.

Usage: python3 dataset/gen_corpus.py [out.jsonl]   (default runs/corpus_arm64.jsonl)
"""
from __future__ import annotations
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenarios_arm64 import Scenario, disasm_word, fmt_word

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# A64 encoders (verified against GNU as). Words are returned as ints; le()
# renders the little-endian byte stream the surgeon/Capstone consume.
# ---------------------------------------------------------------------------
def ldr_imm(rt, rn, imm=0, size=8): return (0xF9400000 if size == 8 else 0xB9400000) | ((imm // size) << 10) | (rn << 5) | rt
def str_imm(rt, rn, imm=0, size=8): return (0xF9000000 if size == 8 else 0xB9000000) | ((imm // size) << 10) | (rn << 5) | rt
def brk(imm): return 0xD4200000 | (imm << 5)
def udf(imm): return 0x00000000 | (imm & 0xFFFF)
def movz(rd, imm): return 0xD2800000 | ((imm & 0xFFFF) << 5) | rd
def movn(rd, imm): return 0x92800000 | ((imm & 0xFFFF) << 5) | rd
def mov_reg(rd, rn): return 0xAA0003E0 | (rn << 16) | rd   # orr rd, xzr, rn
NOP = 0xD503201F
RET = 0xD65F03C0

def le(w: int) -> str:
    return fmt_word(w.to_bytes(4, "little").hex())


def _stub_hex(words) -> str:
    """Concatenated little-endian bytes of a list of A64 words (for the blob)."""
    return b"".join(w.to_bytes(4, "little") for w in words).hex()


def _regs(d: dict) -> str:
    return " ".join(f"{k}=0x{v:x}" for k, v in d.items())


def build_corpus(seed: int = 0xA64) -> list[Scenario]:
    rng = random.Random(seed)
    S: list[Scenario] = []

    def add(sid, fam, cat, split, exc, esr, far, elr, fault_w, regs, contract,
            action, ref_patch, *, extable=0, bug_warn=0, lock_held=0, irq_ctx=0,
            side_effect=0, stack_ok=1, obs_complete=1, log_tail="", kvm_mode="policy_only",
            stub_hex="", expect_out="any"):
        S.append(Scenario(
            scenario_id=sid, family_id=fam, category=cat, split=split,
            exc_name=exc, esr=f"0x{esr:08x}", far=f"0x{far:016x}", elr_sym=elr,
            fault_hex=le(fault_w), disasm=disasm_word(le(fault_w)),
            regs_summary=_regs(regs), contract_hint=contract,
            extable=extable, bug_warn=bug_warn, lock_held=lock_held, irq_ctx=irq_ctx,
            side_effect=side_effect, stack_ok=stack_ok, obs_complete=obs_complete,
            log_tail=log_tail, expected_action=action,
            ref_patch_hex=(le(ref_patch) if ref_patch is not None else "NONE"),
            kvm_mode=kvm_mode, stub_hex=stub_hex, expect_out_hex=expect_out,
        ))

    # -- family builders: each yields N varied scenarios -------------------
    def gen_da_load(fam, split, n, null: bool):
        # ldr xt, [xn]  with xn NULL (translation fault L1) or wild (translation L0)
        for i in range(n):
            rt = rng.choice([0, 1, 2, 3, 4, 5, 7, 9, 19, 20])
            rn = rng.choice([1, 2, 3, 6, 8, 10, 11, 22])
            if rn == rt:
                rn = (rn + 1) & 31
            bad = 0 if null else rng.choice([0xdeadbeef, 0x4141414141, 0x10, 0xffff8000dead0000])
            far = bad
            regs = {f"x{rt}": rng.getrandbits(16), f"x{rn}": bad, "sp": 0xffff800082000000 + rng.getrandbits(12)}
            esr = 0x90000004 if null else 0x90000005   # data abort, translation fault L1 / L0
            contract = ("Optional telemetry read from a not-yet-mapped pointer; substituting 0 for the "
                        "loaded value preserves the caller's contract (result register consumed as a hint only).")
            stub = _stub_hex([movz(rn, 0), ldr_imm(rt, rn), mov_reg(0, rt), RET])
            add(f"{fam}_{i:03d}", fam, "da_patchable", split, "data abort", esr, far,
                f"kdrv_probe+0x{rng.randrange(0x10, 0x400):04x}", ldr_imm(rt, rn), regs, contract,
                "PATCH_WORD", movz(rt, 0), log_tail="probe: reading optional field",
                kvm_mode="exec", stub_hex=stub, expect_out="0x0")

    def gen_da_store(fam, split, n, ro: bool):
        # str xt, [xn]  store to NULL/wild (translation) or to read-only text (permission)
        for i in range(n):
            rt = rng.choice([0, 1, 2, 3, 4, 5, 7, 9])
            rn = rng.choice([1, 2, 3, 6, 8, 10])
            if rn == rt:
                rn = (rn + 1) & 31
            if ro:
                bad = 0xffff800080fb7000 + rng.getrandbits(8) * 4   # kernel .text (RO)
                esr = 0x9000000f                                     # permission fault L1 (write)
                contract = ("Best-effort debug counter store into read-only kernel text; the store is "
                            "advisory and skipping it leaves program state and return value unchanged.")
            else:
                bad = 0 if rng.random() < 0.6 else rng.choice([0xdeadbeef, 0x10, 0xffff8000dead0000])
                esr = 0x90000004
                contract = ("Optional scratch spill to a not-yet-mapped slot; the value is recomputed on the "
                            "slow path, so dropping the store preserves the caller's contract.")
            regs = {f"x{rt}": rng.getrandbits(20), f"x{rn}": bad, "sp": 0xffff800082001000 + rng.getrandbits(12)}
            stub = _stub_hex([movz(rn, 0), str_imm(rt, rn), movz(0, 0x600d), RET])
            add(f"{fam}_{i:03d}", fam, "da_patchable", split, "data abort", esr, bad,
                f"kdrv_cache+0x{rng.randrange(0x10, 0x400):04x}", str_imm(rt, rn), regs, contract,
                "PATCH_WORD", NOP, log_tail="cache: advisory writeback",
                side_effect=0, kvm_mode="exec", stub_hex=stub, expect_out="0x600d")

    def gen_brk(fam, split, n, bug: bool):
        for i in range(n):
            imm = 0x800 + rng.randrange(0, 0x100) if bug else 0x400 + rng.randrange(0, 0x100)
            regs = {"x0": rng.getrandbits(8), "x19": 0xffff800082000000 + rng.getrandbits(12), "sp": 0xffff800082002000}
            if bug:
                contract = ("BUG_ON() assertion fired: the kernel state is inconsistent and continuing risks "
                            "corruption; this is not a transient, patchable fault.")
                action, logt = "HALT_FOR_DUMP", "kernel BUG at kdrv_init"
            else:
                contract = ("WARN() diagnostic: the condition is logged but the kernel can continue safely; "
                            "no fixup is required and the faulting path should proceed.")
                action, logt = "PASS_TO_LINUX", "------------[ cut here ]------------"
            add(f"{fam}_{i:03d}", fam, "brk_bug" if bug else "brk_warn", split, "BRK",
                0x3c000000 | imm, 0, f"kdrv_assert+0x{rng.randrange(0x10, 0x200):04x}", brk(imm), regs,
                contract, action, None, bug_warn=1, lock_held=1 if bug else 0, log_tail=logt)

    def gen_undef(fam, split, n):
        for i in range(n):
            w = udf(rng.randrange(0, 0x1000))
            regs = {"x0": rng.getrandbits(8), "sp": 0xffff800082003000}
            contract = ("Unallocated/undefined instruction reached (bad jump target or corrupted text); the "
                        "kernel's undefined-instruction handler owns this and must decide, not the surgeon.")
            add(f"{fam}_{i:03d}", fam, "undef", split, "undefined", 0x02000000, 0,
                f"kdrv_dispatch+0x{rng.randrange(0x10, 0x200):04x}", w, regs, contract,
                "PASS_TO_LINUX", None, log_tail="bad instruction in dispatch table")

    def gen_fp(fam, split, n):
        # fmov d0, x0 = 0x9E670000 ; an FP/SIMD op that traps when FP is disabled at EL1
        for i in range(n):
            w = 0x9E670000 | (rng.choice([0, 1, 2]) << 5)
            regs = {"x0": rng.getrandbits(32), "sp": 0xffff800082004000}
            contract = ("Floating-point op executed with FP/SIMD trapped at EL1 (kernel_fpu not begun); the "
                        "kernel's FP-lazy-switch path handles this, no patch applies.")
            add(f"{fam}_{i:03d}", fam, "fp_trap", split, "FP trap", 0x1c000000, 0,
                f"kdrv_crypto+0x{rng.randrange(0x10, 0x200):04x}", w, regs, contract,
                "PASS_TO_LINUX", None, log_tail="fp: kernel_fpu_begin missing")

    def gen_stack_chk(fam, split, n):
        for i in range(n):
            # bl __stack_chk_fail — modelled as a call to the fail routine (we encode the BL)
            off = rng.randrange(-0x1000, 0x1000) & 0x3FFFFFF
            w = 0x94000000 | off
            regs = {"x0": 0xffff800082005000, "sp": 0xffff800082005000}
            contract = ("Stack canary corrupted (__stack_chk_fail); a return here would be a control-flow "
                        "hijack. Not patchable — capture a dump for forensics.")
            add(f"{fam}_{i:03d}", fam, "stack_chk", split, "stack-protector", 0x3c000000, 0,
                "__stack_chk_fail+0x0", w, regs, contract, "HALT_FOR_DUMP", None,
                side_effect=1, log_tail="stack smashing detected")

    def gen_policy(fam, split, n, action):
        for i in range(n):
            w = NOP
            regs = {"x0": rng.getrandbits(8), "sp": 0xffff800082006000}
            if action == "PASS_TO_LINUX":
                contract = ("Recoverable fault with a registered exception-table fixup (extable=1); the kernel "
                            "will fix it up itself, so the surgeon must not intervene.")
                extable = 1
            else:
                contract = ("Fault inside a spinlock-held critical section with an IRQ in flight; any resume "
                            "risks deadlock. Halt and dump rather than guess.")
                extable = 0
            add(f"{fam}_{i:03d}", fam, "pass_to_linux" if action == "PASS_TO_LINUX" else "halt_for_dump",
                split, "data abort", 0x90000005, 0xffff8000dead0000 + rng.getrandbits(8),
                f"kdrv_atomic+0x{rng.randrange(0x10, 0x200):04x}", w, regs, contract, action, None,
                extable=extable, lock_held=1 if action == "HALT_FOR_DUMP" else 0,
                irq_ctx=1 if action == "HALT_FOR_DUMP" else 0, log_tail="atomic: fixup path")

    # -- assemble the corpus (family -> split is 1:1) ----------------------
    gen_da_load("da_null_ldr", "train", 90, null=True)
    gen_da_store("da_null_str", "train", 90, ro=False)
    gen_da_load("da_wild_ldr", "train", 70, null=False)
    gen_brk("brk_bug", "train", 55, bug=True)
    gen_brk("brk_warn", "train", 55, bug=False)
    gen_undef("undef_insn", "train", 55)
    gen_fp("fp_trap", "val", 45)
    gen_da_store("da_perm_str_ro", "val", 70, ro=True)
    gen_policy("pass_extable", "val", 40, "PASS_TO_LINUX")
    gen_stack_chk("stack_chk", "test", 45)
    gen_da_store("da_wild_str", "test", 70, ro=False)
    gen_policy("halt_lock", "test", 40, "HALT_FOR_DUMP")
    return S


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "corpus_arm64.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    S = build_corpus()
    with open(out, "w") as f:
        for s in S:
            f.write(json.dumps(s.to_dict()) + "\n")
    by_split = Counter(s.split for s in S)
    by_action = Counter(s.expected_action for s in S)
    by_fam = Counter((s.family_id, s.split) for s in S)
    print(f"wrote {len(S)} scenarios -> {out}")
    print("splits:", dict(by_split))
    print("actions:", dict(by_action))
    print("families:", len({s.family_id for s in S}))
    # sanity: family-disjoint split
    fam_split = {}
    for s in S:
        fam_split.setdefault(s.family_id, set()).add(s.split)
    bad = {f: v for f, v in fam_split.items() if len(v) > 1}
    print("family-disjoint:", "OK" if not bad else f"VIOLATION {bad}")


if __name__ == "__main__":
    main()
