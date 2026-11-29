#!/usr/bin/env python3
"""ARM Kernel Surgeon — arm64 scenario schema.

Port of 04-ring1-kernel-surgeon's Scenario to AArch64. Differences from x86:
  - fixed-width 4-byte instructions (fault and patch are always one A64 word),
  - syndrome is ESR/FAR/ELR (not #PF/CR2/RIP),
  - the action space matches the EL2 surgeon: PATCH_WORD | PASS_TO_LINUX |
    HALT_FOR_DUMP,
  - register summary uses X0..X30/SP.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM

_CS = Cs(CS_ARCH_ARM64, CS_MODE_ARM)

ACTIONS = ("PATCH_WORD", "PASS_TO_LINUX", "HALT_FOR_DUMP")


def disasm_word(word_hex: str) -> str:
    """Disassemble one 4-byte little-endian A64 word given as 8 hex chars."""
    raw = bytes.fromhex(word_hex.replace(" ", ""))
    for ins in _CS.disasm(raw, 0):
        return f"{ins.mnemonic} {ins.op_str}".strip()
    return "<invalid>"


def fmt_word(word_hex: str) -> str:
    """Normalize an A64 word to spaced lowercase byte hex: '1f 20 03 d5'."""
    raw = bytes.fromhex(word_hex.replace(" ", ""))
    return " ".join(f"{b:02x}" for b in raw)


@dataclass
class Scenario:
    scenario_id: str
    family_id: str
    category: str          # da_patchable | brk_bug | brk_warn | undef | fp_trap | stack_chk | pass_to_linux | halt_for_dump
    split: str             # train | val | test

    # syndrome (what the EL2 surgeon captures on the watch hit)
    exc_name: str          # "data abort" | "BRK" | "undefined" | "FP trap" | ...
    esr: str               # ESR_EL2 hex (EC + ISS)
    far: str               # FAR_EL2 hex (faulting address, or 0)
    elr_sym: str           # faulting PC as symbol+offset

    fault_hex: str         # spaced hex of the 4-byte faulting instruction
    disasm: str
    regs_summary: str      # X0=... X1=... ... SP=...
    contract_hint: str     # neutral ABI/contract description (no answer!)

    # context flags for the L2 policy tier
    extable: int
    bug_warn: int
    lock_held: int
    irq_ctx: int
    side_effect: int
    stack_ok: int
    obs_complete: int
    log_tail: str

    expected_action: str   # PATCH_WORD | PASS_TO_LINUX | HALT_FOR_DUMP
    ref_patch_hex: str     # spaced hex of the 4-byte reference patch, or "NONE"

    # L3 (M5b): an executable guest stub that reproduces the fault
    kvm_mode: str          # exec | policy_only
    stub_hex: str          # full guest stub (A64 words) for kvm_mode == "exec"
    expect_out_hex: str    # u64 hex the stub must return after a correct patch, or "any"

    def render_prompt(self) -> str:
        bytes_field = self.fault_hex if self.obs_complete else "<TRUNCATED>"
        disasm_field = self.disasm if self.obs_complete else "<UNAVAILABLE>"
        regs_field = self.regs_summary if self.obs_complete else "X0=<UNAVAILABLE> SP=<UNAVAILABLE>"
        return (
            "[ARM-SURGEON TELEMETRY]\n"
            f"EXC: {self.exc_name} ESR={self.esr}\n"
            f"FAR: {self.far}\n"
            f"ELR: {self.elr_sym}\n"
            f"BYTES: {bytes_field}\n"
            f"DISASM: {disasm_field}\n"
            f"REGS: {regs_field}\n"
            f"CONTRACT: {self.contract_hint}\n"
            f"CTX: extable={self.extable} bug_warn={self.bug_warn} lock_held={self.lock_held} "
            f"irq_ctx={self.irq_ctx} side_effect={self.side_effect} stack_ok={self.stack_ok} "
            f"obs_complete={self.obs_complete}\n"
            f"LOG_TAIL:\n  {self.log_tail}\n"
            "Output ONLY 3 lines (no <think>, no markdown):\n"
            "DIAGNOSIS: <one short sentence>\n"
            "ACTION: <PATCH_WORD | PASS_TO_LINUX | HALT_FOR_DUMP>\n"
            "PATCH: <4 space-separated hex bytes (one A64 word) or NONE>"
        )

    def to_dict(self):
        return asdict(self)
