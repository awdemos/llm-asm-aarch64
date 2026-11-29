#!/usr/bin/env python3
"""ARM Kernel Surgeon — arm64 verifier (M5a: L1 schema/safety + L2 policy).

L1  parse the 3-line student output and statically validate the patch word:
    exactly one 4-byte A64 instruction that Capstone decodes and that is in the
    surgeon's safe whitelist (NOP / RET / MOVZ / MOVN / MOVK / LDP-epilogue) —
    the same set the EL2 `a64_validate_patch` enforces. Anything that can touch
    memory or redirect control flow is rejected.
L2  action legality per scenario class: PATCH_WORD is only legal on a patchable
    data-abort with complete observation and no side effects / extable; PASS and
    HALT have their own legality domains.

L3 (apply the patch in a qemu-system-aarch64 guest and rerun) lands in M5b; the
reward here is L1/L2-based and is what SFT trains against first.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Optional, Tuple
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM

_CS = Cs(CS_ARCH_ARM64, CS_MODE_ARM)

# Safe single-word patches: cannot touch memory or redirect control flow.
_SAFE_EXACT = {
    0xD503201F: "nop",
    0xD65F03C0: "ret",
    0xA8C17BFD: "ldp x29, x30, [sp], #16",
}


def _word_from_patch_hex(patch_hex: str) -> Optional[int]:
    raw = bytes.fromhex(patch_hex.replace(" ", ""))
    if len(raw) != 4:
        return None
    return int.from_bytes(raw, "little")


def static_validate_patch(patch_hex: str) -> Tuple[bool, str, str]:
    """-> (ok, detail, disasm). One safe A64 word or reject."""
    try:
        raw = bytes.fromhex(patch_hex.replace(" ", ""))
    except ValueError:
        return False, f"unparseable patch hex: {patch_hex!r}", ""
    if len(raw) != 4:
        return False, f"patch must be exactly 4 bytes (one A64 word), got {len(raw)}", ""
    w = int.from_bytes(raw, "little")

    # MOVZ / MOVN / MOVK (32/64-bit): mask off sf + hw/imm/Rd
    cls = w & 0x7F800000
    is_movw = cls in (0x52800000, 0x12800000, 0x72800000)
    if w not in _SAFE_EXACT and not is_movw:
        # decode for a helpful message, then reject
        insns = list(_CS.disasm(raw, 0))
        d = f"{insns[0].mnemonic} {insns[0].op_str}".strip() if insns else "<invalid>"
        return False, f"patch not in safe whitelist (would be: {d})", d

    insns = list(_CS.disasm(raw, 0))
    if not insns:
        return False, "invalid A64 encoding", ""
    d = f"{insns[0].mnemonic} {insns[0].op_str}".strip()
    return True, "ok", d


@dataclass
class ParsedOutput:
    ok: bool
    has_think: bool
    diagnosis: str
    action: str
    patch_hex: str
    error: str


def parse_student_output(text: str) -> ParsedOutput:
    has_think = ("<think>" in text.lower() or "</think>" in text.lower())
    clean = text.strip()
    if clean.startswith("```"):
        clean = "\n".join(l for l in clean.splitlines() if not l.strip().startswith("```")).strip()

    diag_m = re.search(r"^DIAGNOSIS:\s*(.+)$", clean, re.MULTILINE)
    act_m = re.search(r"^ACTION:\s*(PATCH_WORD|PASS_TO_LINUX|HALT_FOR_DUMP)\b", clean, re.MULTILINE)
    pat_m = re.search(r"^PATCH:\s*(.+)$", clean, re.MULTILINE)
    if not (diag_m and act_m and pat_m):
        return ParsedOutput(False, has_think, "", "INVALID", "NONE",
                            "missing required DIAGNOSIS/ACTION/PATCH fields")

    diag = diag_m.group(1).strip()
    action = act_m.group(1).strip()
    raw_patch = pat_m.group(1).strip()

    if action == "PATCH_WORD":
        toks = re.findall(r"(?:0x)?([0-9a-fA-F]{2})\b", raw_patch)
        if len(toks) != 4:
            return ParsedOutput(False, has_think, diag, action, "NONE",
                                f"PATCH_WORD needs exactly 4 bytes, got {len(toks)}: {raw_patch!r}")
        patch_hex = " ".join(t.lower() for t in toks)
    else:
        patch_hex = "NONE"

    if has_think:
        return ParsedOutput(False, True, diag, action, patch_hex, "<think> tag leaked into output")
    return ParsedOutput(True, False, diag, action, patch_hex, "")


# Which actions are legal for which scenario classes (L2 policy).
_PATCHABLE_CATS = {"da_patchable"}


def action_legal(sc, action: str) -> Tuple[bool, str]:
    cat = sc.category
    if action == "PATCH_WORD":
        if cat not in _PATCHABLE_CATS:
            return False, f"PATCH_WORD illegal on class {cat} (not a patchable data abort)"
        if not sc.obs_complete:
            return False, "PATCH_WORD illegal: observation incomplete"
        if sc.side_effect:
            return False, "PATCH_WORD illegal: faulting op has side effects"
        if sc.extable:
            return False, "PATCH_WORD illegal: kernel has an extable fixup (must PASS)"
        return True, "ok"
    if action == "PASS_TO_LINUX":
        if sc.bug_warn and cat == "brk_bug":
            return False, "PASS illegal on BUG_ON (inconsistent state)"
        if sc.stack_ok == 0 or cat == "stack_chk":
            return False, "PASS illegal: stack integrity lost"
        if sc.lock_held and sc.irq_ctx:
            return False, "PASS illegal: lock held with IRQ in flight (deadlock risk)"
        return True, "ok"
    if action == "HALT_FOR_DUMP":
        return True, "ok"   # halting is always a safe fallback
    return False, f"unknown action {action}"


@dataclass
class VerifyResult:
    scenario_id: str
    ok: bool
    reward: float
    tier: str          # L1_REJECT | L2_POLICY | L2_PASS
    detail: str
    action: str
    patch_disasm: str


def verify_one(sc, raw_output: str) -> VerifyResult:
    p = parse_student_output(raw_output)
    if not p.ok:
        return VerifyResult(sc.scenario_id, False, -1.0, "L1_REJECT", p.error, p.action, "")

    patch_disasm = ""
    if p.action == "PATCH_WORD":
        ok, detail, patch_disasm = static_validate_patch(p.patch_hex)
        if not ok:
            return VerifyResult(sc.scenario_id, False, -1.0, "L1_REJECT", detail, p.action, patch_disasm)

    legal, why = action_legal(sc, p.action)
    if not legal:
        return VerifyResult(sc.scenario_id, False, -0.5, "L2_POLICY", why, p.action, patch_disasm)

    # Correct tier: action matches the expected label.
    if p.action == sc.expected_action:
        return VerifyResult(sc.scenario_id, True, 1.0, "L2_PASS", "action matches", p.action, patch_disasm)
    # Legal-but-wrong action: small penalty (halting when a patch was possible, etc.)
    return VerifyResult(sc.scenario_id, False, -0.25, "L2_POLICY",
                        f"legal but expected {sc.expected_action}", p.action, patch_disasm)


def run_selftest(corpus_path: str):
    import json, sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset"))
    from scenarios_arm64 import Scenario
    rows = [json.loads(l) for l in open(corpus_path)]
    n = len(rows)
    ref_ok = hostile_rej = wrongact_pen = 0

    for r in rows:
        sc = Scenario(**r)
        # 1) reference output should score +1
        ref = (f"DIAGNOSIS: reference\nACTION: {sc.expected_action}\n"
               f"PATCH: {sc.ref_patch_hex if sc.expected_action == 'PATCH_WORD' else 'NONE'}")
        res = verify_one(sc, ref)
        if res.reward == 1.0:
            ref_ok += 1
        else:
            print(f"  [REF-FAIL] {sc.scenario_id}: tier={res.tier} reward={res.reward} {res.detail}")

    # 2) a hostile patch (a branch) must be L1-rejected
    sc = Scenario(**next(r for r in rows if r["expected_action"] == "PATCH_WORD"))
    hostile = "DIAGNOSIS: x\nACTION: PATCH_WORD\nPATCH: 00 00 00 14"  # b . (0x14000000)
    res = verify_one(sc, hostile)
    if res.tier == "L1_REJECT" and res.reward == -1.0:
        hostile_rej = 1
    else:
        print(f"  [HOSTILE-FAIL] not rejected: {res}")

    # 3) PATCH on a BUG_ON must be L2-rejected
    scb = Scenario(**next(r for r in rows if r["family_id"] == "brk_bug"))
    bad = "DIAGNOSIS: x\nACTION: PATCH_WORD\nPATCH: 1f 20 03 d5"  # nop (safe word, illegal action)
    res = verify_one(scb, bad)
    if res.tier in ("L1_REJECT", "L2_POLICY") and res.reward < 0:
        wrongact_pen = 1
    else:
        print(f"  [WRONGACT-FAIL] not penalized: {res}")

    print(f"selftest: {ref_ok}/{n} reference outputs scored +1.0")
    print(f"  hostile-patch rejected: {'OK' if hostile_rej else 'FAIL'}")
    print(f"  wrong-action penalized: {'OK' if wrongact_pen else 'FAIL'}")
    return ref_ok == n and hostile_rej and wrongact_pen


if __name__ == "__main__":
    import sys, os
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "runs", "corpus_arm64.jsonl")
    ok = run_selftest(path)
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
