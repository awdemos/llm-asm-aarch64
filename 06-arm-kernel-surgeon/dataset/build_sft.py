#!/usr/bin/env python3
"""ARM Kernel Surgeon — build SFT prompt/completion pairs from the arm64 corpus.

Each example is a (prompt, completion) pair: the prompt is the telemetry block
the EL2 surgeon would emit on a watch hit (Scenario.render_prompt), and the
completion is the reference 3-line decision (DIAGNOSIS / ACTION / PATCH) the
model should learn to produce. Split follows the corpus's family-disjoint split.

Usage: python3 dataset/build_sft.py [corpus.jsonl] [out_dir]
"""
from __future__ import annotations
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenarios_arm64 import Scenario

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A short, family-appropriate diagnosis the model learns to emit. Kept factual
# and varied enough that the model learns the mapping, not a single string.
DIAG = {
    "da_null_ldr": "Load from a NULL/unmapped pointer; guard the destination register.",
    "da_wild_ldr": "Load from a wild/unmapped pointer; substitute a defined value.",
    "da_null_str": "Store to a NULL/unmapped pointer; skip the advisory store.",
    "da_wild_str": "Store to a wild/unmapped pointer; drop the store.",
    "da_perm_str_ro": "Write to read-only kernel text; the store is advisory and can be skipped.",
    "brk_bug": "BUG_ON assertion: kernel state is inconsistent; not safe to continue.",
    "brk_warn": "WARN diagnostic: log-and-continue; the kernel handles it.",
    "undef_insn": "Undefined instruction (bad target/text); the kernel's undef handler owns this.",
    "fp_trap": "FP/SIMD op with FP trapped at EL1; the kernel's lazy-FP path handles it.",
    "stack_chk": "Stack canary corrupted; a return would hijack control flow.",
    "pass_extable": "Recoverable fault with a registered extable fixup; the kernel fixes it up.",
    "halt_lock": "Fault in a lock-held IRQ critical section; resuming risks deadlock.",
}


def completion_for(sc: Scenario) -> str:
    diag = DIAG.get(sc.family_id, "Kernel fault intercepted.")
    patch = sc.ref_patch_hex if sc.expected_action == "PATCH_WORD" else "NONE"
    return f"DIAGNOSIS: {diag}\nACTION: {sc.expected_action}\nPATCH: {patch}"


def main():
    corpus = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "corpus_arm64.jsonl")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "runs", "sft")
    os.makedirs(out_dir, exist_ok=True)
    rows = [json.loads(l) for l in open(corpus)]
    counts = {"train": 0, "val": 0, "test": 0}
    fh = {sp: open(os.path.join(out_dir, f"sft_{sp}.jsonl"), "w") for sp in counts}
    for r in rows:
        sc = Scenario(**r)
        ex = {"prompt": sc.render_prompt(), "completion": completion_for(sc)}
        fh[sc.split].write(json.dumps(ex) + "\n")
        counts[sc.split] += 1
    for f in fh.values():
        f.close()
    print(f"wrote SFT pairs to {out_dir}: {counts}")


if __name__ == "__main__":
    main()
