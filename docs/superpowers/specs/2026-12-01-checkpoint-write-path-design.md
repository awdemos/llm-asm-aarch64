# Design: Checkpoint write path (Option C) for the Bare-Metal AArch64 OS

Date: 2026-12-01. Status: awaiting approval.
See `docs/adversarial-review-2026-12-01-writable-fs-options.md` for the three-option review; Option C was chosen.

## intent

Persist model/session state so the booted OS can resume from a checkpoint across reboots. The main filesystem stays read-only and trusted; the checkpoint path is narrow, auditable, and separable.

## non-goals

- No general-purpose writable FS (that's why this is Option C, not A or B).
- No block-device / storage backend — persistence may eventually need one, but v1 writes to RAM-resident slots (lost on reboot); durability is a follow-up with a block driver.
- No writes from the model directly — the kernel executes all checkpoint ops.
- No general file/directory tree.

## constraints

- Pure AArch64 asm, zero C/libc (repo convention).
- All writes land in a fixed, non-executable region (arena in .bss, redzone never aliases image/model/executable regions).
- The model is untrusted: tool-call args are adversarial input; all validation is at the kernel/API boundary.

## Approaches

A. Write path in linear-record FS — rejected (no atomicity/integrity/rollback; is a distraction from the constrained C design).
B. FAT/ext2 — rejected (complexity, no journal, broad writable surface).
C (chosen). Separate narrow checkpoint region with atomic commit + per-slot integrity.

## Design

- Storage: N checkpoint slots, each fixed size `CHECKPOINT_SLOT_SIZE` (default 1 MiB). Slots are .bss (RAM) for v1; a block-backed variant is a later, separate backend.
- Format per slot:
  `[0..8)  magic u64 ("CKSPT")`
  `[8..12) version u32 (1)`
  `[12..16) sequence u32 (monotonic)`
  `[16..24) length u64 (bytes of payload)`
  `[24..32) payload_hash u64 (FNV-1a, inlined, same algorithm as Phase 5)`
  `[32..)   payload (length bytes)`
  `[k..)   commit_marker u32 ("OK1") — written LAST`
- Atomicity: writes go to a shadow slot first (one spare slot of size S), then the kernel issues a verified write-then-commit. On boot, a slot with a mismatched/absent magic or commit marker is ignored.
- Read path: on boot/resume, kernel validates magic/version/length/hash/commit marker/generation before using — rejection is fail-closed.
- Writes: fixed slot selector 0..N-1, explicit overflow/len checks at the API boundary (`len <= CHECKPOINT_SLOT_SIZE` and `len == stored length` and `offset+len <= region`), then copy, hash, and commit-marker-write. Audit counter (attempts, failures, last generation) in a small counter block.
- Tool-call surface: `checkpoint.save(slot, payload_ref, len)` and `checkpoint.load(slot) -> {magic, version, length, hash, payload}`; `checkpoint.list` returns slot generations. Model emits `TOOL: checkpoint.save <slot> <len>` — the kernel holds the payload. No model-controlled offsets/lengths beyond the bounded selection.

## What's still left to the builder

- Exact slot count, slot size, and where the region lives (.bss vs initrd-indexed variant) — builder's call unless user overrides.
- The precise tool-call grammar and how prompts ask for it.
- The checkpoint payload format — likely KV-cache + chat-history serialization; can decide after first implementation and choose `KV-cache-only` first.
- Storage backend arrival (block device) is a separate doc.
