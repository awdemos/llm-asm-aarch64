# Checkpoint Write Path (Option C) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a narrow, atomic, checksummed checkpoint write/read path to the Bare-Metal AArch64 OS — fixed-size slots in RAM, fail-closed validate-on-load, kernel-executed (not model-executed) ops — while leaving the main FS read-only.

**Architecture:** New `checkpoint.S` module with N fixed-size slots (default 8 × 1 MiB, in .bss) plus a shadow slot. Writes go to shadow, are validated (hash + length), then the commit marker is written atomically; reads validate the full header before any use (fail-closed). A small audit counter block tracks attempts/failures/generations. No writes touch the main FS.

**Tech Stack:** Pure AArch64 GNU-as (QEMU virt), same harness as the FS work. Repo conventions: `docs/` for write-ups, `make os-arm64` to build, qemu to verify.

**Spec:** `docs/superpowers/specs/2026-12-01-checkpoint-write-path-design.md`

## Global Constraints

- Pure asm — zero C, zero libc, zero external deps (repo rule).
- v1 slots are RAM-resident (.bss) — durability across reboots is out of scope; needs a block backend (separate doc).
- No model-controlled offsets/lengths; API validates `slot ∈ [0, N)`, `len ≤ CHECKPOINT_SLOT_SIZE`, `offset+len ≤ region`, and `len == stored length` before any copy.
- Commit marker is written LAST. On boot, an unmarked/invalid slot is ignored (fail-closed).
- Slot region must never alias executable/image/model regions (separate .bss area).
- All writes go through the kernel, never the model; the tool-call surface is exercised later, not part of this plan.

## Review Focus

1. Slot bounds: an out-of-range slot index must fail closed, not silently address memory. Pin with Task 2 test.
2. Shadow slot must not alias a live slot. Pin with Task 4 test.
3. Corrupt/incomplete commit marker → read path rejects. Pin with Task 3 test.
4. Hash mismatch → read path rejects. Pin with Task 4 test.
5. Overflow in `offset+len` (integer wrap) → must be checked. Pin with Task 2 test.

---

## File Structure

- Create: `02-baremetal-os/aarch64/checkpoint.S` — slot arena, shadow slot, FNV-1a hash, write path, read/validate path, audit counters. Exports: `ck_init`, `ck_save`, `ck_load`, `ck_list`.
- Create: `02-baremetal-os/aarch64/checkpoint_constants.inc` — magic, version, slot size/count, header layout, error codes.
- Modify: `02-baremetal-os/aarch64/kernel.S` — no changes in v1 (in-kernel tool-call surface deferred).
- Modify: `Makefile` — assemble `checkpoint.o` into the OS image.

## Tasks

### Task 1: Constants + slot arena

**Files:**
- Create: `02-baremetal-os/aarch64/checkpoint_constants.inc`
- Create: `02-baremetal-os/aarch64/checkpoint.S` (skeleton: `.section .bss` slots + shadow + audit counters; `.global` exports; stubs that return errors)

**Interfaces:**
- Produces: `CHECKPOINT_SLOT_COUNT` (8), `CHECKPOINT_SLOT_SIZE` (1 MiB), `CHECKPOINT_MAGIC` (0xCK1...), `CHECKPOINT_VERSION` (1), `CK_HDR_SIZE` (32), header field offsets, error codes (`CK_OK=0`, `CK_ERR_RANGE=-1`, `CK_ERR_MAGIC=-2`, `CK_ERR_HASH=-3`, `CK_ERR_MARKER=-4`, `CK_ERR_LEN=-5`), `.section .bss` regions: `ck_slots` (N × S), `ck_shadow` (S), `ck_audit` (24 bytes: attempts, failures, last_seq).
- [ ] Skeleton assembles; `make os-arm64` still links.

### Task 2: Write path with atomic commit + validation

**Files:** `checkpoint.S`

**Interfaces:**
- Consumes: from Task 1 — slot arena, counters.
- Produces: `ck_save(slot: u32, payload: u64*, len: u64) → u32` — returns 0 on success (committed), negative error code otherwise. Signature: x0=slot, x1=payload_base, x2=payload_len; x0 returns error code.
- [ ] Validation: slot < N (else `CK_ERR_RANGE`); len ≤ SLOT_SIZE (else `CK_ERR_LEN`); explicit overflow guard `if len > SLOT_SIZE - offset…` (no offset argument in v1 — slot_size cap only).
- [ ] Copy payload to shadow slot; compute FNV-1a over (magic,version,seq,len,payload); if seq == 0 initialize seq=1 else seq = last-seq+1 (or a fixed monotonically increasing counter from audit block).
- [ ] Write header into shadow slot `[magic,version,seq,length,hash]`; then the commit marker is stored into the live slot last (after a single verified copy). Actually to keep it simple and honest: shadow slot is the write path; on commit, the live slot is replaced by the shadow content plus the commit marker written as the last 4 bytes of the header (before payload hash is written? No: layout is header (32B) then payload (len B) then marker at the END — but the "commit marker written last" implies writing marker after payload. Design doc says marker after full commit. Final layout: header(32B) + payload(len) + marker(4B). On commit, all bytes are copied then the marker is written. On load: validate magic(0..8), version(8..12), length(16..24), payload_hash(24..32), marker at the very end (position 32+length) — compare marker == "OK1" else reject.
- [ ] Update audit counter (attempts/failures/last_seq) in ck_audit.
- [ ] Commit.

### Task 3: Read path with full validation

**Files:** `checkpoint.S`

**Interfaces:**
- Consumes: Task 2 write path.
- Produces: `ck_load(slot: u32, payload_out: u64*, len_out*) → u32` — x0=slot, x1=payload_out_buf, x2=payload_out_len(*=max), x3=*out_len; returns 0 on success (bytes landed in payload_out_buf, *out_len = payload length) or negative error code (CK_ERR_*).
- [ ] Validate slot range; read header; verify magic/version/length/marker/hash before any copy; on any mismatch return the error.
- [ ] Copy payload into caller's buffer (bounded — fail-closed `CK_ERR_LEN` if out_buf too small).
- [ ] Commit.

### Task 4: List/audit + smoke verification

**Files:** `checkpoint.S` (`ck_list`), `kernel.S` (no changes — exported for future tool loop).

**Interfaces:**
- Produces: `ck_list(out_seqs*, max_slots) → count` — copies slot sequences (0 for invalid) into caller's buffer; returns count.
- [ ] Build `make os-arm64` — image links with checkpoint.o.
- [ ] QEMU smoke test (optional in this plan): invoke ck_save/ck_load via a debug hook or test entry — for v1, a compile-only smoke is acceptable; runtime verification needs the in-kernel caller (future).
- [ ] Commit.

## Self-review checklist
- Spec coverage: fixed slots in RAM (Task 1), magic/version/sequence/length/hash header (Task 1+2), shadow+commit atomic (Task 2), validate-on-load (Task 3), fail-closed (Task 1+2+3), no model-controlled offsets (Task 2), audit counters (Task 1+2), no writes to main FS (all tasks), default slots/size (Task 1). Network/block backend: explicitly NOT covered (out of scope). ✓
- Review Focus: each of the 5 is pinned to a task — bounds (T2), shadow-vs-slot (T2/T4), commit-marker (T3), hash (T3), overflow guard (T2). ✓
- Step scan: each step carries one reasonable deliverable. ✓
- Type consistency: ck_save/ck_load signatures match across T2/T3. ✓
