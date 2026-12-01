# FS-Neutral Read-Only Filesystem for the Bare-Metal AArch64 OS — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (or subagent-driven-development) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an FS-neutral, read-only filesystem layer to the Phase 2 AArch64 bare-metal OS, with custom linear-record FS and initrd-index backends, pluggable via a boot-time vtable.

**Architecture:** A new `fs.S` module exposes a vtable of `{fs_open, fs_read, fs_stat}` plus a `fs_mount_*` selector. Kernel never touches a backend directly; `kernel.S` is rewired to obtain the model blob through `fs_open/fs_read` instead of direct initrd assumptions. Two read-only backends are compiled in: (a) custom linear-record FS (header block: magic/count/record-size, then fixed-size records, indexed by record number); (b) initrd-index (an embedded index over the existing `-initrd` blob). Network FS is an interface slot, explicitly unimplemented.

**Tech Stack:** Pure AArch64 assembly (GNU `as`/`ld`, QEMU virt), no C, no libc. Repo conventions: `docs/` for write-ups, `make os-arm64` to build, qemu harness to verify.

**Spec:** Short design approved in-session (2026-12-01): FS-neutral interface, custom linear-record + initrd-index backends, read-only, AArch64-only v1.

## Global Constraints

- Read-only in v1 — no write/append path anywhere.
- Pure asm + linker script changes only; no C runtime.
- AArch64 port only (`02-baremetal-os/aarch64/`); x86-64 baseline untouched.
- No SMP, no KV-cache persistence, no model-endpoint hardening (later tasks).
- Backends: linear-record + initrd-index. Network FS: interface slot only, documented as future work.
- Use existing symbols (`g_initrd_start/end`, `serial_write`, `parse_u64`) — do not rewrite them.

## Review Focus

1. Malformed/absent record FS header (bad magic, zero count, record size mismatch) must fail cleanly, not crash — pin with a unit test of `fs_open` paths.
2. Reads past end of initrd blob must return an error, not silently return garbage.
3. Records addressed by index out of range must return an error.
4. Vtable dispatch must work with whichever backend is selected (default initrd-index, matching today's boot flow).

---

## File Structure

- Create: `02-baremetal-os/aarch64/fs.S` — FS vtable + initrd-index + linear-record backends; exports `fs_mount_default`, `fs_open`, `fs_read`, `fs_stat`.
- Create: `02-baremetal-os/aarch64/fs_constants.inc` — magic numbers, header layout, error codes.
- Modify: `02-baremetal-os/aarch64/kernel.S` — replace direct `g_initrd_start/end` model-load call with a call through the FS interface (default backend = initrd-index, same behavior as today).
- Modify: `02-baremetal-os/aarch64/Makefile` (or top-level Makefile `os-arm64` target) — assemble `fs.o` into the image.
- Test: extend existing boot verification path; `make os-arm64-run` must still boot and chat (bench) with identical output shape.

## Tasks

### Task 1: FS constants + vtable scaffolding

**Files:**
- Create: `02-baremetal-os/aarch64/fs_constants.inc`
- Create: `02-baremetal-os/aarch64/fs.S` (skeleton)

**Interfaces:**
- Produces: `fs_constants.inc` — `FS_MAGIC` (0x464E4C4D53 = "FNLMS"), `FS_HDR_SIZE` (16), `FS_ERR_*` codes (`FS_ERR_OK=0`, `FS_ERR_BAD_MAGIC`, `FS_ERR_RANGE`, `FS_ERR_BAD_ARGS`, `FS_ERR_NO_FS`), `FS_VTABLE_SIZE` (3 * 8 = 24 bytes of function pointers).
- Produces: `fs.S` exports `fs_mount_default()` (fills the vtable with the initrd-index backend), `fs_open(records_base, records_end)`, `fs_read(handle, offset, buf, len)`, `fs_stat(handle)`.
- [ ] Write failing "build" step: `make os-arm64` must fail to link until `fs.o` is assembled (expected) — then wire the Makefile/assemble `fs.S`.
- [ ] Implement the skeleton so `make os-arm64` links.

### Task 2: Initrd-index backend (default)

**Files:** `02-baremetal-os/aarch64/fs.S`, `fs_constants.inc`

- [ ] `fs_open`: reads `g_initrd_start/g_initrd_end`, validates non-null, fills a small handle struct {base, size, record_size=0}. Returns 0 on success, non-zero on error.
- [ ] `fs_read(handle, offset, buf, len)`: bounds-check `offset+len <= size`, else `FS_ERR_RANGE`; copy via byte loop or `rep movsb`-style AArch64 loop; return number of bytes read (>=0) or negative error.
- [ ] `fs_stat(handle)`: returns `{base, size}` via 2 words.
- Commit.

### Task 3: Linear-record backend

**Files:** `fs.S`, `fs_constants.inc`

- [ ] `fs_open_record(base, size)`: validate header magic, record_count, record_size (`size == 16 + count*record_size`), else `FS_ERR_BAD_MAGIC`/`FS_ERR_RANGE`.
- [ ] `fs_read_record(handle, idx, offset_in_record, buf, len)`: bounds check idx<count, then copy.
- [ ] Unit-testable entry points that return error codes.
- Commit.

### Task 4: Kernel wiring — model load through FS interface

**Files:** `kernel.S` (model-init call site), `fs.S`

- [ ] Replace the direct `g_initrd_*` model load with: `fs_open(&handle)` → `model_init(handle.base, handle.len, ctx)`; propagate error with `msg_err_model`.
- [ ] Verify behavior is unchanged (`make os-arm64-run` bench still works).
- Commit.

### Task 5: Boot verification

- [ ] Run `make os-arm64-run`; confirm identical boot banner + 64-token bench output shape vs. pre-change baseline.
- Commit (if any changes).

## Self-review checklist
- Spec coverage: FS-neutral interface (Task 1), read-only (all tasks), linear-record backend (Task 3), initrd-index backend (Task 2), no SMP/persistence/hardening (Global Constraints). Network FS excluded. ✓
- Review Focus: header-malformed case (Task 3 test), initrd overrun (Task 2 bounds check + test), record-index out of range (Task 3), vtable dispatch (Task 1 + Task 4). Each is pinned to a task. ✓
