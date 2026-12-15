# llm-asm-aarch64 — Feature Parity Goals vs alesha-pro/llm.asm

Date: 2026-12-08
Audience: anyone auditing how far this port is from upstream's feature set.

## Scope (confirmed with user)

- Phases 01-05 (CPU-facing engine, bare-metal OS, trainer, surgeons) are the
  parity target. The GPU engine (upstream `00-engine`) is out of scope.
- "Verified" means: the phase's own build path succeeds and its committed
  verification harness passes on this host. Where the host architecture does
  not match the target (x86_64 host vs AArch64 target), verification is
  cross-build + `qemu-aarch64` user-mode only — never claimed as native.

## Status (2026-12-08)

| Phase | Target | Build | Verified | Notes |
|---|---|---|---|---|
| 01-qwen3-inference | AArch64 ELF | OK (cross) | PASS | `test_math` 7/7 kernels, `test_threads`, model header check, real inference run under qemu-aarch64 (TCG). x86-64 baseline also builds + passes `test_math` and a live inference run. |
| 02-baremetal-os | AArch64 ELF+IMG | OK (cross) | NOT VERIFIED | Boot via `qemu-system-aarch64 -M virt` produces no serial output on this host. No aarch64 KVM (`-enable-kvm` rejected: `invalid accelerator kvm`); TCG boot is silent with and without initrd. Likely needs the on-hardware KVM arm64 host it was developed on. x86-64 ELF builds. ISO not built (no GRUB toolchain: `grub-mkstandalone` missing). |
| 03-minigpt-train | AArch64 ELF | OK (cross) | PASS | Full PyTorch CPU reference suite passes under qemu-aarch64: forward loss 0 diff, all-21 gradients cosine 1.0000000000, 10-step AdamW trajectory max diff 2.4e-07, -t1/t8/t16 bit-exact. Synthetic corpus used (build/tiny.txt), not the real 4-minute TinyShakespeare benchmark. x86-64 baseline builds and trains. |
| 04-ring1-kernel-surgeon | x86-64 AMD SVM | n/a here | NOT VERIFIED | x86-64/nested-SVM only by design (upstream identical). Needs KVM + nested SVM. Hermetic; no AArch64 target by design. |
| 05-ebpf-jev | upstream Linux 6.12 eBPF LSM | n/a for parity | PARTIAL | Upstream/this repo claim AArch64 working via `testbed/build-arm64.sh`. Not re-run here (needs an arm64 guest VM). Cannot claim parity without that run. |
| 06-arm-kernel-surgeon | AArch64 EL2 | n/a | NOT VERIFIED HERE | Phase README/DESIGN.md claim M6 DONE (M0-M6). Not verified from this host. Top-level README staleness fixed 2026-12-08 (label was DESIGN, now M6 DONE per phase docs). |

## Goals (in priority order)

1. **Make Phase 2 boot verifiable from this host.** The bare-metal AArch64
   ELF builds but cannot visibly boot under TCG. Investigate (serial/PL011
   init before DTB parse, initrd handshake, kernel wait loop) and add a boot
   smoke test that prints a known sentinel line within a bounded TCG window.
   If it cannot be made to boot under TCG in this environment, record it as a
   known-blocked item with the evidence, not as a pass.
2. **Phase 05 parity on the arm64 guest** — run `testbed/build-arm64.sh` and
   record the output; do not claim parity without it.
3. **Phase 06 hygiene** — confirm the phase's own M0-M6 evidence (DESIGN.md
   bring-up logs) matches the tree, and leave the top-level table consistent.
4. **Phase 03 full-corpus benchmark** — re-run the PyTorch reference on the
   real TinyShakespeare corpus (4-minute run) — replaces the synthetic-corpus
   verification with an in-repo benchmark.
5. **Documentation** — keep the top-level README table, each phase README, and
   this file consistent; never present a design/stub as a shipped feature.

## What "feature parity" does not mean here

- Not "GPU engine ported to AArch64" (out of scope; see Goal 1+).
- Not "every upstream x86-64 benchmark re-measured on this host" (no aarch64
  KVM here; qemu-user TCG is 100x slower).
- Not "upstream marketing numbers re-derived" — numbers in upstream README
  are hardware-specific; this repo must not copy them.

## Verification quick reference (this host)

Cross toolchain: `aarch64-elf-as` / `aarch64-elf-ld` (brew aarch64-elf-binutils).
User-mode emulation: `qemu-aarch64` (scripts in `scripts/` and `Makefile`
`arm64-*` targets do not shim qemu for you — run binaries under qemu-aarch64).
System emulation: `qemu-system-aarch64` — present but no KVM; TCG only.

```bash
make arm64 AARCH64_AS=aarch64-elf-as AARCH64_LD=aarch64-elf-ld
make os-arm64 AARCH64_AS=aarch64-elf-as AARCH64_LD=aarch64-elf-ld
make train-arm64 AARCH64_AS=aarch64-elf-as AARCH64_LD=aarch64-elf-ld
```
