# 06 — ARM Kernel Surgeon

**Status: M1 DONE** — an ARM-native, from-scratch counterpart to
[04-ring1-kernel-surgeon](../04-ring1-kernel-surgeon/) (which is AMD
SVM/x86-64-only by design). The EL2 surgeon (`hv/boot.S`, ~1,400 lines of
GNU-as) boots an **unmodified Debian Linux 6.12.118 arm64** guest under
`qemu-system-aarch64 -M virt,virtualization=on` (TCG) with **stage-2
isolation on** (`HCR_EL2.VM=1`): the surgeon's own 32 MiB is unmapped to the
guest, guest RAM is RW, and the PL011 UART page is stage-2 read-only so every
guest console byte is trapped and muxed through the surgeon (serial HUD).
Boots to `JEV_GUEST_SUCCESS` + clean poweroff in ~15 s (`make run`), with a
poweroff HUD line (`console bytes / uart-writes / s2-violations=0`). See
[DESIGN.md](DESIGN.md) §11–12 for the M0/M1 bring-up logs and TCG pitfalls.

A bare-metal **ARM EL2 hypervisor** that boots an unmodified arm64 Linux as
its guest, intercepts fatal kernel faults (data/instruction aborts, `BRK`
BUG/WARN paths, SError) at the panic funnel before the guest dies, runs a
quantized LLM on spare cores to choose `PATCH_WORD` / `PASS_TO_LINUX` /
`HALT_FOR_DUMP`, statically validates the fixed-width A64 patch, writes it
into guest text through stage-2, and resumes the guest.

Key reuses from this repo:

- Phase 2's bare-metal AArch64 bootstrap (`boot.S`, PL011, DTB) → the EL2 payload skeleton
- Phase 1/2's zero-libc NEON Q8 inference engine → the surgeon's brain (Qwen3-0.6B `.asmbin`)
- 04's 3-action safety policy, SFT→GRPO training loop, and 3-tier verifier shape
- 05's docker-built arm64 guest testbed pattern

See **[DESIGN.md](DESIGN.md)** for the full architecture: EL2 world switch,
stage-2 memory map, the fault-interception design (Mode B panic-funnel
execute-traps for v1, Mode A vector-table mediation for v2), the A64 patch
validator, the arm64 fault corpus plan, milestones M0–M6, and open
questions.
