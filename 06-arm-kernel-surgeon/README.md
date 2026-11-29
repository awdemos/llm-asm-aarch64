# 06 — ARM Kernel Surgeon

**Status: M6 DONE (all milestones complete)** — an ARM-native, from-scratch
counterpart to [04-ring1-kernel-surgeon](../04-ring1-kernel-surgeon/) (which
is AMD SVM/x86-64-only by design). The EL2 surgeon (`hv/boot.S` +
`hv/engine_shim.S` + the repo's zero-libc AArch64 Qwen3 engine) boots an
**unmodified Debian Linux 6.12.118 arm64** guest under `qemu-system-aarch64
-M virt,virtualization=on` (TCG) with **stage-2 isolation**, a **serial HUD
mux**, and the full **Mode-B surgical loop**: a hardware breakpoint traps a
guest fault, the state is dumped, **Qwen3-0.6B (Q8) generates a 3-line
decision on a second vCPU at EL2** (guest frozen), and the surgeon acts on it
— including **PATCH_WORD**, validating and writing a patch into guest text so
a fatal crash is healed and the guest *continues*. The **training pipeline**
is complete: a 725-scenario arm64 fault corpus, a 3-tier verifier (L1 static
A64-safety / L2 policy / **L3 rerun-in-a-bare-metal-guest**), and an SFT →
GRPO loop that trains Qwen3-0.6B from **0% (base) to 100% L1/L2 pass@1 on the
held-out test split**. See [DESIGN.md](DESIGN.md) §11–17 for the bring-up logs.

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
