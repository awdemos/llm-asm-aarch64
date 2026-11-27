# Phase 2 AArch64 Bare-Metal OS Port — IN PROGRESS

This directory holds the native AArch64 port of the Phase 2 bare-metal OS.
It is **not complete** as of 2026-11-26.

## Scope of the port

- `boot.S` — EL1 entry (qemu-system-aarch64 `-kernel`), no Multiboot, no GDT/IDT, no x86 page tables
- `linker.ld` — ELF ARM64 at 0x40080000 (QEMU virt), `ENTRY(_start)`
- `drivers.S` — PL011 serial console (0x09000000) replaces VGA text; PS/2/keyboard replaced by serial input
- `kernel.S` — boot banner + copy of the replacement strings (`asm-llm-aarch64`), REPL over serial
- `runtime.S` — bump allocator + formatting primitives (ported to AArch64 ABI)
- `smp.S` — GIC-based SMP (replaces ACPI MADT + Local APIC INIT-SIPI-SIPI)
- inference — wired to the AArch64 Phase 1 engine in `aarch64/` (model_init / transformer_forward / argmax_f32 / sample_top_p), not the x86-64 `shared/` sources

## Status

| Component | Status |
|---|---|
| Boot entry + linker | in progress |
| Serial console | in progress |
| Kernel banner + REPL | in progress |
| Inference engine wiring (Phase 1 engine) | in progress |
| SMP | in progress |
| Boot verification under `qemu-system-aarch64` | done (banner + REPL prompt print; x86 parity pending) |

The x86-64 baseline in the parent directory remains fully functional and is the reference target for parity.
