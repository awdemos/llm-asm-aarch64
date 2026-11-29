# Phase 2 AArch64 Bare-Metal OS Port — DONE

This directory holds the native AArch64 port of the Phase 2 bare-metal OS.
It boots and chats under `qemu-system-aarch64` (verified on NVIDIA DGX Spark with KVM).

## Scope of the port

- `boot.S` — ARM64 Image header + EL2→EL1 entry, 1:1 MMU, DTB parser (qemu-system-aarch64 `-kernel`); no Multiboot, no GDT/IDT
- `linker.ld` — ELF ARM64 at 0x40080000 (QEMU virt), `ENTRY(_start)`
- `drivers.S` — PL011 serial console (0x09000000) replaces VGA text; PS/2/keyboard replaced by serial input
- `kernel.S` — boot banner + `asm-llm-aarch64` strings, serial REPL (`/clear`, `/think`, `/nothink`, `/bench`, `/quit`)
- `runtime.S` — bump allocator + formatting primitives (ported to AArch64 ABI)
- inference — wired to the AArch64 Phase 1 engine in `aarch64/` (model_init / transformer_forward / argmax_f32 / sample_top_p) via a `BARE_METAL` ifdef, not the x86-64 `shared/` sources
- SMP — not ported; secondary cores are parked (single-core inference)

## Build & run

```bash
make os-arm64        # build/asm-llm-os-aarch64.elf
make os-arm64-img    # build/asm-llm-os-aarch64.img (raw ARM64 Image)
make os-arm64-run    # qemu-system-aarch64 -M virt -cpu host -enable-kvm -m 2G -smp 4 \
                     #   -kernel build/asm-llm-os-aarch64.img \
                     #   -initrd models/qwen3-0.6b-q8_0.asmbin -append 'bench' -nographic
```

## Status

| Component | Status |
|---|---|
| Boot entry + linker | DONE |
| Serial console (PL011) | DONE |
| Kernel banner + REPL | DONE |
| Inference engine wiring (Phase 1 engine) | DONE |
| SMP | parked secondaries (single-core) |
| Boot verification under `qemu-system-aarch64` | DONE — 64-token bench generation with stats |

The x86-64 baseline in the parent directory remains fully functional and is the reference target for parity.
