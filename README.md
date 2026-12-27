# llm.asm

<!-- product-intro-video -->
<a href="https://github.com/awdemos/llm-asm-aarch64/releases/download/intro-video/awdemos-llm-asm-aarch64-intro.mp4"><img src="https://github.com/awdemos/llm-asm-aarch64/releases/download/intro-video/awdemos-llm-asm-aarch64-preview.gif" alt="LLM ASM AArch64 intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/llm-asm-aarch64/releases/download/intro-video/awdemos-llm-asm-aarch64-intro.mp4">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/llm-asm-aarch64/releases/download/intro-video/awdemos-llm-asm-aarch64-poster.jpg">Poster image</a></p>
<!-- /product-intro-video -->


Three LLM projects written in pure assembly, with AArch64 (GNU `as` + NEON) as the shipping target. No C, no C++, no Rust, no libc, no libm, and no runtime dependencies in the assembly phases.

All three phases are ported to AArch64 and verified on NVIDIA DGX Spark (Cortex-X925/A725): the Phase 1 inference engine, the Phase 2 bare-metal OS (`02-baremetal-os/aarch64/`, boots under `qemu-system-aarch64`), and the Phase 3 Mini-GPT trainer (`03-minigpt-train/aarch64/`). The x86-64 sources and binaries stay in this repo as a verified baseline.

## Contents

- [What is here](#what-is-here)
- [Quick start](#quick-start)
- [Phase 1: Qwen3-0.6B inference](#phase-1-qwen3-06b-inference)
- [Phase 2: bare-metal Qwen3-0.6B OS](#phase-2-bare-metal-qwen3-06b-os)
- [Phase 3: Mini-GPT training from scratch](#phase-3-minigpt-training-from-scratch)
- [Phase 4: Ring -1 kernel surgeon (x86-64)](#phase-4-ring-1-kernel-surgeon-x86-64)
- [Phase 5: eBPF LSM decision model](#phase-5-ebpf-lsm-decision-model)
- [Phase 6: ARM kernel surgeon](#phase-6-arm-kernel-surgeon)
- [AArch64 NEON port](#aarch64-neon-port)
- [Web chat UI](#web-chat-ui)
- [Live output](#live-output)
- [Repository layout](#repository-layout)
- [System requirements](#system-requirements)
- [Architecture and verification](#architecture-and-verification)
- [License](#license)

## What is here

The x86-64 baseline is hand-written `nasm` assembly (`17,252` lines): math kernels, AVX2+FMA+F16C GEMM/GEMV, BPE tokenizer, thread pool, bare-metal SMP kernel, analytical backward pass, AdamW, and a Braille TUI.

| Project | Binary | Size | Deps | Key numbers |
|---|---|---:|---:|---|
| **[01-qwen3-inference/](01-qwen3-inference/)** | `build/asm-llm` | **14,712 B** *(14,008 B `FAST_Q8=0`)* | **0** | Static Linux ELF running `Qwen/Qwen3-0.6B` (Q8_0, built-in BPE tokenizer, GQA + QK-Norm + RoPE + SwiGLU, single-shot and `--chat` multi-turn KV-cache REPL). **`FAST_Q8=1` (default):** **`0.99965`** cosine and **64/64** exact greedy tokens vs PyTorch FP32. |
| **[02-baremetal-os/](02-baremetal-os/)** | `build/asm-llm-os.elf` | **24,252 B** *(23,612 B `FAST_Q8=0`)* | **0** | Bootable bare-metal `Qwen3-0.6B` OS with no Linux or Windows. Multiboot 1 -> Long Mode -> AVX2/FMA/F16C -> ACPI/APIC SMP -> VGA + PS/2 + COM1 multi-turn KV-cache chat (`/clear`, `/think`, `/bench`). **AArch64 port done** (`02-baremetal-os/aarch64/`, ARM64 Image + DTB + PL011 serial, boots in `qemu-system-aarch64`). |
| **[03-minigpt-train/](03-minigpt-train/)** | `build/asm-gpt-train` | **32,944 B** | **0** | From-scratch FP32 Mini-GPT trainer and sampler. Register-blocked `6x16` AVX2+FMA SGEMM, full analytical backward pass (**`1.0000000000`** cosine across all 21 gradient tensors vs PyTorch CPU), decoupled AdamW, **27,662 train tok/s**, live 80x24 Braille TUI, `val_loss 4.19 -> 1.51` on TinyShakespeare in 4 min. |
| **[04-ring1-kernel-surgeon/](04-ring1-kernel-surgeon/)** | `04-ring1-kernel-surgeon/build/surgeon.elf` | **75,424 B** | **0** *(freestanding NASM + zero-libc C)* | Bare-metal Type-1 AMD SVM hypervisor (`Ring -1`) running beneath unmodified Linux `5.15` (`Ring 0`) with an embedded **MiniCPM5-2B `Q4_K_M`** engine across 24 LAPIC SMP cores, NPT memory isolation, live `efifb` HUD, static x86-64 patch validator, and single-level KVM verifier RL. **97.54% pass@1** (`119/122` unseen test scenarios, `0%` dangerous continues) vs **16.39%** base. |
| **[05-ebpf-jev/](05-ebpf-jev/)** | `05-ebpf-jev/ml/out/ebpf_jev_model.bin` | **21,280 B** *(INT8 weights)* | **0** *(in-kernel eBPF LSM)* | Fixed-point INT8 recurrent decision model (`64 -> 64 -> 4` + FNV-1a 3-gram embeddings) running directly inside four Linux `6.12.118` eBPF LSM hooks (`21,457` verified insns / 1M limit, `0` floats, `0` tail calls, `0` userspace RTT). Carries 32-byte `h[32]` state in `BPF_MAP_TYPE_TASK_STORAGE` across `fork()`/`execve()`, blocks secret exfiltration with `-EPERM` at **5.65 µs** median hook latency (**12.25 µs** p99), **0** false denies / 1,000 across 3,840 unseen workflows (**75%** strict-gate recall vs **50%** stateless, **0.947** evasion F1), **500/500** `0-LSB` parity, and live atomic weight hot-swap. **AArch64: working** (build auto-detects arch; live 6.12 arm64 guest verification passes via `testbed/build-arm64.sh`). |
| **[06-arm-kernel-surgeon/](06-arm-kernel-surgeon/)** | - | - | - | **M6 done** (see the phase README and DESIGN.md; milestones M0-M6 in [DESIGN.md](06-arm-kernel-surgeon/DESIGN.md)). ARM-native counterpart to Phase 4: a bare-metal **ARM EL2 hypervisor** (stage-2 isolation, PSCI/GICv3) that boots unmodified arm64 Linux, intercepts fatal faults at the panic funnel via stage-2 execute-traps, runs the repo's bare-metal NEON Q8 engine (Qwen3-0.6B) to choose `PATCH_WORD`/`PASS_TO_LINUX`/`HALT_FOR_DUMP`, validates fixed-width A64 patches statically, and resumes the guest. Full architecture, milestones, and open questions in [DESIGN.md](06-arm-kernel-surgeon/DESIGN.md). |

Phases 1 to 3 are pure assembly. Phases 4 and 5 mix assembly with C where assembly does not cover the job (freestanding zero-libc C in Phase 4, eBPF C in Phase 5). Phase 6 is described in its own [DESIGN.md](06-arm-kernel-surgeon/DESIGN.md).

Two further directories, `inkling-asm/` and `needle3-asm/`, are separate experiments that each carry their own `README.md`; `inkling-asm/` also has an `ARCHITECTURE.md` and a `reference/` folder of Python scripts for golden captures and reference forwards.

## Quick start

Clone the repo and build the x86-64 baseline with `make all`:

```bash
git clone https://github.com/awdemos/llm-asm-aarch64.git
cd llm-asm-aarch64
make all          # x86-64 baseline (also builds on AArch64 hosts)
```

On an AArch64 machine (the ship target), build and verify the three ported phases:

```bash
make arm64-check        # Phase 1 engine + unit tests
make os-arm64-img       # Phase 2 bootable ARM64 Image (make os-arm64-run to boot it)
make train-arm64-check  # Phase 3 trainer + full PyTorch verification suite
python3 scripts/web_chat.py --port 8000   # web chat UI on 0.0.0.0:8000
```

Full port documentation: **[docs/AARCH64.md](docs/AARCH64.md)**.

## Phase 1: Qwen3-0.6B inference

Run Qwen3-0.6B inference from a 14 KB static ELF (`01-qwen3-inference/`):

```bash
# Export compact .asmbin v2 (FP16 block scales, 613.66 MiB; or --scale-dtype fp32 for legacy v1)
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
# Build with FAST_Q8=1 (default: INT8xINT8 AVX2 + parallel GQA) or FAST_Q8=0 (exact FP32 activations)
make inference FAST_Q8=1
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 128 -t 16
# Or start an interactive multi-turn chat preserving the KV-cache across turns:
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t 16
```

Setup, model download, CLI flags, and benchmarks: **[01-qwen3-inference/README.md](01-qwen3-inference/README.md)**.

## Phase 2: bare-metal Qwen3-0.6B OS

Boot a bare-metal Qwen3-0.6B OS in 24 KB (`02-baremetal-os/`):

```bash
make os FAST_Q8=1
make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16
# Or build a bootable BIOS+UEFI ISO for QEMU / Proxmox VE:
make os-iso MODEL=models/qwen3-0.6b-q8_0.asmbin
```

QEMU KVM, bootable ISO, and 0 GB disk Proxmox VE deployment guide: **[02-baremetal-os/README.md](02-baremetal-os/README.md)**.

## Phase 3: Mini-GPT training from scratch

Train a Mini-GPT from scratch in 32 KB (`03-minigpt-train/`). No Python is needed to train or run inference:

```bash
mkdir -p data checkpoints && curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt
make train
./build/asm-gpt-train --data data/tinyshakespeare.txt --steps 400 --seq 128 -t 16 --save checkpoints/shakespeare.ckpt
```

Training, the live Braille TUI, the checkpoint chat loop, and the PyTorch gradient check guide: **[03-minigpt-train/README.md](03-minigpt-train/README.md)**.

## Phase 4: Ring -1 kernel surgeon (x86-64)

Live-patch Linux Ring 0 crashes from Ring `-1` (`04-ring1-kernel-surgeon/`):

```bash
cd 04-ring1-kernel-surgeon
make hv                                # Build 75 KB freestanding Ring -1 AMD SVM hypervisor (surgeon.elf)
python3 verifier/kvm_verifier.py --selftest
```

Architecture, QEMU nested-SVM + VNC demo, SFT/GRPO training, and the KVM verifier guide: **[04-ring1-kernel-surgeon/README.md](04-ring1-kernel-surgeon/README.md)**.

## Phase 5: eBPF LSM decision model

`05-ebpf-jev/` runs a fixed-point INT8 recurrent decision model inside four Linux eBPF LSM hooks, with no userspace round trip per decision. Build, testbed scripts, and the frozen weight/math contract are documented in **[05-ebpf-jev/README.md](05-ebpf-jev/README.md)** and `05-ebpf-jev/SPEC_CONTRACT.md`.

## Phase 6: ARM kernel surgeon

`06-arm-kernel-surgeon/` is the ARM EL2 counterpart to Phase 4. Its architecture, milestones M0-M6, and open questions are in [06-arm-kernel-surgeon/DESIGN.md](06-arm-kernel-surgeon/DESIGN.md), with build entry points in that directory's `Makefile`.

## AArch64 NEON port

`aarch64/` is a parallel native AArch64 GNU-as port of the Phase 1 inference engine. It keeps the `.asmbin` format, the CLI, and the tests unchanged. The x86-64 sources and targets are separate and unmodified. **Full port documentation, including build/test/run for all three phases, verification numbers, source map, and porting notes, lives in [docs/AARCH64.md](docs/AARCH64.md).**

- **Phase 1: done, verified on NVIDIA DGX Spark** (`aarch64`, Cortex-X925/A725, Linux 7.0.0-1025-nvidia).
- **Phase 2: done.** `02-baremetal-os/aarch64/` boots as a raw ARM64 Image (`-kernel` + `-initrd` model) under `qemu-system-aarch64` (KVM), with DTB parsing, PL011 serial REPL (`/clear`, `/think`, `/bench`, `/quit`), and 64-token bench generation. See `02-baremetal-os/aarch64/README.md`.
- **Phase 3: done.** `03-minigpt-train/aarch64/` is a full NEON port of the trainer (generic thread pool, 4x16 NEON SGEMM NN/TN/NT, all forward/backward kernels, AdamW, checkpoint I/O, headless CLI). It passes the same `scripts/verify_train_ref.py` PyTorch suite as the x86-64 baseline: all 21 gradient tensors at `cosine_sim = 1.0000000000`, 10-step AdamW trajectory `max_loss_diff = 4.77e-7`, and bit-exact determinism across `-t 1/8/16`.

```bash
make arm64          # Build build/asm-llm-aarch64
make arm64-check    # Smoke, scalar math, SIMD math, thread pool, model-header, ELF sanity
```

`make arm64-check` also verifies a minimum `aarch64/*.S` line count as a conservative size and parity sanity signal.

Tested on NVIDIA DGX Spark (`aarch64`, Cortex-X925/A725, Linux 7.0.0-1025-nvidia): `make arm64-check` passes, covering scalar math, SIMD math, thread pool, model header, and ELF sanity, plus a 1-thread inference smoke run (~16 tok/s prefill, ~12 tok/s decode) and the x86 to AArch64 parity harness.

## Web chat UI

`scripts/web_chat.py` is a zero-dependency (stdlib-only) web interface for the AArch64 inference engine:

```bash
make arm64
python3 scripts/web_chat.py --port 8000     # serves on 0.0.0.0:8000
```

Each browser session gets its own persistent `--chat` process, so multi-turn conversations keep their KV-cache. It includes per-reply tok/s stats, a `/think` reasoning toggle, `/clear`, and an idle-session reaper.

![asm-llm-aarch64 web chat UI with a live response](assets/web-chat.png)

## Live output

Phase 3 live 80x24 UTF-8 Braille TUI (`build/asm-gpt-train`):

```text
╭──────────────────────────────────────────────────────────────────────────────╮
│ asm-gpt-train │ 100% Pure x86-64 Assembly (Zero libc, AVX2+FMA)              │
│ L=6 D=192 H=6 FF=512 V=65 │ params=2681664 │ B=16 T=128 │ threads=20         │
├──────────────────────────────────────────────────────────────────────────────┤
│ Loss Curve (0..400)    ⣿⣿⣿ train   ◆ val    best_val=1.8399                  │
│ 4.34 ┤◆   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │⡇                                                                      │
│ 3.61 ┤⢱   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │ ⢱                                                                     │
│ 2.87 ┤· ⠣⣀·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │    ⠑⠢⠤⣀◆                                                              │
│ 2.14 ┤·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │                      ⠈  ⠉⠉⠉⠊⠉⠊⠒⠊⠒⠊⠒⠔⠒⠢⠤⠤⠔⠢◆⠤⠤⠤⢄⣀⣀⣀⡀⣀⣀◆  ·   · ◆ ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│ 1.40 ┤·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ⠈  ⠁⠁⠈⠉⠈⠁⠉⠉⠉·⠈ │
│      └step 0 ───────────────────────── 200 ────────────────────────── 400    │
├──────────────────────────────────────────────────────────────────────────────┤
│ Step 400/400 [████████████████████████████] 100% │ elapsed 35.2s             │
│ loss=1.6604  val=1.8399  best=1.8399  gnorm=0.53  lr=0.000200  25470 tok/s   │
├─ Live Sample (step 400) ─────────────────────────────────────────────────────┤
│ ROMEO:                                                                       │
│ Nay, to lond, in if as my kears, some with death.                            │
│                                                                              │
│ DUKE VINCENTIO:                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
```

A VGA text-mode capture from the x86-64 baseline is in `assets/baremetal-vga.png`.

## Repository layout

```text
llm-asm-aarch64/
├── LICENSE                        # MIT License
├── Makefile                       # Single build file: inference, os, train + arm64/os-arm64/train-arm64
├── README.md                      # You are here
├── CHANGELOG.md                   # Release notes (v1.0.0)
├── ADVERSARIAL_REVIEW.md          # Phase 1 port hardening review (all findings fixed)
├── docs/
│   ├── AARCH64.md                 # AArch64 port: build/test/run, verification, porting notes
│   ├── PARITY.md                  # Parity notes
│   └── superpowers/               # Original port plan + specs (historical)
├── assets/
│   ├── web-chat.png               # Live web chat UI capture (AArch64 engine, README hero)
│   └── baremetal-vga.png          # VGA text-mode capture (QEMU, x86-64 baseline)
├── shared/                        # Pure x86-64 NASM core reused across phases (3,857 lines)
│   ├── constants.inc              # Linux syscalls, .asmbin v1/v2 header, runtime context offsets
│   ├── syscalls.asm               # Raw Linux syscalls + string/number formatting helpers
│   ├── math.asm                   # AVX2/SSE2 expf, sincosf, FP64 RoPE, RMSNorm, Softmax, SiLU, argmax, top-p
│   ├── matmul.asm                 # FAST_Q8=1 INT8xINT8 AVX2+F16C & FAST_Q8=0 Q8_0xFP32 matmul, dequant, dot, saxpy
│   ├── threads.asm                # Zero-libc Linux clone() + hybrid spin/futex thread pool (matmul + GQA attn)
│   ├── tokenizer.asm              # Fibonacci-hashed BPE encoder, UTF-8 decoder, Qwen3 chat template
│   └── transformer.asm            # Full 28-layer Qwen3 forward pass (v1/v2 auto-detect, contiguous KV, parallel GQA)
├── aarch64/                       # Native AArch64 GNU-as Phase 1 port (NEON)
│   ├── main.S                     # CLI, REPL, /clear, /think, /quit, unknown-command guard
│   ├── transformer.S              # 28-layer forward pass + validated .asmbin model/tokenizer/context layout
│   ├── tokenizer.S                # BPE encoder with clamped max token count, chat template
│   ├── math.S / matmul.S / threads.S / syscalls.S / smoke.S / test_math.S / test_math_scalar.S / test_threads.S / test_model.S
│   └── constants.inc              # AArch64 syscall numbers + .asmbin/context/tokenizer constants
├── 01-qwen3-inference/            # Phase 1: 14 KB static Linux ELF inference engine + --chat (1,251 lines)
│   ├── README.md
│   ├── main.asm
│   └── test_math.asm
├── 02-baremetal-os/               # Phase 2: 24 KB bare-metal bootable LLM OS (4,167 lines, x86-64 baseline)
│   ├── aarch64/                   # AArch64 Phase 2 port (done: boots in qemu-system-aarch64)
│   ├── README.md
│   ├── boot.asm                   # Multiboot 1 -> 4-level paging -> Long Mode -> AVX2/FMA -> IDT
│   ├── drivers.asm                # COM1 115200, 80x25 Color VGA, PS/2 keyboard, PIT+RDTSC, ACPI poweroff
│   ├── kernel.asm                 # Kernel entrypoint, CPUID banner, cmdline parser, multi-turn chat REPL
│   ├── linker.ld                  # Bare-metal linker script at 0x00100000
│   ├── os_constants.inc           # Hardware, Multiboot 1, Local APIC, and SMP constants
│   ├── runtime.asm                # Multiboot mmap bump allocator + bare-metal formatting runtime
│   └── smp.asm                    # ACPI MADT + 16->32->64 AP trampoline + INIT-SIPI-SIPI spin-barrier
├── 03-minigpt-train/              # Phase 3: 32 KB Mini-GPT trainer + inference engine (7,977 lines)
│   ├── README.md
│   ├── train_constants.inc        # Training context offsets, SGEMM flags, .gptckpt format
│   ├── sgemm.asm                  # Thread pool + register-blocked 6x16 AVX2+FMA FP32 SGEMM (NN/TN/NT)
│   ├── kernels.asm                # Forward/backward RMSNorm, RoPE, Causal MHA, SwiGLU, CE, AdamW, PRNG
│   ├── model.asm                  # Arena layout, deterministic init, full fwd/bwd pass, sampler
│   ├── tui.asm                    # ioctl(TCGETS) TTY detect + flicker-free 80x24 ANSI/Braille TUI
│   ├── main.asm                   # CLI, auto char-vocab, 90/10 split, .gptckpt I/O, train/sample loop
│   └── aarch64/                   # AArch64 Phase 3 port (done: full PyTorch verify suite passes)
│       ├── train_constants.inc    # Training context offsets, SGEMM flags
│       ├── sgemm.S                # Generic thread pool + 4x16 NEON FP32 SGEMM (NN/TN/NT) + transpose
│       ├── kernels.S              # Forward/backward RMSNorm, RoPE, Causal MHA, SwiGLU, CE, AdamW, PRNG
│       ├── model.S                # Arena layout, deterministic init, full fwd/bwd pass, sampler
│       └── main.S                 # CLI, dataset, .gptckpt I/O, train/sample loop (headless, no TUI)
├── 04-ring1-kernel-surgeon/       # Phase 4: Ring -1 AMD SVM hypervisor + MiniCPM5-2B live kernel patcher
│   ├── README.md
│   ├── ARCHITECTURE.md            # Physical memory map, NPT isolation, SVM intercepts
│   ├── Makefile                   # Builds surgeon.elf, surgeon_crash.ko, initramfs, UEFI ISO
│   ├── hv/                        # Bare-metal Ring -1 hypervisor (NASM + freestanding zero-libc C)
│   ├── guest/                     # Ring 0 fault-injection test module (crash_mod) & KVM verifier module (bench_mod)
│   ├── dataset/                   # 48-pilot & 600-scenario corpus + DeepSeek distillation script
│   ├── verifier/                  # 3-tier single-level QEMU/KVM + Capstone safety verifier
│   ├── training/                  # MiniCPM5-2B LoRA SFT, KVM-verified GRPO, eval, TensorBoard logger
│   ├── dashboard/                 # Live FastAPI training & verifier telemetry dashboard
│   └── scripts/                   # Initramfs/ISO builders, QEMU/VNC demos, GGUF/.r1m packers
├── 05-ebpf-jev/                   # Phase 5: 21 KB INT8 recurrent decision model inside Linux 6.12 eBPF LSM
│   ├── README.md
│   ├── SPEC_CONTRACT.md           # Frozen binary weight pack & bit-exact fixed-point math contract
│   ├── Makefile                   # Builds eBPF object, libbpf skeleton, warden, parity_check
│   ├── bpf/                       # 4 LSM hooks + bpf_loop INT8 forward pass + ringbuf telemetry
│   ├── src/                       # Userspace warden loader, --reload-weights hot-swap, parity & latency tools
│   ├── ml/                        # Dataset generator, INT8 recurrent & GBDT trainers, 10s CPU aligner, pretrained 21 KB pack
│   ├── demo/                      # Live curses kernel HUD, loopback listeners, 4 demo scripts
│   └── testbed/                   # Disposable Debian trixie Linux 6.12 KVM builder, split-screen demo & 7-check verifier
├── 06-arm-kernel-surgeon/         # Phase 6: ARM EL2 counterpart to Phase 4 (see DESIGN.md)
│   ├── README.md
│   ├── DESIGN.md                  # Architecture, milestones M0-M6, open questions
│   ├── Makefile
│   ├── hv/                        # boot.S, engine_shim.S, linker.ld
│   ├── dataset/                   # Scenario corpus and SFT data builders
│   ├── training/                  # Qwen3 SFT/GRPO scripts and eval/report tools
│   └── verifier/                  # L3 harness and arm64 verifier scripts
├── inkling-asm/                   # Separate experiment: README.md, ARCHITECTURE.md, reference/ Python scripts
├── needle3-asm/                   # Separate experiment: README.md
└── scripts/
    ├── export_weights.py          # Offline HuggingFace Qwen3-0.6B -> .asmbin (Q8_0) converter
    ├── mkiso.sh                   # Bootable BIOS+UEFI hybrid GRUB Multiboot 1 ISO builder
    ├── test_math.py               # Automated SIMD & math kernel unit test driver
    ├── check_model_aarch64.py     # AArch64 model header check
    ├── check_threads_aarch64.py   # AArch64 thread pool check
    ├── verify_ref.py              # Independent NumPy Q8_0 + PyTorch FP32 parity harness
    ├── verify_os.py               # Phase 2 parity, SMP determinism, KVM benchmark & VGA capture suite
    ├── verify_train_ref.py        # Phase 3 per-tensor PyTorch CPU grad-check & AdamW trajectory suite
    └── web_chat.py                # Stdlib-only web chat UI for the AArch64 engine (0.0.0.0:8000)
```

## System requirements

- **Ship target (AArch64):** any AArch64 Linux machine with GNU `as`/`ld` (for example NVIDIA DGX Spark, Cortex-X925/A725). Phase 2 boot needs `qemu-system-aarch64` on an AArch64 kernel or host.
- **x86-64 baseline:** x86-64 with **AVX2 + FMA + F16C** (Intel Haswell / AMD Excavator or newer).
- **Build tools:** `nasm` and GNU `binutils` (`ld`, `objcopy`).
  ```bash
  sudo apt install nasm binutils
  ```
- **Phase 1 and 3 runtime:** any Linux x86-64 kernel. Zero shared libraries (`readelf -d` reports no dynamic section).
- **Phase 2 runtime (optional):** `qemu-system-x86_64` with KVM, or any x86-64 hypervisor or bare-metal machine (Proxmox VE, VirtualBox, real hardware). Building bootable ISOs uses `grub-mkrescue` (`grub-pc-bin`, `grub-efi-amd64-bin`, `mtools`, `xorriso`).
- **Offline tooling (optional):** `python3` + `numpy` only for the one-time `Qwen3-0.6B` `.asmbin` export and reference verification (`torch` + `transformers` only if running PyTorch parity checks).

## Architecture and verification

Every phase follows the same rules: no runtime libraries, deterministic parallel partitioning, and numerical verification against independent Python/PyTorch references.

- **Shared assembly core (`shared/`):** Phase 2 compiles the exact same `math.asm`, `matmul.asm`, `tokenizer.asm`, and `transformer.asm` with `-DBARE_METAL`, swapping Linux `mmap`/`clone`/`write` for physical Multiboot modules, APIC spin-barriers, and VGA+COM1 drivers. Phase 3 reuses `syscalls.asm` and `math.asm`.
- **Phase 1 verification:** all math and SIMD kernels pass unit tests within `1e-7..1e-6` (`init_rope_freqs` FP64 `< 5e-14`) for both `FAST_Q8=1` and `FAST_Q8=0`, across v1 FP32 and v2 FP16 scale formats. `FAST_Q8=1` matches PyTorch FP32 `Qwen3-0.6B` with `cosine = 0.9996517` and **64/64 exact greedy tokens** (`FAST_Q8=0` matches the Python Q8_0 reference with `cosine = 1.000000000`). Bit-exact deterministic from `1T` to `40T`.
- **Phase 2 verification:** **100% token-exact and byte-for-byte identical** to Phase 1 across 5 test prompts (English, Russian UTF-8, arithmetic, `--think` mode), multi-turn KV-cache recall plus `/clear`, and across `1..32` KVM vCPUs. Verified on QEMU KVM.
- **Phase 3 verification:** verified against PyTorch FP32 CPU on all **21 parameter tensors** (`worst max_abs_diff = 3.35e-8`, `min cosine_sim = 1.0000000000`), a 10-step AdamW + cosine LR + grad-clip trajectory (`max_loss_diff = 4.77e-7`), and bit-exact determinism across `1T`, `8T`, and `16T`.
- **AArch64 port verification:** the ported Phase 1 engine produces byte-identical tokens to the x86 oracle; the ported Phase 2 OS boots and generates under `qemu-system-aarch64` (KVM); the ported Phase 3 trainer passes the same PyTorch suite with all 21 tensors at `cosine_sim = 1.0000000000` and bit-exact `1T/8T/16T` determinism. Full details: [docs/AARCH64.md](docs/AARCH64.md).
- **Phase 4 verification (`04-ring1-kernel-surgeon/`):** MiniCPM5-2B GRPO achieves **`97.54%` pass@1 (`119/122`)** on unseen held-out fault scenarios (`16.39%` base) with **`0%` dangerous continues** under the 3-tier QEMU/KVM verifier, and runs end-to-end inside Ring `-1` (`75 KB` `surgeon.elf`, 24 LAPIC SMP cores, 2 GiB read-only NVDIMM unmapped in AMD NPT) to live-patch `#PF`/`#DE`/`#UD`, delegate `extable`, and freeze `lock_held` faults.
- **Phase 5 verification (`05-ebpf-jev/`):** passed the real Linux `6.12.118` eBPF verifier across all 4 LSM hooks (`74` / `5,775` / `6,035` / `21,457` insns out of 1M, `0` floats, `0` tail calls), `500/500` `0-LSB` bit-exact Python/C/eBPF parity, `7/7` live KVM acceptance checks, `5.65 µs` median (`12.25 µs` p99) hook latency over 10,000 UDP `connect()` calls, `0` false denies / 1,000 across 3,840 unseen workflows (`75%` strict-gate recall vs `50%` stateless, `0.947` evasion F1), and live atomic weight hot-swap (`gen #1 -> gen #2`).

Per-phase tables, memory layouts, and reproduction steps:

- [docs/AARCH64.md](docs/AARCH64.md) - the AArch64 port (ship target)
- [01-qwen3-inference/README.md](01-qwen3-inference/README.md)
- [02-baremetal-os/README.md](02-baremetal-os/README.md)
- [03-minigpt-train/README.md](03-minigpt-train/README.md)
- [04-ring1-kernel-surgeon/README.md](04-ring1-kernel-surgeon/README.md)
- [05-ebpf-jev/README.md](05-ebpf-jev/README.md)
- [06-arm-kernel-surgeon/DESIGN.md](06-arm-kernel-surgeon/DESIGN.md)

## License

MIT License. See [LICENSE](LICENSE).

---

## Related book

**[The Plan 9 and 9front Book](https://leanpub.com/the-plan-9-and-9front-book)** by Andrew White: using the system and developing native applications on Plan 9 and 9front, from install and namespaces to rio, acme, and building native apps.

Read the free sample and details on [Leanpub](https://leanpub.com/the-plan-9-and-9front-book). Launch coupon link ($15): https://leanpub.com/the-plan-9-and-9front-book/c/P915
