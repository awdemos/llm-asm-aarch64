# AArch64 NEON Port

Native AArch64 (GNU-as + NEON) port of all three `llm.asm` phases. Zero C,
zero libc, zero dynamic dependencies — raw Linux `svc` syscalls in userspace,
raw hardware on bare metal. Verified on **NVIDIA DGX Spark** (Cortex-X925/A725,
20 cores, Linux 7.0.0-1025-nvidia).

| Phase | Source tree | Binary | Size | Status |
|---|---|---|---:|---|
| 1 — Qwen3-0.6B inference | `aarch64/` | `build/asm-llm-aarch64` | 46,968 B | **DONE** — byte-identical tokens vs x86 oracle |
| 2 — Bare-metal LLM OS | `02-baremetal-os/aarch64/` | `build/asm-llm-os-aarch64.img` | 17,480 B | **DONE** — boots in `qemu-system-aarch64` (KVM) |
| 3 — Mini-GPT trainer | `03-minigpt-train/aarch64/` | `build/asm-gpt-train-aarch64` | 70,960 B | **DONE** — full PyTorch verify suite passes |

Line counts: Phase 1 port ≈ 5,041 (incl. tests), Phase 2 port ≈ 1,820,
Phase 3 port ≈ 6,019 lines of GNU-as.

---

## Requirements

- AArch64 Linux host with GNU binutils (`as`/`ld`); NEON is baseline
  (SVE/i8mm fast paths intentionally out of scope).
- `models/qwen3-0.6b-q8_0.asmbin` (`.asmbin` v2, FP16 scales) — shared
  unchanged with the x86 build; see `scripts/export_weights.py`.
- Phase 2 boot test: `qemu-system-aarch64` with KVM.
- Verification suites: `python3` + `numpy`; Phase 3 also needs CPU `torch`.
- The x86-64 oracle builds on AArch64 hosts too — the Makefile links all
  x86 targets with `ld -m elf_x86_64` (`X86_LD`) and they run under
  `qemu-x86_64`.

## Build, test, run

### Phase 1 — inference

```bash
make arm64            # build/asm-llm-aarch64
make arm64-check      # math scalar+SIMD, thread pool, model header, ELF sanity
./build/asm-llm-aarch64 -m models/qwen3-0.6b-q8_0.asmbin -p "Hello!" -n 128 -t 16
./build/asm-llm-aarch64 -m models/qwen3-0.6b-q8_0.asmbin --chat -t 16
```

CLI, `.asmbin` format, chat template, and flags are identical to the x86
build (`01-qwen3-inference/`). Measured on DGX Spark: ~13 tok/s decode at
`-t 16` (Q8_0, 0.6B).

### Phase 2 — bare-metal OS

```bash
make os-arm64         # build/asm-llm-os-aarch64.elf
make os-arm64-img     # build/asm-llm-os-aarch64.img (raw ARM64 Image)
make os-arm64-run CMDLINE='bench'   # qemu-system-aarch64 -M virt -cpu host -enable-kvm
```

Boots as a raw ARM64 Image (`-kernel`, model via `-initrd`). A raw Image —
not the ELF — is required because QEMU only passes the DTB pointer in `x0`
for Image boots. Console is PL011 serial (`-nographic`); REPL supports
`/clear /think /nothink /bench /quit`. Details:
[02-baremetal-os/aarch64/README.md](../02-baremetal-os/aarch64/README.md).

### Phase 3 — trainer

```bash
make train-arm64        # build/asm-gpt-train-aarch64 (headless, no TUI)
make train-arm64-check  # full PyTorch CPU verification suite
./build/asm-gpt-train-aarch64 --data data/tinyshakespeare.txt \
    --layers 4 --dim 128 --heads 4 --hidden 256 --batch 8 --seq 64 \
    --steps 300 --lr 0.003 --warmup 20 -t 16 --save ckpt.gptckpt
./build/asm-gpt-train-aarch64 --data data/tinyshakespeare.txt \
    --layers 4 --dim 128 --heads 4 --hidden 256 \
    --load ckpt.gptckpt --sample-only --prompt "ROMEO:" -t 8
```

`.gptckpt` checkpoints are interchangeable with the x86 trainer.

### Web chat UI

```bash
python3 scripts/web_chat.py --port 8000   # serves on 0.0.0.0:8000
```

Stdlib-only; one persistent `--chat` process per browser session (real
multi-turn KV-cache), think-mode toggle, `/clear`, idle-session reaper.

---

## Verification results (all gates green, 2026-11-28)

- **Phase 1 parity:** generated token IDs byte-identical to the x86
  `FAST_Q8=1` oracle (run under `qemu-x86_64`) for single-shot, 64-token,
  chat, and 1T/16T runs.
- **Phase 2 boot:** 64-token bench generation with stats under
  `qemu-system-aarch64` + KVM; interactive REPL verified.
- **Phase 3** (`scripts/verify_train_ref.py`, L=2 D=64 H=2 FF=128 B=4 T=32):
  - forward loss vs PyTorch: `abs_diff = 4.77e-7`
  - all **21 gradient tensors**: `cosine_sim = 1.0000000000`,
    worst `max_abs_diff = 2.98e-8`
  - 10-step AdamW trajectory: `max_loss_diff = 4.77e-7`, final weights
    `cos = 1.0000000000`
  - determinism: **bit-exact** across `-t 1 / 8 / 16`

## Source map

```text
aarch64/                       # Phase 1 port (+ shared math/syscalls reused by Phase 3)
├── constants.inc              # syscall numbers, .asmbin/context/tokenizer constants
├── syscalls.S                 # raw Linux syscalls + string/number helpers
├── math.S                     # exp/sincos (FP64 RoPE tables), RMSNorm, softmax, SiLU, argmax, top-p
├── matmul.S                   # Q8_0 GEMV (v1 FP32 + v2 FP16 scales)
├── threads.S                  # clone()+futex thread pool
├── tokenizer.S                # BPE encoder, UTF-8, Qwen3 chat template
├── transformer.S              # 28-layer forward; .ifdef BARE_METAL model_init(base,size,ctx)
├── main.S                     # CLI + REPL
└── test_*.S / smoke.S         # unit/smoke harnesses used by arm64-check

02-baremetal-os/aarch64/       # Phase 2 port (see its README.md)
├── boot.S                     # ARM64 Image header, EL2→EL1, MMU 1:1, DTB parser
├── linker.ld                  # 0x40080000 (QEMU virt)
├── drivers.S                  # PL011 serial console
├── runtime.S / kernel.S       # bump alloc + formatting; banner + serial REPL
└── os_constants.inc

03-minigpt-train/aarch64/      # Phase 3 port (headless)
├── train_constants.inc        # TRN_* context offsets, SGEMM flags
├── sgemm.S                    # generic tp_run pool + 4x16 NEON SGEMM NN/TN/NT + transpose
├── kernels.S                  # RMSNorm/RoPE/MHA/SwiGLU/CE fwd+bwd, grad norm, AdamW, PRNG
├── model.S                    # arena layout, init, fwd/bwd, AdamW step, sampler
└── main.S                     # CLI, dataset, .gptckpt I/O, train/sample loop
```

---

## Porting notes (read before touching the assembly)

x86→NEON mnemonic mapping used throughout:

| x86 (AVX2/SSE) | AArch64 NEON |
|---|---|
| `vhaddps` ×2 | `faddp` ×2 |
| `vcvtps2dq` | `fcvtns` |
| `vcmpps GE` | `fcmge` (not `fcmpge`) |
| `vpcmpeqd` | `cmeq` (not `ceq`) |
| `vblendvps` | `bsl` (not `sel`) |
| `vfmadd…ps` | `fmla` into the addend register (no 3-src vector fmadd) |
| `vcvtps2pd` lo/hi | `fcvtl v.2d, v.2s` / `fcvtl2 v.2d, v.4s` |

Hard-won ABI/platform rules — every one of these was a real bug:

1. **Save `x30` in any function that `bl`s.** Forgetting it produced
   infinite `ret` loops and `sp = 2^48` crashes (hit in `tp_matmul_q8_0`,
   `tp_sgemm`, `tp_transpose_f32`, `compute_lr`, `mha_fwd/bwd_worker`, …).
2. **Stack args sit at `[sp,#0]`, not `[sp,#8]`.** AArch64 has no return
   address on the stack; the x86 `[rsp+8]`-style offsets are all off by 8.
3. **Caller-saved registers die across `bl`.** Long-lived pointers belong
   in `x19–x28` (and those must be preserved by your own helpers).
4. **Unaligned 64-bit loads fault on this platform** (e.g. 4-aligned DTB
   fields) — use 32-bit load pairs.
5. **Local labels must be unique per file** — use `.L<func>_*` prefixes.
6. **QEMU `-kernel` with an ELF gives no DTB in `x0`**; boot a raw ARM64
   Image (`objcopy -O binary`) instead.
7. Debug print helpers inside hot paths can corrupt state (a stray
   out-of-bounds store once mimicked a model bug for hours). Prefer
   dump-to-file at coarse boundaries, and delete instrumentation after.

### Phase 3 bug log (found by dump-and-compare against numpy)

- `dot_8w`: `ldr q1, [x9]` clobbered the `v1` accumulator. At `hd=8` the
  error is a per-row constant that softmax backward cancels exactly, so only
  `hd ≥ 16` broke — corrupting dQ/dK (the `wq`/`wk` gradients) and all
  attention-forward scores.
- `adamw_worker`: processed 4 floats per iteration but advanced the index
  by 8 — half of every tensor was never updated (also the 1T-vs-16T
  nondeterminism).
- `md_beta2`: f64 constant typo (`0.99125` for `0.999`) inflated every
  AdamW step ~3× via bias correction.

## Phases 4 & 5 (merged from upstream `llm.asm`)

- **05-ebpf-jev — WORKING on AArch64.** eBPF is arch-neutral bytecode; the
  port is build-level: `05-ebpf-jev/Makefile` auto-detects the arch
  (`__TARGET_ARCH_arm64`), generates `kernel/vmlinux.h` from the running
  kernel's BTF, and uses static `libbpf`/`json-c` from `~/.local`
  (`DEPS_PREFIX`) when system packages are absent. Verified on DGX Spark:
  `make check` → 500 vectors, 0 LSB; full ml pipeline
  (`generate_dataset.py` + `train_and_eval.py`, CPU torch) → 500/500 native
  C vectors matched; and the complete live in-kernel suite via
  `testbed/build-arm64.sh` (docker-only Debian trixie arm64 guest image, no
  host sudo) + `testbed/run_vm.sh` (qemu-system-aarch64, KVM if `/dev/kvm`
  is accessible else multi-thread TCG) → `JEV_GUEST_SUCCESS`: all 4 LSM
  hooks verified by the real 6.12.118 arm64 kernel verifier, exfil chain
  denied with `-EPERM`, 0 leaked packets, 10,000-connect latency runs across
  all 6 modes, atomic weight hot-swap. Host-direct loading needs root and
  `bpf` in `/sys/kernel/security/lsm` (boot with `lsm=...,bpf`).
- **04-ring1-kernel-surgeon — x86-64 only by design.** Its core is AMD
  SVM/NPT/LAPIC plus x86-64 fault and patch semantics; an AArch64 version
  would be a new ARM EL2 hypervisor, not a port. On AArch64 hosts the
  training pipeline, dashboard, and the verifier's L1/L2 static tiers
  (schema + Capstone) run fine; the L3 QEMU/KVM tier needs x86 KVM.
  The ARM-native successor is designed in
  [06-arm-kernel-surgeon/DESIGN.md](../06-arm-kernel-surgeon/DESIGN.md).

## Known limitations

- Phase 2 OS: secondary cores parked (single-core inference); no SMP/GIC port.
- Phase 3 trainer: headless — the Braille TUI (`tui.asm`) is x86-only.
- Phase 1: `.asmbin` v2 (FP16 scales) is the tested path; SVE2/i8mm out of scope.
- Web UI: one conversation per browser session, greedy decoding by default.
