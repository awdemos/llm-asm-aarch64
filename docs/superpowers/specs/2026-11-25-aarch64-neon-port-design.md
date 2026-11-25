# Native AArch64 NEON Port of Phase 1 Inference — Design

Date: 2026-11-25
Status: Approved design (awaiting spec review and implementation plan)

## Context

`llm.asm` is a 100% x86-64 NASM implementation of Qwen3-0.6B inference. On the
current development host (NVIDIA DGX Spark-class, `aarch64`, Cortex-X925/A725,
Linux 7.0.0-1025-nvidia) the OS boots successfully under QEMU TCG:

```bash
qemu-system-x86_64 -cpu max -m 2G -smp 1 \
  -kernel build/asm-llm-os.elf \
  -initrd models/qwen3-0.6b-q8_0.asmbin \
  -nographic -append 'prompt="Hello, who are you?" max_tokens=8 think=0 shutdown=1'
```

TCG emulation yields ~0.64 tok/s decode at 1 core. `/dev/kvm` accelerates only
aarch64 guests. The host has native binutils (GNU as 2.47) supporting AArch64
including SVE2 and `i8mm`, and 121 GiB RAM. Goal: a native AArch64 build of
Phase 1 that runs without QEMU and is fast on this device.

## Goals

1. Native static AArch64 ELF running Qwen3-0.6B from the existing
   `models/qwen3-0.6b-q8_0.asmbin` (`.asmbin` v2, FP16 scales).
2. No libc, no dynamic dependencies, raw Linux syscalls, no Python at runtime.
3. Drop-in CLI compatibility: `-m -p -n -t -c --think --raw --tokens --temp
   --topp --seed --dump-logits --print-tokens --chat -h/--help`.
4. Bit-exact output parity with the x86 `FAST_Q8=1` build on reference prompts
   before any optional fast-path optimization is accepted.

## Non-goals (first effort)

- Porting Phase 2 (bare-metal OS) or Phase 3 (Mini-GPT trainer) to AArch64.
- Changing the `.asmbin` format, tokenizer table, model export script, or any
  existing x86-64 source.
- SVE2/`i8mm` kernels in the first working version (later, parity-gated only).

## Approach

Chosen approach: **one-for-one AArch64 assembly port** of Phase 1, staged
kernel-by-kernel with a parity gate. Rejected alternatives: freestanding C glue
(breaks the pure-assembly rule) and a fresh SVE2-first design (weak parity and
debugability).

## Architecture and file layout

Add a new tree mirroring Phase 1 one-for-one in GNU-as AArch64 syntax:

```
aarch64/
  constants.inc    # syscall numbers, CTX_* offsets, model/tokenizer constants
  syscalls.S       # svc wrappers, string/number formatting
  math.S           # exp/sincos/log/rope/rmsnorm/softmax/silu/argmax/top-p
  matmul.S         # dequant, quantize, Q8 GEMV, dot/saxpy
  threads.S        # clone/futex thread pool, matmul + GQA work dispatch
  tokenizer.S      # BPE encode, chat template, stdout write
  transformer.S    # model init/free, forward pass, GQA attention range
  main.S           # CLI, single-shot/CSV, --chat REPL, stats
  test_math.S      # test harness binary
```

New Makefile targets:

- `arm64` → `build/asm-llm-aarch64`
- `arm64-test-math` → `build/test_math_aarch64`
- `arm64-check` (ELF/`readelf`/line-count sanity)

Toolchain: native `as`/`ld` on this host; allow `AARCH64_AS ?=
aarch64-linux-gnu-as` override for cross-building. Existing `inference`, `os`,
`train` targets remain untouched.

## Data structures (must remain byte-identical)

- Context `CTX_*`: 384 B layout from `shared/constants.inc:104-157`; arena
  offsets and 64 B-aligned buffers unchanged.
- `.asmbin` v2: 128 B header and Q8_0 rows from `shared/constants.inc:42-70`
  and `scripts/export_weights.py`; 28 layers, 16,720,896 B layer stride,
  FP16 block scales (flags=0x7), tied embeddings.
- Tokenizer: 4×u64 header, byte→token table, offsets, UTF-8 pool, 524288×16 B
  merge table with Fibonacci hash and linear probing.
- KV cache: FAST_Q8=1 head-major `[layer][kv_head][pos][head_dim]`, 512 B per
  position, separate K/V arenas; `gqa_attn_range` receives GQA ratio and
  `1/sqrt(128)` packed as before.
- Thread pool: same `tp_*` globals, `MAX_THREADS=64`, 64 B-isolated
  `tp_done_arr`, balanced ceiling row/head partitioning.

## Component translation rules

| Module | AArch64 translation |
|---|---|
| syscalls.S | `svc #0`, x8=number, x0-x3 args; remap read=63, write=64, close=57, fstat=80, mmap=222, munmap=215, clone=220, exit=93, futex=98, clock_gettime=228, exit_group=94, openat=56; `STAT_SIZE` 144→128; EINTR retry loop |
| math.S | NEON `fadd/fmul/fmadd`, lane order preserved; FP64 sincos/log polynomials and scalar operation order unchanged; argmax/top-p RNG unchanged |
| matmul.S | FP16 scales via `ld2`/`fcvtl`; INT8 kernel emulates `vpmaddubsw`/`vpmaddwd` with saturating/widening NEON ops in the exact x86 order; keep 4 accumulators and pairwise reduction; Q8_MAX_K=16384 scratch unchanged |
| threads.S | AArch64 `clone` flags/stack; `ldar`/`stlr` + `dmb ish` for done-generation ordering; futex wait/wake private; `yield`/`wfe` in spin phase |
| tokenizer.S | Scalar integer path, `umulh` for Fibonacci multiply-high, same probe order |
| transformer.S | Same CTX offsets, `.asmbin` parsing, head-major KV cache, call sequence |
| main.S | `_start` receives argc in x0 and argv in x1; 16 B SP alignment; identical CLI flags, stats, REPL commands and error text |

Fatal errors in every module: write message to stderr, then `exit_group(1)`.

## Data flow

`_start → model_init → tp_init → run_tokens → [tok_build_chat_prompt |
CSV tokens] → prefill loop → transformer_forward(token,pos,compute_logits) →
pick_next_token → decode loop → transformer_forward … → tp_shutdown →
model_free`. Nothing about the high-level control flow changes.

## Verification stages

1. Build and smoke: `make arm64 arm64-test-math arm64-check`; `readelf` shows
   static ELF with no dynamic section; minimal write/clock/exit test.
2. Unit kernels: `python3 scripts/test_math.py build/test_math_aarch64` with
   unchanged thresholds (exp rel <1e-6, sin/cos abs <1e-6, rope <1e-12,
   rmsnorm <1e-6, silu rel <1e-6, matmul <1e-5).
3. End-to-end parity:
   `python3 scripts/verify_ref.py --model models/qwen3-0.6b-q8_0.asmbin
   --ref-dir models/qwen3-0.6b-bf16 --compare-asm build/asm-llm-aarch64
   --threads 16`, plus byte-for-byte stdout comparison against the x86
   `build/asm-llm` on the reference prompts. Required: 34/34 tokenizer match,
   64/64 exact greedy tokens, cosine ≈0.9996517 vs PyTorch FP32, identical
   output across 1 and 16 threads.
4. Optional speed work (later spec/plan): `i8mm`/SVE2 kernel variants gated by
   an auxv HWCAP check at runtime and re-gated by stages 2 and 3.

## Risks and mitigations

- **Parity drift from different FP rounding order**: preserve operation order;
  use explicit pairwise reductions; compare kernels individually before E2E.
- **INT8 saturation differences**: implement the x86 widening/saturating
  sequence explicitly; do not substitute `i8mm` dot products in v1.
- **Weak AArch64 memory model**: use acquire/release on done flags and fences
  around work dispatch; verify determinism at 1 and 16 threads.
- **Startup/ABI differences**: x0/x1 argc/argv, 16 B SP alignment, new clone
  stack; validate with a minimal syscall smoke binary early.

## Acceptance criteria

`make arm64-check` passes; unit thresholds pass; `verify_ref.py` and direct
stdout diff against the x86 build pass on reference prompts; the native binary
runs on this host without QEMU and produces a complete answer from
`models/qwen3-0.6b-q8_0.asmbin`.
