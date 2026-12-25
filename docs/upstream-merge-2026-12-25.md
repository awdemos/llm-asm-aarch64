# Upstream AArch64 engine merge — 2026-12-25

Vendored `alesha-pro/llm.asm` @ `55aa033` (upstream `main`) AArch64 engine into
this fork's working tree. No git commits, no pushes. `docs/PARITY.md`,
`README.md`, and `06-arm-kernel-surgeon/DESIGN.md` were not touched by the
merge work.

## Why a content-level vendor merge, not `git merge`

Fork `main` and upstream `main` share no merge base (upstream history was
force-pushed). Upstream's AArch64 engine is an independent implementation from
the fork's `aarch64/` NEON port, so files were copied byte-identical (SHA
verified against upstream blobs) into upstream's own paths, kept parallel to
the fork engine.

## Adopted (new, untracked in tree)

| Path | Contents |
|------|----------|
| `01-qwen3-inference/arm64/` | 20 files: main/transformer/attention/prefill/q4/text/workers/darwin_workers + 6 python harnesses (`test_parity.py`, `test_q4.py`, `test_prefill.py`, `test_text.py`, `test_threads.py`, `test_edges.py`) + Makefile |
| `shared/arm64/` | 6 files: pure-asm math/SIMD kernel unit tests + Makefile |
| `02-baremetal-os/arm64/` | 10 files: phase-2 bare-metal kernel (EL1, SMP, `hvc #0` poweroff, sentinel harness) |
| `scripts/make_synth_hf.py` | synthetic HF fixture generator for harnesses |
| `scripts/atomic_output.py` | import dependency of upstream `export_weights.py` Q4 path |
| `scripts/test_math_runner.py` | upstream's runner-aware `test_math.py`, renamed to avoid clobbering the fork's different-CLI `scripts/test_math.py` |
| `scripts/export_weights_upstream.py` | upstream's export CLI superset (`--quant q4_0` etc.); fork's `scripts/export_weights.py` untouched |

## Kept (fork side, unharmed)

- Fork's `aarch64/` NEON engine and all existing Makefile targets
  (byte-unchanged; verified `make arm64-check AARCH64_AS=aarch64-elf-as
  AARCH64_LD=aarch64-elf-ld` rebuilds `build/asm-llm-aarch64` clean, 5041 lines
  of `.S`/`.inc`).
- Fork's `scripts/export_weights.py`. Equivalence proof: fork's vs upstream's
  exporter produce byte-identical v2/fp16 output on the same fixture (`cmp`
  clean), so the Q4-via-upstream-exporter addition cannot regress the fork flow.

## Dropped / out of scope

- Upstream `00-engine` GPU code (per PARITY.md scope: CPU/asm only).
- macOS `Makefile.macos` / `darwin_workers.S`: vendored but inert (no macOS
  host in the verification matrix).
- Live-x86 full-parity and Q4-logits comparison modes: gap, `nasm` absent on
  this host. Smoke modes run self-contained against recorded x86 reference
  tokens, so parity is still exercised.

## Patches (3, each marked `MERGE 2026-12-25`)

1. `shared/arm64/Makefile` — math test runner points at `test_math_runner.py`.
2. `01-qwen3-inference/arm64/test_q4.py` — Q4 export uses
   `export_weights_upstream.py` (only the Q4 path needs upstream's `--quant`
   superset).
3. Top-level `Makefile` — additive targets only: `upstream-arm64`,
   `upstream-arm64-smoke`, `-math`, `-q4`, `-prefill`, `-text`, `-threads`,
   `-os` (`UP_CROSS ?= aarch64-elf-`, `UP_RUNNER ?= qemu-aarch64 -cpu
   cortex-a72`). No existing target modified.

## Toolchain

- `aarch64-elf-as/ld` (binutils 2.47, `brew install aarch64-elf-binutils` —
  installed on this host for the merge; supports `--defsym`,
  `--fatal-warnings`, `-I`). clang+rust-lld fallback tested and rejected (no
  `--defsym`, cwd-sensitive `.include`).
- `qemu-aarch64` 11.1.3, `-cpu cortex-a72`.
- Upstream Makefiles needed zero edits: `CROSS_COMPILE`/`RUNNER` are `?=`
  overridable.

## Test evidence (all PASS unless noted)

| Command | Result |
|---------|--------|
| `make upstream-arm64-math` | ALL PURE-ASM MATH & SIMD KERNEL UNIT TESTS PASSED (exp 1.4e-07, rope 4.4e-14, matmul v1/v2 < 5e-07) + `test_edges.py` PASS |
| `make upstream-arm64-smoke` | PASS 7 prompts / 56 token IDs vs recorded x86 references + bounds/EOS/malformed-header/NaN suites |
| `make upstream-arm64-q4` | PASS "Q4_0 embeddings, projections and invalid mask" |
| `make upstream-arm64-prefill` | PASS tiny + hd128 serial-vs-tiled logits and decode, all four tails |
| `make upstream-arm64-text` | PASS raw and chat prompts, UTF-8, bounds and invalid byte ID |
| `make upstream-arm64-threads` | PASS 1/2/3/4/16 threads exact logits tiny+hd128, FP32 scales |
| `make upstream-arm64-os` | builds phase-2 `kernel.elf` (BAREMETAL=1, boot+SMP) |
| `make arm64-check` (fork engine) | clean rebuild of `build/asm-llm-aarch64` |
| Real model, fork engine | `qemu-aarch64 -cpu cortex-a72 build/asm-llm-aarch64 -m models/qwen3-0.6b-q8_0.asmbin --tokens 1,2 -n 4 --print-tokens` → rc 0, `GEN_TOKENS:1096,374,264,13027` |
| Real model, upstream engine | same invocation against `01-qwen3-inference/arm64/build/asm-llm` → rc 0, identical `GEN_TOKENS:1096,374,264,13027` (cross-engine agreement on the real 643 MB Qwen3-0.6B Q8_0 model) |

Note: an earlier "usage: rejection in 9 ms" observed during the merge was a
shell-quoting artifact, not a binary defect; both engines run clean via
`subprocess` invocation (the same path the harnesses use).

## Attribution

Upstream arm64 files carry no per-file copyright headers. Upstream copyright:
Alexey Fateev (alesha-pro), `alesha-pro/llm.asm`. License flow-down: MITNC-1.0
terms in this repo's `LICENSE`/`NOTICE` (maintained separately by the repo
owner; not modified by the merge). Vendored files are byte-identical to
upstream blobs at `55aa033`; SHA verification was performed at copy time.

## Reproduce

```sh
make upstream-arm64-math upstream-arm64-smoke upstream-arm64-q4 \
     upstream-arm64-prefill upstream-arm64-text upstream-arm64-threads \
     upstream-arm64-os
make arm64-check AARCH64_AS=aarch64-elf-as AARCH64_LD=aarch64-elf-ld
```
