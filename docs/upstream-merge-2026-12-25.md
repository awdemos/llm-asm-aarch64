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
- ~~Live-x86 full-parity and Q4-logits comparison modes~~ resolved
  2026-12-25: `brew install nasm` (3.02), `build/asm-llm` + `build/test_math`
  rebuilt from clean source. `scripts/test_math.py build/test_math` (live x86)
  and `make arm64-test-math` (AArch64 binary, executed via the binfmt
  `qemu-aarch64-static` registration) both pass against the NumPy reference.
  `verify_ref.py --compare-asm build/asm-llm` exercises the full live-x86
  generation path end-to-end: prompt tokens match, first-step logits cosine
  0.9997 vs the FP32 reference, greedy prefix matches 21/52 tokens before
  diverging — expected Q8-vs-FP32 quantization noise (the harness reports
  metrics, it does not gate). Q4-logits comparison stays self-contained
  against recorded reference tokens (`upstream-arm64-q4`, green).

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

## Addendum: Phase-2 bare-metal TCG verification (2026-12-25)

The TCG-safe shutdown work committed with this merge is now proven
end-to-end on this x86_64 host (QEMU 11.1.3, TCG, cortex-a72):

```sh
make os-arm64-img AARCH64_AS=aarch64-elf-as AARCH64_LD=aarch64-elf-ld
timeout 300 qemu-system-aarch64 -M virt -cpu cortex-a72 -m 2G -smp 1 \
    -kernel build/asm-llm-os-aarch64.img \
    -initrd models/qwen3-0.6b-q8_0.asmbin \
    -append 'selftest ctx=256' -nographic -display none
```

Result: banner, DTB parse, 643 MB model load from initrd, checkpoint
selftest (save+load ok, empty-slot rejection), `[selftest] done`, clean
poweroff, exit 0. Two findings drove the fix:

1. **Shutdown must use HVC, not SMC, on QEMU virt.** The QEMU virt DTB
   advertises `psci { method = "hvc" }`. At EL1 with `HCR_EL2.TSC=0`
   (QEMU TCG default) `smc #0` is UNDEFINED (observed: EC=0 exception at
   the SMC site); `hvc #0` traps to EL2 where QEMU emulates PSCI
   SYSTEM_OFF and powers the machine off. Verified with isolated probe
   kernels: SMC -> hang/UNDEF, HVC -> exit 0. `qemu_shutdown` now issues
   HVC first and keeps SMC as the real-hardware fallback. The earlier
   "syscon poweroff" write targeted 0x09000010, which is a reserved PL011
   register slot (UART_IBRD is 0x24 -> 0x09000024), not any poweroff
   register; removed. (Also probed
   and ruled out: fw_cfg 0x09020000 + 0x5555, GED 0x09080000.)

2. **QEMU does not pass the DTB in x0 for ELF `-kernel` boots — intended,
   long-standing behavior (root cause now resolved, 2026-12-26).** Observed
   x0=0 with and without explicit `-dtb`; a raw binary kernel receives the
   DTB pointer correctly, at `align2MB(initrd_end)`. Upstream verdict from a
   full source/history audit (qemu @ v11.1.3 + blame, primary-source checked):
   `hw/arm/boot.c` assumes "raw images are linux kernels, and ELF images are
   not" (`is_linux`); only the `is_linux` path writes the small AArch64
   bootloader stub (`ldr x0, arg` = DTB) and jumps to it, while ELF boots
   jump straight to the ELF entry with no registers set (x0 = reset 0). The
   split dates to 2007 (`1c7b3754f6`, Paul Brook, u-boot image loading) and
   the AArch64 stub with the same gating to 2013 (`4d9ebf751a`, Hamayun/
   Maydell); no version through 11.1.3 or flag restores DTB-in-x0 for ELF,
   and no qemu-devel proposal was found. Not a regression; nothing to file
   upstream. The kernel therefore must be booted as a raw image
   (`os-arm64-img` / `os-arm64-run` already do this). With the ELF path the
   DTB is missed and `fs_open_initrd` fails with "failed to load .asmbin
   model from initrd" -- this was the real cause of the earlier TCG boot
   failures, not the arena/shutdown changes (confirmed by rebuilding the
   pre-fix sources: identical failure). QEMU 11 also places `-initrd`
   directly after the kernel (0x48000000 here), not at top of RAM, so the
   normal arena range is used; the initrd-arena fallback in `mem_init` was
   exercised separately (forced top-of-RAM DTB + `-device loader`): fallback
   heap `[align2MB(kernel_end), initrd_start)` ~1.4 GB, model loads intact,
   generation decodes tokens.

## Follow-ups (2026-12-25)

- Phase-2 selftest output formatting: `msg_selftest_slot_empty` had a
  dangling `": "` and `msg_selftest_done` lacked a leading newline; the
  lines ran together. Both fixed in `kernel.S`; TCG boot output is now
  one item per line, still exits 0.
- `05-ebpf-jev/ml/out/gbdt_aux_leaves.npy`: was never committable
  (`ml/out/*.npy` gitignored), which blocked `testbed/verify.py` on fresh
  checkouts (`FileNotFoundError` -> `JEV_GUEST_FAILED`). Added
  `ml/regen_aux_leaves.py`: reproduces the file without torch (seeded
  dataset generator + RNG-free `trees.fit`; `rt` from the committed
  `eval_metrics.json`) and hard-fails unless regenerated channel-0 leaves
  are bit-identical to the committed `ebpf_jev_gbdt.bin` (they are).
  The 3.2 KB result is un-ignored via a targeted `!` rule and committed,
  so `verify.py`'s npy-read path (`(32,16,3)` `<i2` -> tree-heads blob)
  works on any checkout.

## Phase-05 guest verification + mem_init fallback (2026-12-26)

- `testbed/run_vm.sh verify` now passes end-to-end on this host
  (`JEV_GUEST_SUCCESS`, exit 0): Debian trixie 6.12.122 KVM guest,
  `bpf` in the active LSM list, BPF object + skeleton + warden + parity
  checker compiled in-guest, 500 parity vectors at 0 LSB, 5 x 10k-event
  latency benchmarks (noop hook p50 155 ns .. recurrent_jev 2.3 us,
  0 denied).
- `testbed/build.sh` no longer requires passwordless sudo: without it the
  export is unprivileged and setuid/setgid bits are stripped from the image.
  Reason: non-root `tar -xp` keeps setuid bits but drops root ownership, so
  setuid-1000 binaries make root *drop* privileges on exec (`euid := file
  owner`) and every guest mount failed with "must be superuser". The host CA
  bind is now a private `relabel=z` copy (the canonical path is a symlink
  rootless containers cannot resolve, and SELinux denies `tls_ca_cert_t`).
- `mem_init`'s initrd-arena fallback is exercised: forced top-of-RAM initrd
  via hand-built DTB (`-dtb`, initrd-end = ram_end) plus the model placed
  with `-device loader,file=...,addr=0x99a0f400`. Normal range collapses to
  0, fallback heap becomes `[align2MB(kernel_end), initrd_start)` (~1.4 GB),
  model loads intact and generation decodes tokens. QEMU_EXIT=0.

## ML pipeline reproduction with real torch (2026-12-26)

Full retrain (`train_and_eval.py`, seeds fixed: `manual_seed(924)`,
`use_deterministic_algorithms(True)`) on python 3.12 / torch 2.16.0+cpu /
numpy 2.5.5, output to a scratch dir so committed artifacts were untouched.

- Fresh run is internally self-consistent: its own C-parity check reports
  500/500 vectors matched.
- GBDT temperature tz reproduces **exactly** (0.12500000000000003 both).
- Recurrent temperature rt does **not**: 0.6243004886 (committed) vs
  0.6882179854 (repro). Neural weights are not bit-reproducible across
  torch versions/hardware; the committed artifacts came from a different
  torch build. Honest verdict: committed artifacts are canonical, torch
  retraining is distribution-reproducible but not bit-reproducible.
- Tree stage is deterministic and proven identical: all 512 committed
  int16 leaves fall within 1 LSB of `rint(leaves_repro * rt_c / rt_r)`
  (474/512 exact after rescale) -> raw fitted leaves match; the only
  difference is the rt scaling folded into the deployed model. Combined
  with `regen_aux_leaves.py`'s bit-identity check on channel 0, the whole
  numpy-side pipeline (fit -> tz -> deployed scaling -> aux leaves) is
  proven deterministic against the committed reference.

## TCG end-to-end generation (2026-12-26)

`prompt=hi ctx=256 maxtok=16` under qemu TCG (cortex-a72, 2G): model
loaded (layers=28, dim=1024, vocab=151936), prefill 23 tok @ 0.28 tok/s,
decode 28 tok @ 0.21 tok/s, coherent full response ("Hello! I'm glad to
see you again..."). The earlier "does TCG generation complete" question
is answered yes; the prior exit 124 was the 300 s wall-clock cap, not a
fault. QEMU then waits at the interactive prompt (by design), so the run
was stopped manually rather than exiting on its own.

