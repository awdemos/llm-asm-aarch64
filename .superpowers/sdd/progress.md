# SDD progress — native AArch64 NEON port of Phase 1

- Worktree: /home/andrewh/.local/share/opencode/worktree/8de873/aarch64-neon-port (detached HEAD)
- BASE commit: fc0a47f (plan commit)
- Preflight resolution: port both v1 (FP32-scale) and v2 (FP16-scale) matmul paths so scripts/test_math.py passes unchanged (user decision 2026-11-25).
- Host: aarch64; model symlink models -> /home/andrewh/llm.asm/models; x86 oracle built in build/asm-llm, run via `qemu-x86_64`.
- x86 cross-linker for optional x86 rebuild: LD=/tmp/opencode/x86-toolchain/root/usr/bin/x86_64-linux-gnu-ld with LD_LIBRARY_PATH=/tmp/opencode/x86-toolchain/root/usr/lib/aarch64-linux-gnu.
- Baseline: python3 scripts/test_math.py via qemu-x86_64 build/test_math — ALL PASS (FAST_Q8=1; v1 9.537e-07, v2 5.960e-07).

## Tasks
Task 1: complete (commits fc0a47f..5c97a52, smoke passes; direct execution per user override)
Task 2: complete (math kernels + scalar smoke; direct; scalar smoke passes with exp(1) checked numerically)
Task 3: complete (Q8 GEMV kernels; math parity all thresholds pass; v1/v2 max err 9.537e-07)
Task 4: complete (thread pool; clone/futex dispatch, deterministic 4-thread matmul; test stable x20)
Task 5: complete (tokenizer + model header loading; header smoke and chat/raw token parity verified)
Task 6: complete (native Phase 1 engine: transformer_forward + GQA attention/KV cache, compute_logits, CLI/REPL/generation, --print-tokens, raw Linux syscalls; arm64/arm64-check targets added without touching x86 sources or existing targets)
Task 7: complete (verification: make arm64-check + scripts/test_math.py all pass; x86 FAST_Q8=1 token parity bit-exact with --print-tokens across multiple prompts/thread counts; static aarch64 ELF with no dynamic section)
  - Parity fixes: Q8 DOT32 integer grouping matches vpmaddubsw/vpmaddwd; Q8/dot reductions match x86 association; softmax keeps the second 8-wide exp half outside v0..v5; dequant_row_q8_0 handles both 16-byte halves of each 32-byte block; vec_add stride fixed; SYS_clock_gettime uses native number 113.
  - Debug verification: 6572 sequential transformer dump records match x86 bit-for-bit (all markers including LOGITS000); generated tokens match x86 oracle for 1- and 2-thread runs.
