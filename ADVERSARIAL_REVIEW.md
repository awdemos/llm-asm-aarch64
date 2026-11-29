# Adversarial Review — aarch64 port (Qwen3-0.6B Phase 1)

Scope: whole repo, deep focus on `aarch64/` + recent uncommitted changes (`main.S` x22 chat-region fix, `read_stdin_line` sp+32 buffer, `scripts/verify_ref.py` device_map removal). x86-64 reference files reviewed only for parity, not in depth. ELF header / libc are by design (out of scope).

Method: reviewer pass (R, subagent, ~36 min) + challenger pass (C, subagent, ~8 min) + independent spot-verification by M (parent) of every finding. Same model family (Inkling-2-Mini) for R and C — record this as a limitation; findings were re-checked against code by the parent before acceptance.

Evidence commands (in worktree): `make arm64-check` (all PASS), `make arm64-smoke arm64-test-math-scalar arm64-test-math` (all PASS), `touch aarch64/constants.inc && make arm64` (relink only, main.o unchanged — F1), `grep`/`sed` on cited lines, chat smoke with bogus command (F6).

## Findings (severity-ranked)

- F1 [MEDIUM] stale build — `Makefile` (~line 196): pattern rule `$(ARM64_BUILD)/%.o: aarch64/%.S | $(ARM64_BUILD)` has no `.inc` prerequisites. Confirmed: after `touch aarch64/constants.inc`, only `ld` re-runs; `main.o` keeps its old timestamp. Fix: add `aarch64/constants.inc` (and other `.inc`) as prerequisite of every `.S` rule.
- F2 [MEDIUM] `arm64-check` coverage gap — `Makefile:211` (`arm64-check: arm64 arm64-test-math arm64-test-threads arm64-test-model`) never runs `arm64-smoke` or `arm64-test-math-scalar`. Fix: add both deps.
- F3 [MEDIUM] no model-layout validation — `aarch64/transformer.S` ~93-108 (`model_init`): header magic/version/size only. A `.asmbin` with valid magic/version/size but garbage `off_*` offsets or inflated `n_layers`/`n_heads` passes `.Lload_hdr` and later dereferences/indexes bounds-unchecked → crash (DoS-class, not unsafe control flow). Fix: validate each `off_*` region fits within the file size before mmap; reject gracefully on failure.
- F4 [LOW] silent truncation — `aarch64/main.S` ~784-804 (`read_stdin_line`): a single input line > 4095 bytes is silently discarded while bytes are consumed until LF/EOF (loop keeps draining, x21 stays capped). Fix: report/reject on overflow; at minimum warn on truncation.
- F5 [LOW] docs drift — README.md has zero `arm64`/`aarch64` mentions (design doc line 67/120 and spec still describe only x86 `build/asm-llm`); design doc line 69 claims `arm64-check` runs "ELF/readelf/line-count sanity" but the target only runs `ls`/`file`/`readelf -d` (no line-count). Fix: add AArch64 section to README (build, test, parity harness, `--compare-asm` example); add the line-count step or update the doc.
- F6 [LOW] unknown slash commands — `aarch64/main.S` ~345-380: unknown `/bogus` is silently treated as prompt text and auto-generated instead of an error/reply. Verified by chat smoke (`printf '\n\n/BOGUS\nHello!\n' | ./build/asm-llm-aarch64 --chat -t 1`). Fix: recognize leading-slash lines; on unrecognized command print error and continue the REPL.
- F7 [LOW] uncommitted `scripts/verify_ref.py` — `~line 353`: `device_map="cpu"` removed from `AutoModelForCausalLM.from_pretrained(...)`. Benign in modern transformers (CPU default); recorded here but not in commit history. Fix: document in commit message; keep `device_map="cpu"` if the target transformers version requires explicit CPU.

## Not-reachable latent (not shipped-path)
- tokenizer.S ~179-183: `sub x3, x21, #16` where `x21 = max_toks`; with `max_toks < 16` the value wraps negative and `tok_encode_bpe` writes run unguarded (negative pointer). Unreachable today: all three call sites (`aarch64/main.S:232/293/406`) pass the `#MAX_PROMPT_TOKENS` (8192) constant. Recorded as LOW; fix by clamping (or `b.hs` error) inside `tok_build_chat_prompt` for API-misuse robustness.

## Lens verdicts
- security: COVERED — static ELF + raw syscalls; F3/F4/F6.
- correctness: COVERED — F1/F6; tests pass.
- spec-compliance: COVERED — F5; F2.
- performance: SKIPPED — single 1-thread smoke only (16.16 tok/s prefill, 11.88 tok/s decode); no multi-thread timing this session; `--compare-asm` not re-run.
- abuse: COVERED — F3/F4/F6.
- operational: COVERED — F1/F2/F5; `arm64-smoke`/`arm64-test-math-scalar`/`arm64-test-math`/`arm64-test-threads`/`arm64-test-model` all PASS this session.
- governance: SKIPPED — no policy items in scope; F7 logged.

## Unverified (needs runtime/experiment before trusting)
- Full parity vs bf16 reference after the uncommitted `main.S`/`verify_ref.py` changes: prior known-good parity (64/64 @1/16 threads, 32/32 greedy, cosine ~0.9998) is on file but was NOT re-run this session after the diff.
- `--compare-asm` (asm vs torch parity) not re-run this session.
- Multi-thread timing on the current uncommitted diff.
- `test_threads.S:60-83` (matmul_set_fp16/tp_init/packing) not re-read this session — supported by PASS, no separate corruption test.
- check_model_aarch64.py / check_threads_aarch64.py output semantics — no separate ad-hoc corruption test run.
- x21 double-increment in arg parsing (NEXT_ARG add #1 then .arg_next) — read as intentional flag+value pair; no test to isolate.

## Same-family limitation
R and C ran on the same model family (Inkling-2-Mini) as the parent. Findings were re-verified by the parent against code before acceptance; no independent-model check was performed.

## Recommended fixes (not applied — awaiting confirmation)
F1, F2 (both HIGH-confidence, low-risk, mechanical); F5 (docs, low risk); F6 (REPL command-error, low risk); F4 (warn on truncation); F3 (bounds validation — needs a decision on graceful-error semantics); F7 (document commit message); tokenizer.S clamp (small, add guard).
