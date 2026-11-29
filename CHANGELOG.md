# Changelog

## v1.0.0 — 2026-11-28

First release with **all three phases complete on the AArch64 ship target**
(GNU-as + NEON, zero libc), verified on NVIDIA DGX Spark (Cortex-X925/A725).

### Phase 1 — Qwen3-0.6B inference engine (`aarch64/`)
- Full native AArch64 port: BPE tokenizer, Q8_0 GEMV kernels, thread pool,
  28-layer transformer forward pass, single-shot + `--chat` multi-turn REPL.
- Byte-identical generated tokens vs the x86-64 oracle (single-shot, 64-token,
  chat, and 1T/16T determinism).
- Hardening per `ADVERSARIAL_REVIEW.md`: `.asmbin` layout validation,
  clamped BPE encode count, unknown-slash-command guard, stdin truncation
  warning, complete `arm64-check` gate.

### Phase 2 — Bare-metal LLM OS (`02-baremetal-os/aarch64/`)
- Boots as a raw ARM64 Image under `qemu-system-aarch64` (KVM): EL2→EL1,
  1:1 MMU, DTB parsing, PL011 serial REPL (`/clear` `/think` `/bench` `/quit`).
- Runs the Phase 1 AArch64 engine via a `BARE_METAL` build; 64-token bench
  generation verified. Secondary cores parked (single-core inference).
- `make os-arm64`, `make os-arm64-img`, `make os-arm64-run`.

### Phase 3 — Mini-GPT trainer (`03-minigpt-train/aarch64/`)
- Generic thread pool + 4x16 NEON SGEMM (NN/TN/NT), full analytical backward
  pass, decoupled AdamW (f64 bias-correction powers), cosine LR + grad clip,
  `.gptckpt` checkpoints, headless CLI. TUI not ported.
- `make train-arm64-check` passes the full PyTorch CPU suite
  (`scripts/verify_train_ref.py`):
  - all 21 gradient tensors at `cosine_sim = 1.0000000000`
  - 10-step AdamW trajectory `max_loss_diff = 4.77e-7`
  - bit-exact determinism across `-t 1/8/16`
- Notable port bugs found and fixed during verification:
  - `dot_8w` accumulator clobbered by its own load (broke attention dQ/dK
    for head_dim ≥ 16; masked at hd=8 by softmax shift-invariance)
  - AdamW worker advanced 8 floats per 4-float iteration (half of every
    tensor never updated)
  - `md_beta2` f64 constant typo (0.99125 instead of 0.999)

### Extras
- `scripts/web_chat.py`: stdlib-only web chat UI on `0.0.0.0:8000` with
  per-session persistent `--chat` processes (multi-turn KV-cache),
  think-mode toggle, and idle-session reaper.
- x86-64 link rules are now arch-explicit (`ld -m elf_x86_64`) so the x86
  baseline also builds on AArch64 hosts.

### Baseline (unchanged)
- The complete x86-64 NASM trilogy remains in the repo as the verified
  reference implementation.
