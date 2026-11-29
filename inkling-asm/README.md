# inkling-asm — bare-metal AArch64 port of Inkling-2-Mini-Prime

A from-scratch AArch64 (NEON) inference engine for **Inkling-2-Mini-Prime**,
in the spirit of this repo's zero-libc Qwen3 engine (`aarch64/`), targeting
eventual use inside the EL2 surgeon. This is a large, staged effort — the
model is a custom MoE architecture (`inkling2_loop`), nothing like Qwen3.

## Status: I0 (reference + spec)

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — the full architecture spec (config,
  token flow, per-layer structure, exact component math, NVFP4/tokenizer
  notes), extracted from the `transformers` `inkling2` modeling source.
- **[reference/golden.json](reference/golden.json)** — golden output reference:
  greedy tokens + per-token logprobs for 8 probe prompts, captured from the
  running SGLang server (`reference/capture_golden.py`). The engine's output
  must match these.

## Staged plan

| stage | deliverable | status |
|---|---|---|
| I0 | architecture spec + golden reference | **done** |
| I0b | per-layer intermediates (HF hooks) for kernel-level verification | pending (needs GPU memory free) |
| I1 | NVFP4 MoE weight exporter → engine layout | pending |
| I2 | tiktoken tokenizer (vocab 201024) | pending |
| I3 | kernels: norms (RMSNorm / L2Clip / LogScale / RelPosBias) | pending |
| I4 | kernels: attention (full + sliding, sinks, gated output) | pending |
| I5 | kernels: short conv1d (static + dynamic) | pending |
| I6 | kernels: MoE (sigmoid router, top-8, softcapped SwiGLU experts) | pending |
| I7 | full layer + full model, verified against golden | pending |

## Reality check

This is a multi-session engine build (MoE + conv + two attention types +
rel-pos + softcap + NVFP4 dequant + tiktoken), each kernel needing byte-level
verification. The end result — a ~10B-param 4-bit MoE under TCG — will be far
slower than the Qwen3-0.6B engine. The reference (SGLang on the GB10 GPU) is
the practical way to *run* the model; this port is for the from-scratch-asm
goal.
