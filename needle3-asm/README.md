# needle3-asm — from-scratch AArch64 engine for Cactus Needle 3

A from-scratch AArch64 (NEON) inference engine for **Cactus Compute Needle 3**,
a 121M-param on-device tool-calling model, built on this host (GB10 aarch64) in
the spirit of this repo's zero-libc engines. Unlike Inkling (~10B), Needle 3 is
tiny, so a CPU/NEON engine runs **fast under QEMU TCG** — a good fit for the
bare-metal / hypervisor target.

## Status: N0 (spec + golden reference)

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — the model spec, from the `needle`
  package's JAX `architecture.py` (the authoritative reference for this model).
  Custom: Hadamard/Kronecker MLP, engram n-gram memory, mhc hyper-connection
  residuals, GQA + qkv-conv, probe/confidence heads, ladder slicing.
- **[reference/golden.md](reference/golden.md)** — golden prompt template +
  sample tool-call outputs from the JAX reference.
- Weights: `../checkpoints/needle3.safetensors` (242 MB, downloaded via
  `needle download needle3.safetensors`).

## Staged plan

| stage | deliverable | status |
|---|---|---|
| N0 | architecture spec + golden reference | **done** |
| N0b | per-layer hidden states + logits from JAX (kernel oracle) | pending |
| N1 | parse safetensors + cactus-quants (2/4-bit) weight format | pending |
| N2 | sentencepiece tokenizer | pending |
| N3 | kernels: ZCRMSNorm, GQA+qkv-conv+RoPE attention | pending |
| N4 | kernels: Hadamard/Kronecker MLP | pending |
| N5 | kernels: engram, mhc hyper-connections, probe/confidence heads | pending |
| N6 | full engine + QEMU bare-metal harness, verified vs golden | pending |

## Reference runtime

The JAX reference runs on CPU: `~/venvs`→ the `whistle` venv has jax[cpu],
flax, optax, sentencepiece, safetensors installed. Run:
`~/.venvs/whistle/bin/needle run --checkpoint checkpoints/needle3.safetensors
--query "..." --tools needle3-asm/reference/sample_tools.json --temperature 0`.
