# needle3-asm — from-scratch AArch64 engine for Cactus Needle 3

A from-scratch AArch64 (NEON) inference engine for **Cactus Compute Needle 3**,
a 121M-param on-device tool-calling model, built on this host (GB10 aarch64) in
the spirit of this repo's zero-libc engines. The whole model — embedding,
engram n-gram memory, 20 mhc hyper-connection layers (GQA attention +
Hadamard/Kronecker MLP), confidence head, tied-embedding logits, greedy
decode — runs in a single no-libc AArch64 binary (`build/needle`).

## Status: full engine VERIFIED vs oracle

`./verify.sh` rebuilds everything and checks every stage against the golden
references:

- ZCRMSNorm / GQA attention / Hadamard MLP kernel harnesses — PASS
- all 20 layer stream states, final logits — rel ~1e-6 vs the fp32 numpy
  reference (which itself reproduces the JAX bf16 oracle's argmax + tokens)
- confidence head scalar — rel ~2e-6
- greedy decode of 32 tokens — **exact match** with the JAX oracle
  (`<tool_call>[{"name":"get_weather","arguments":{"city":"Paris"}}]</tool_call>`)

## Layout

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — the model spec, from the `needle`
  package's JAX `architecture.py` (the authoritative reference for this model).
- `engine/needle.S` — the full engine (forward + confidence + greedy decode).
- `engine/kernels.inc` — shared NEON fp32 kernels: matmul, conv taps, per-head
  ZCRMSNorm, RoPE, GQA attention core, softmax, vectorized exp (Cody-Waite +
  degree-5 poly), sigmoid/silu gates, Kronecker MLP stages.
- `engine/sys.inc` — no-libc Linux syscall helpers (openat/mmap/write/exit).
- `engine/test_zcrms.S`, `test_attn.S`, `test_mlp.S` — per-kernel harnesses.
- `reference/` — oracle capture (`capture_oracle.py`), golden exporters
  (`export_n0c/n3b/n4/n5.py`), and `numpy_ref.py`, the validated fp32
  full-forward reference used for per-stage goldens.
- `compare.py` — fp32 comparator (abs < 1e-3 or rel-to-scale < 1e-5).

## Running

```sh
# export goldens + weights (one-off, uses the whistle venv)
cd reference
~/.venvs/whistle/bin/python capture_oracle.py     # JAX oracle -> oracle.npz
~/.venvs/whistle/bin/python export_n0c.py         # embedding + zcrms goldens
~/.venvs/whistle/bin/python export_n3b.py         # attention goldens
~/.venvs/whistle/bin/python export_n4.py          # hadamard goldens
~/.venvs/whistle/bin/python export_n5.py          # all engine weights + traces
cd ..

./verify.sh          # build + verify everything
./build/needle 0     # forward on the golden prompt: dumps logits/intermediates
./build/needle N     # greedy-decode N tokens -> data/gen_ids.i32
```

Weights come from `../checkpoints/needle3.safetensors` (fp16, unquantized;
the engine computes in fp32). The decode loop currently recomputes the full
forward per token (~0.8 s/token at T≈100 on this host) — a KV-cache
incremental path is the obvious next optimization, along with a QEMU
bare-metal harness (the engine is already no-libc).

## Reference runtime

The JAX reference runs on CPU in the `whistle` venv (jax[cpu], flax, optax,
sentencepiece, safetensors):
`~/.venvs/whistle/bin/needle run --checkpoint checkpoints/needle3.safetensors
--query "..." --tools needle3-asm/reference/sample_tools.json --temperature 0`.
