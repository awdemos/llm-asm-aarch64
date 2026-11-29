# Needle 3 — architecture spec (N0)

Reference for a from-scratch AArch64 asm inference engine. Extracted from the
`needle` package's `model/architecture.py` (JAX/Flax reference — the
authoritative source for THIS model, unlike the Inkling detour). Weights:
`checkpoints/needle3.safetensors` (242 MB). Golden behavior:
`reference/golden.md`.

Needle 3 is a **121M-param tool-calling model** by Cactus Compute. Tiny, but
architecturally custom and efficient (built for on-device / WASM).

## Config

| field | value |
|---|---|
| vocab_size | 8192 (sentencepiece) |
| d_model | 768 |
| num_layers | 20 |
| num_heads / num_kv_heads | 12 / 2 (GQA) |
| qk_head_dim / v_head_dim | 48 / 64 |
| rope_theta | 100000 |
| sliding_window | 1024 |
| global_layers (full attn) | 4, 9, 14, 19 (others sliding) |
| engram_layers | 3, 7, 11, 15, 19 |
| engram orders / slots / sub_dim | (2,3) / 18432 / 128 |
| mhc_lanes | 4 (multi-lane hyper-connection residual) |
| qkv_conv_taps | 3 |
| embedding_dim / probes / queries | 128 / 4 / 4 |
| quant (cactus-quants) | embedding=4b, mhc=4b, default=2b, group 128; kv 8b, act 8b |
| heads | confidence |

## Layer (Block)

```
x = engram_inject(x)                         # only at engram_layers
x = x + attn_gate * Attn(ZCRMSNorm(x))       # GQA + qkv_conv, RoPE
x = x + HadamardMLP(ZCRMSNorm(x))            # Kronecker/Hadamard MLP
```
(all norms ZCRMSNorm = zero-centered RMSNorm; residuals gated/scaled)

## Custom components

- **ZCRMSNorm**: zero-centered RMSNorm (`(1+weight)` gain), the only norm.
- **MultiHeadAttention**: GQA (12Q/2KV), qk_head_dim 48 / v_head_dim 64, RoPE
  (theta 1e5), a depthwise **qkv_conv** (3 taps) on Q/K/V, sliding window 1024
  except global_layers (full attention).
- **HadamardMLP**: a Kronecker/Walsh-Hadamard-factored MLP. Pad d_model→n=1024;
  a conditioning gate `cond = 1 + softmax(x·cond_v)·cond_u`; then three
  `_kron_apply` stages (block-diagonal Walsh factors `w{1,2,3}{a,b}` with
  permutations `p1,p2`) interleaved with `silu`, diagonal gains `d1..d4`, bias
  `b2`; slice back to d_model. (Efficient: O(n·√n) instead of O(n²).)
- **Engram** (n-gram memory): embedding tables `[num_tables, 18432, 128]`
  gathered by n-gram indices (orders 2,3) of the input tokens; projected to
  key/value; value passed through a causal conv (ENGRAM_CONV_TAPS taps). Injected
  into the block via a sigmoid gate on the RMS-normalized states.
- **mhc (multi-lane hyper-connection)**: the residual stream is `mhc_lanes=4`
  lanes; each layer mixes lanes via a **Sinkhorn-normalized** learned matrix
  (`hres`) plus learned pre/post gates (`hpre`, `hpost`) — a hyper-connection
  residual (see `_ScanBody.advance`). This replaces a plain residual add.
- **Probe / Confidence heads**: `ProbeHead`/`ConfidenceHead` pool the final
  cells with learned probes/queries and emit a confidence score.
- **Ladder** (`ladder_*`): variable depth/width inference (early-exit /
  sub-network slicing) — optional; the default full model runs all 20 layers.

## Prompt format (sentencepiece tokenizer)

```
<|im_start|>user
<tools>[{...tool defs...}]</tools>
{query}<|im_end|>
<|im_start|>assistant
```
Output: `<tool_call>[{"name":...,"arguments":{...}}]</tool_call><|im_end|>`
(optionally preceded by a `<think>...</think>` block).

## Weights

`needle3.safetensors` — 242 MB. Quantized with **cactus-quants**
(embedding 4-bit, mhc 4-bit, default 2-bit, group 128). N1 must parse this
format (or dequant to a form the engine consumes).

## Verification plan

- **Behavioral golden** (have it): `reference/golden.md` — sample queries →
  tool-call outputs from the JAX reference.
- **Logit/hidden golden** (N0b): hook the JAX model to dump per-layer hidden
  states + logits for a fixed prompt, to verify each asm kernel.
