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

## Weight layout (N1 — fp16 safetensors, 20 layers stacked)

`checkpoints/needle3.safetensors` is **fp16, unquantized** (cactus-quants is a
deploy-time repack, not in this file). 64 tensors; the 20 layers are stacked
with a leading layer dim.

- `embedding/embedding` [8192,768] (tied input + output head)
- `stack/layers/block/self_attn/{q_proj[20,768,576], k_proj[20,768,96],
  v_proj[20,768,128], out_proj[20,768,768], gate_proj[20,768,768],
  q_norm[20,48], k_norm[20,48], q_taps[20,3,576], k_taps[20,3,96],
  v_taps[20,3,128]}`
- `stack/layers/block/hadamard_mlp/{w1a,w1b,w2a,w2b,w3a,w3b [20,32,32],
  d1..d4 [20,1024], b2[20,1024], cond_v[20,768,8], cond_u[20,8,1024]}`
- `stack/layers/block/{ZCRMSNorm_0,post_attn_norm,pre_hada_norm}/scale [20,768]`,
  `attn_gate[20]`
- `stack/mhc_{a,b,phi}_{pre,post,res}` — hyper-connection params
  (phi_pre/post [20,3072,4], phi_res [20,3072,16], b_res [20,4,4]; 3072=4·768)
- `stack/final_norm/scale [768]`
- `engrams_{0..4}/{embedding[6,18432,128], key_proj[768,768],
  value_proj[768,768], taps[4,768]}` (for layers 3,7,11,15,19)
- `confidence_head/{gain[21,4], probes[21,4,768], query[4,768],
  row_bias[4,21,4], proj/kernel[3072,1], proj/bias[1]}`

## Tokenizer (N2 — sentencepiece)

`reference/tokenizer.model` (+ `.vocab`), vocab 8192. Special ids: PAD=0,
EOS=1, BOS=2, UNK=3, im_start=4, im_end=5, think 6/7, tools 8/9,
tool_call 10/11, tool_result 12/13, context 14/15, extract 16/17, schema 18/19.
Reference encode verified against the oracle (`reference/capture_oracle.py`).
