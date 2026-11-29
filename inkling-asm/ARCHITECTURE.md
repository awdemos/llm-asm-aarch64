# Inkling-2-Mini-Prime — architecture spec (I0)

Reference for the bare-metal AArch64 port. Extracted from
`transformers/models/inkling2_loop/modeling_inkling2_loop.py` (the `rse` venv
fork) and `config.json`. The golden output reference is `reference/golden.json`
(greedy tokens + logprobs from the running SGLang server) and
`reference/hf_intermediates.npz` (per-layer-pass hidden states from the HF
model — the authoritative oracle).

> **CORRECTION (important).** The model is **`inkling2_loop`**, a *recurrent*
> architecture — NOT the single-pass `inkling2`. The first draft of this spec
> and the numpy `forward_ref.py` were based on `inkling2` and are therefore
> wrong; the loop structure below supersedes them. See "Loop structure".

> **Scope note.** This is a large, custom MoE + recurrent architecture —
> nothing like the Qwen3 dense engine. The port is staged (I0 spec/reference →
> I1 exporter → I2 tokenizer → I3+ kernels), each kernel verified against the
> HF per-layer intermediates (`hf_intermediates.npz`) and the golden output.

## Loop structure (the defining feature)

`loop_config = {core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64,
is_varloop: False}`. The 24 layers run as:

1. **Pre-loop** layers 0..5 — once.
2. **First pass** over core layers 6..17 — once (builds `block_states`).
3. **Passes 2 and 3** over core layers 6..17 — each pass **restarts from the
   pre-loop hidden/block states** and receives **messages** from the previous
   pass via `message_input(prev_block_states, prev_hidden, loop_layer_idx)`
   (a `MessageAttentionResidual`, gated by a rank-64 `MessageGate`). Each pass
   uses its own KV/conv cache slice (`cache_offset`).
4. **Post-loop** layers 18..23 — once.
5. `final_input` block-residual → final RMSNorm → untied `unembed` → softcap.

So a forward pass executes 6 + 12×3 + 6 = **48 layer-passes** (matches the 49
hidden states in `hf_intermediates.npz`: embed + 48). The core layers 6..17
are the "loop" (recurrent-depth) block; `loop_config` gates how many times.

The per-layer math (attention, conv, MoE, norms — below) is unchanged from the
component sections; what changes is the **control flow** (the loop + messages).

## Config (text)

| field | value |
|---|---|
| hidden_size | 2304 |
| num_hidden_layers | 24 |
| num_attention_heads | 24 |
| num_key_value_heads | 8 (GQA, 3 groups) |
| head_dim | 128 |
| vocab_size | 201024 (unpadded 200058) |
| moe: n_routed_experts | 128 |
| moe: num_experts_per_tok (top_k) | 8 |
| moe: scoring_func | **sigmoid** (not softmax) |
| moe_intermediate_size | 1152 (per-expert FFN) |
| sconv_kernel_size | 4 |
| d_rel / rel_extent | 16 / 1024 |
| log_scaling_alpha / n_floor | 0.1 / 8192 |
| qk_l2_clip_threshold | 22.627416997969522 (=sqrt(512)) |
| rel_l2_clip_threshold | 8.0 |
| final_logit_softcapping | 30.0 |
| rms_norm_eps | 1e-6 |
| rope_theta | 1000000.0 (vision only; text uses rel-pos bias, not RoPE) |
| sliding_window_size | 1024 |
| local_layer_ids (hybrid_sliding) | 0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22 |
| n_layers_per_attn_res_block | 6 |
| quantization | ModelOpt **NVFP4** (4-bit float weights) |
| tie_word_embeddings | **false** (embed and lm_head are separate tensors) |

Layer type: `layer_types[i] == "hybrid_sliding"` for i in local_layer_ids →
sliding-window attention (window 1024, swa_* head counts); otherwise full
attention. All layers are MoE.

## Token flow

```
input_ids
  -> embed_tokens (untied)                          [B,T,2304]
  -> block_states = empty [B,T,0,2304]
  -> for layer i in 0..23:
        hidden = DecoderLayer_i(hidden, block_states, masks, rel_dist, pos)
        if i is block boundary (i % 6 == 0):  block_states = cat(block_states, hidden_prev)
  -> hidden = final_input(block_states, hidden)[0]   (BlockAttentionResidual)
  -> hidden = final RMSNorm(hidden)
  -> logits = lm_head(hidden)                        [B,T,200058]
  -> logits = softcap(logits) = 30 * tanh(logits/30)
```

`position_ids` = arange(seq) + past. `relative_distance[q,k] = q - k` (full) /
windowed (sliding); used by the relative-position bias.

## Decoder layer (Inkling2FullDecoderLayer / Sliding)

Per layer, in order (all matmuls bf16, norms/softmax/router fp32):

1. **attention_input** = BlockAttentionResidual(num_queries=3) over
   `block_states` + current hidden → (q_in, k_in, v_in). (Layer 0: q=k=v=hidden.)
2. **Q** = q_proj(q_in): `linear(2304→24*128)` → per-head **LogScaledL2Clip**
   (learned scale[24,128] → L2-clip to 22.627 → × log-scale τ(pos)).
3. **K** = k_proj(k_in): `linear(2304→8*128)` → **DynamicShortConvolution** →
   per-head **L2Clip** (22.627).
4. **V** = v_proj(v_in): `linear(2304→8*128)` → **DynamicShortConvolution** →
   per-head **UnweightedRMSNorm** (eps 1e-6).
5. **attention** (GQA 24Q/8KV, scale = 128^-0.5): scores =
   q·kᵀ·scale + **relative_position_bias**(hidden, rel_dist, pos) ; add
   **sinks** (`sink_proj(hidden)` per head); softmax; ·V. Sliding layers mask
   to window 1024.
6. **O** = o_proj(attn, hidden): `attn *= sigmoid(gate_proj(hidden))` →
   `linear(24*128→2304)`.
7. **post_attention_convolution**: ShortConvolution (depthwise causal conv1d
   k=4): `out = (conv(x) + x) / sqrt(5)`, fp32.
8. residual bookkeeping: at block boundary, push prev hidden into block_states;
   else `residual = block_residual + hidden`.
9. **mlp_input** = BlockAttentionResidual over block_states + hidden.
10. **MoE** = SparseMoeBlock(post_attention_layernorm(mlp_in)):
    - **router**: `logits = W_r · x` (fp32, [128,2304]); `scores = sigmoid(logits)`
      (scoring_func="sigmoid", NOT softmax); `idx = top8(scores +
      e_score_correction_bias)`; `w = scores[idx]`; `w /= sum(w)+1e-20`;
      `w *= routed_scaling_factor` (route_scale).
    - **experts** (intermediate 1152): for each selected expert e:
      `gate_up = W_gu[e]·x` (→2*1152); `h = SoftcappedSwiGLU(gate, up)`;
      `y = W_down[e]·h`; accumulate `w·y` (fp32).
    - SoftcappedSwiGLU: softcap(gate) * (up) with SiLU; softcap via tanh.
11. **post_mlp_convolution**: ShortConvolution (k=4), as step 7.
12. `hidden = residual + mlp_out`.

## Component math (exact)

- **RMSNorm** (weighted): `x/sqrt(mean(x^2)+eps) * weight`, fp32 → dtype.
- **UnweightedRMSNorm**: `x/sqrt(mean(x^2)+eps)` (no weight).
- **L2Clip(thr)**: per head-vector `v *= min(thr/(||v||+1e-6), 1)`.
- **ScaledL2Clip**: learned `scale[heads,dim]` then L2Clip.
- **LogScale**: `τ = 1 + 0.1*log(max((pos+1)/8192, 1))`; `x *= τ`.
- **LogScaledL2Clip** = L2Clip(scale·x) then LogScale.
- **RelativePositionBias**: `rs = norm(linear(x)) [.,24,16]`; `rel = rs @ proj[16,1024]`;
  `bias[q,h,k] = rel[q,h, clamp(dist,0,1023)]`, zeroed where `dist<0 or dist>=1024`.
- **ShortConvolution** (depthwise causal, k=4, fp32): `y = (causal_conv1d(x,w) + x)/sqrt(5)`.
- **DynamicShortConvolution**: conv weights generated from the layer input
  (see modeling source — a small projection produces per-position kernels).
- **Softcap(c)**: `c * tanh(x/c)`.

## Weights & tokenizer

- **NVFP4** (ModelOpt): 4-bit float, per-block scales. The exporter (I1) must
  dequant or repack for the engine; the reference runs dequant to bf16.
- **tiktoken** tokenizer, vocab 201024 (`tiktoken/tokenizer.model`). The
  engine's tokenizer (I2) must match its encode/decode.
- Checkpoints: `model-00001-of-00001.safetensors` (19.5 GB), `mtp.safetensors`
  (MTP drafter — out of scope for a text-only engine).

## Verification plan

- **Output level** (have it): `reference/golden.json` — greedy tokens + logprobs
  for 8 probes. The engine's final logits/tokens must match.
- **Layer level** (TODO, needs the HF model loaded with hooks): capture
  per-layer hidden states / attention / MoE intermediates for one probe, to
  verify each kernel independently. Deferred until GPU memory allows (the
  running server holds the model).
