#!/usr/bin/env python3
"""Needle 3 — N3b: GQA attention weight + golden export (layer 0).

Dumps the layer-0 self-attention weights (fp32) and golden intermediates for
the attention block, for the golden prompt's 99 tokens.

Goldens are produced two ways and cross-checked:
  1. a numpy re-implementation of MultiHeadAttention.__call__ (flash=False path)
  2. the real JAX module (needle.model.architecture.MultiHeadAttention) applied
     with the checkpoint weights
The script asserts they agree, then writes the numpy intermediates as goldens.
"""
import json
import math
import os
import numpy as np
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CKPT = os.path.join(ROOT, "..", "checkpoints", "needle3.safetensors")
DATA = os.path.join(ROOT, "data")
EPS = 1e-6

# model config (TransformerConfig defaults for needle3)
N_HEADS, N_KV, D_MODEL = 12, 2, 768
QK_HD, V_HD, TAPS = 48, 64, 3
ROPE_THETA = 100000.0

shapes = {}


def dump(name, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.tofile(os.path.join(DATA, name + ".f32"))
    shapes[name] = list(arr.shape)
    print(f"  {name}: {arr.shape}")


def zcrms(x, scale):
    rms = np.sqrt((x.astype(np.float32) ** 2).mean(-1, keepdims=True) + EPS)
    return (1.0 + scale) * x / rms


def conv_taps(z, taps):
    # out[t] = sum_j taps[j] * z[t-j]  (causal, zero pad)
    out = taps[0][None, :] * z
    out[1:] += taps[1][None, :] * z[:-1]
    out[2:] += taps[2][None, :] * z[:-2]
    return out


def rope(x, cos, sin):
    # x [T,H,2*half], cos/sin [T,half]  (split-half / NeoX convention)
    half = x.shape[-1] // 2
    c = cos[:, None, :]
    s = sin[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def main():
    f = safe_open(CKPT, "numpy")
    P = "stack/layers/block/self_attn/"

    def w(name):
        return f.get_tensor(P + name)[0].astype(np.float32)  # layer 0

    Wq, Wk, Wv = w("q_proj/kernel"), w("k_proj/kernel"), w("v_proj/kernel")
    Wg, Wo = w("gate_proj/kernel"), w("out_proj/kernel")
    qn, kn = w("q_norm/scale"), w("k_norm/scale")
    qt, kt, vt = w("q_taps"), w("k_taps"), w("v_taps")
    for name, arr in [("wq", Wq), ("wk", Wk), ("wv", Wv), ("wg", Wg), ("wo", Wo),
                      ("qn", qn), ("kn", kn), ("qt", qt), ("kt", kt), ("vt", vt)]:
        dump(name, arr)

    x = np.fromfile(os.path.join(DATA, "zcrms0_out.f32"), dtype=np.float32)
    T = x.size // D_MODEL
    x = x.reshape(T, D_MODEL)
    dump("attn_x", x)

    # rope tables
    freqs = 1.0 / (ROPE_THETA ** (np.arange(0, QK_HD, 2, dtype=np.float32) / QK_HD))
    ang = np.outer(np.arange(T, dtype=np.float32), freqs)
    cos, sin = np.cos(ang), np.sin(ang)
    dump("rope_cos", cos)
    dump("rope_sin", sin)

    # ---- numpy re-implementation ----
    q = conv_taps(x @ Wq, qt)          # [T,576]
    k = conv_taps(x @ Wk, kt)          # [T,96]
    v = conv_taps(x @ Wv, vt)          # [T,128]
    dump("attn_qconv", q)
    dump("attn_kconv", k)
    dump("attn_vconv", v)

    qh = zcrms(q.reshape(T, N_HEADS, QK_HD), qn)
    kh = zcrms(k.reshape(T, N_KV, QK_HD), kn)
    qr = rope(qh, cos, sin)
    kr = rope(kh, cos, sin)
    vh = v.reshape(T, N_KV, V_HD)
    dump("attn_qrope", qr)
    dump("attn_krope", kr)

    scale = 1.0 / math.sqrt(QK_HD)
    att = np.zeros((T, N_HEADS, V_HD), dtype=np.float32)
    for h in range(N_HEADS):
        kvh = h // (N_HEADS // N_KV)
        for t in range(T):
            s = (kr[:t + 1, kvh] @ qr[t, h]) * scale
            s = s - s.max()
            e = np.exp(s)
            att[t, h] = (e / e.sum()) @ vh[:t + 1, kvh]
    dump("attn_pregate", att)          # [T,12,64]

    g = 1.0 / (1.0 + np.exp(-(x @ Wg)))
    gated = att.reshape(T, N_HEADS * V_HD) * g
    out = gated @ Wo
    dump("attn0_out", out)

    # ---- cross-check vs the real JAX module ----
    import jax.numpy as jnp
    from needle.model.architecture import (MultiHeadAttention, make_causal_mask,
                                           precompute_rope_freqs)
    mha = MultiHeadAttention(num_heads=N_HEADS, num_kv_heads=N_KV, d_model=D_MODEL,
                             num_layers=20, dtype=jnp.float32, flash=False,
                             qk_head_dim=QK_HD, v_head_dim=V_HD, qkv_conv_taps=TAPS)
    params = {"params": {
        "q_proj": {"kernel": jnp.asarray(Wq)}, "k_proj": {"kernel": jnp.asarray(Wk)},
        "v_proj": {"kernel": jnp.asarray(Wv)}, "out_proj": {"kernel": jnp.asarray(Wo)},
        "gate_proj": {"kernel": jnp.asarray(Wg)},
        "q_norm": {"scale": jnp.asarray(qn)}, "k_norm": {"scale": jnp.asarray(kn)},
        "q_taps": jnp.asarray(qt), "k_taps": jnp.asarray(kt), "v_taps": jnp.asarray(vt),
    }}
    jcos, jsin = precompute_rope_freqs(QK_HD, T, theta=ROPE_THETA)
    y = mha.apply(params, jnp.asarray(x)[None], mask=make_causal_mask(T),
                  rope=(jcos, jsin), quant=False)[0]
    y = np.asarray(y, dtype=np.float32)
    diff = np.abs(y - out).max()
    rel = diff / np.abs(y).max()
    print(f"numpy vs JAX module: max_abs = {diff:.3e}  rel = {rel:.3e}")
    assert rel < 1e-5, "numpy re-implementation does not match JAX module"

    # merge shapes into shapes.json
    sj = os.path.join(DATA, "shapes.json")
    all_shapes = {}
    if os.path.exists(sj):
        all_shapes = json.load(open(sj))
    all_shapes.update(shapes)
    with open(sj, "w") as fh:
        json.dump(all_shapes, fh, indent=1)
    print("wrote data/ goldens + shapes.json")


if __name__ == "__main__":
    main()
