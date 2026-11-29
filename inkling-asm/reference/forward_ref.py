#!/usr/bin/env python3
"""Inkling-asm I0b-alt — CPU reference forward pass (numpy, single sequence).

*** SUPERSEDED / WRONG ARCHITECTURE ***  This implements single-pass
`inkling2`, but the model is `inkling2_loop` — a recurrent architecture whose
core layers (6..17) run 3x with cross-pass message gates. This file is kept
for reference only; it does NOT reproduce the model (predicts the wrong token).
The authoritative oracle is the HF model — see reference/hf_intermediates.npz
(per-layer-pass hidden states) captured by reference/capture_intermediates.py.
A correct numpy reference must implement the loop (see ARCHITECTURE.md).

A from-scratch numpy implementation of the inkling2 text forward pass,
used to (a) validate our understanding against the golden server output and
(b) serve as the per-layer reference the bare-metal asm kernels are verified
against — all on CPU, no GPU/server contention.

Greedy, single sequence, no KV cache (full prefill). fp32 throughout for
stability (the reference; the engine may use bf16/Q8 with tolerance).

Usage: python3 reference/forward_ref.py "The capital of France is" [n_tokens]
"""
from __future__ import annotations
import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvfp4 import ST, dequant_nvfp4, e4m3_decode
from tokenizer_ref import BPETokenizer


def dequant_mxfp8(w_u8, scale_u8, block=32):
    """E4M3 weights [..., K] with E8M0 block scales [..., K/32] -> fp32."""
    w = e4m3_decode(w_u8)
    s = np.exp2(scale_u8.astype(np.float32) - 127.0)      # E8M0
    s = np.repeat(s, block, axis=-1)
    return w * s

MODEL_DIR = "/home/andrewh/models/hf/Inkling-2-Mini-Prime"
F32 = np.float32


def rms_norm(x, w, eps=1e-6):
    x = x.astype(F32)
    return (x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w).astype(F32)


def unweighted_rms(x, eps=1e-6):
    x = x.astype(F32)
    return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps))


def l2clip(x, thr):
    x = x.astype(F32)
    n = np.sqrt((x * x).sum(-1, keepdims=True))
    return x * np.minimum(thr / (n + 1e-6), 1.0)


def logscale(x, pos, alpha=0.1, floor=8192.0):
    # x [..., heads, dim]; pos [T]
    tau = 1.0 + alpha * np.log(np.maximum((pos + 1) / floor, 1.0))
    return x * tau[:, None, None]


def softcap(x, c):
    return np.tanh(x / c) * c


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def linear(x, w):
    # x [..., in], w [out, in] -> [..., out]
    return x.astype(F32) @ w.astype(F32).T


class Model:
    def __init__(self, model_dir=MODEL_DIR):
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        self.c = cfg.get("text_config", cfg)
        self.st = ST(os.path.join(model_dir, "model-00001-of-00001.safetensors"))
        self.tok = BPETokenizer(model_dir)
        self.H = self.c["hidden_size"]
        self.n_layers = self.c["num_hidden_layers"]
        self.nh = self.c["num_attention_heads"]
        self.nkv = self.c["num_key_value_heads"]
        self.hd = self.c["head_dim"]
        self.inter = self.c["intermediate_size"]
        self.local = set(self.c["local_layer_ids"])
        self.window = self.c["sliding_window_size"]
        self.rel_extent = self.c["rel_extent"]
        self.qk_thr = self.c["qk_l2_clip_threshold"]
        self.rel_thr = self.c["rel_l2_clip_threshold"]
        self.gate_cap = self.c["mlp_gate_softcap"]
        self.up_cap = self.c["mlp_up_softcap"]
        self.route_scale = self.c["route_scale"]
        self.eps = self.c["rms_norm_eps"]
        self._w = {}
        self._ec = {}   # persistent (layer, expert) -> (W13, W2)
        self._el = {}   # per-layer raw expert tensors

    def W(self, name):
        if name not in self._w:
            a, dt = self.st.load(name)
            if dt == "BF16":
                a = (a.astype(np.uint32) << 16).view(F32)
            self._w[name] = a.astype(F32)
        return self._w[name]

    def _layer_experts(self, layer):
        """Load a layer's full expert tensors (evict others to bound memory)."""
        if layer in self._el:
            return self._el[layer]
        self._el.clear()          # keep only the current layer (~0.5GB, not 12GB)
        p = f"model.llm.layers.{layer}.mlp.experts."
        d = {"w13": self.st.load(p + "w13_weight"),
             "s13": self.st.load(p + "w13_weight_scale")[0],
             "w2": self.st.load(p + "w2_weight"),
             "s2": self.st.load(p + "w2_weight_scale")[0]}
        if d["w13"][1] == "U8":   # NVFP4
            d["a13"] = self.st.load(p + "w13_weight_amax")[0]
            d["d13"] = self.st.load(p + "w13_weight_outer_scale_denominator")[0]
            d["a2"] = self.st.load(p + "w2_weight_amax")[0]
            d["d2"] = self.st.load(p + "w2_weight_outer_scale_denominator")[0]
        self._el[layer] = d
        return d

    def expert(self, layer, e):
        d = self._layer_experts(layer)
        if d["w13"][1] == "U8":   # NVFP4 (layers 0-19)
            W13 = dequant_nvfp4(d["w13"][0][e], d["s13"][e], d["a13"][e], d["d13"][0])
            W2 = dequant_nvfp4(d["w2"][0][e], d["s2"][e], d["a2"][e], d["d2"][0])
        else:                     # MXFP8 (layers 20-23)
            W13 = dequant_mxfp8(d["w13"][0][e], d["s13"][e])
            W2 = dequant_mxfp8(d["w2"][0][e], d["s2"][e])
        return W13, W2

    # ---- components ----
    def block_residual(self, block_states, partial, query):
        # query [nq,H] or [H]; block_states [T,Nb,H], partial [T,H]
        q = query.astype(F32)
        if q.ndim == 1:
            q = q[None]
        nq = q.shape[0]
        stacked = np.concatenate([block_states, partial[:, None, :]], axis=1)  # [T,Nb+1,H]
        stacked = unweighted_rms(stacked, self.eps)
        H = stacked.shape[-1]
        scale = H ** -0.5
        scores = np.einsum("qh,tkh->tqk", q, stacked) * scale
        attn = np.exp(scores - scores.max(-1, keepdims=True))
        attn /= attn.sum(-1, keepdims=True)
        out = np.einsum("tqk,tkh->tqh", attn, stacked)   # [T,nq,H]
        return [out[:, i, :] for i in range(nq)]

    def short_conv(self, x, w):
        # depthwise causal conv k=4, w [H,1,4]; out = (conv + x)/sqrt(5)
        T, H = x.shape
        k = w.shape[-1]
        xp = np.concatenate([np.zeros((k - 1, H), F32), x], axis=0)
        out = np.zeros_like(x)
        for t in range(T):
            win = xp[t:t + k]                    # [k, H], oldest..newest
            out[t] = (win * w[:, 0, :].T).sum(0)
        return (out + x) / math.sqrt(k + 1)

    def dyn_conv(self, x, dyn_in, layer, which, nheads):
        # taps = static_w[k,H] + proj(dyn_in) per head; out = (sum_lag win*tap + x)/sqrt(2k+1)
        pref = f"model.llm.layers.{layer}.attn."
        sw = self.W(pref + which + ".static_w")            # [k, hidden]
        pw = self.W(pref + which + ".weight_proj")         # [nheads*k, H_in]
        T, H = x.shape
        k = sw.shape[0]
        dyn = linear(dyn_in, pw).reshape(T, nheads, k)     # [T,nheads,k]
        sw_h = sw.T.reshape(nheads, -1, k)                 # [nheads, ch_per_head, k]
        ch = H // nheads
        xp = np.concatenate([np.zeros((k - 1, H), F32), x], axis=0)
        out = np.zeros_like(x)
        for t in range(T):
            # windows[lag] = token `lag` steps back (lag 0 = current), matching
            # the dynamic-conv tap convention (static_w[0] weights the current token)
            win = xp[t:t + k][::-1].reshape(k, nheads, ch)   # [k(lag),nheads,ch]
            tap = sw_h[None] + dyn[t][:, None, :]             # [nheads,ch,k]
            out[t] = (win.transpose(1, 2, 0) * tap).sum(-1).reshape(H)
        return (out + x) / math.sqrt(2 * k + 1)

    def rel_pos_bias(self, x, layer, pos, sliding):
        pref = f"model.llm.layers.{layer}.attn."
        T = x.shape[0]
        nh = self.nh
        lin = linear(x, self.W(pref + "rel_logits_proj.proj.weight") if False else self.W(pref + "wr_du.weight"))
        # wr_du: [nheads*d_rel, H] -> rel states [T,nheads,d_rel]
        d_rel = self.c["d_rel"]
        rs = lin.reshape(T, nh, d_rel)
        # norm: LogScaledL2Clip(scale[24,16], thr=rel_thr) then logscale
        scale = self.W(pref + "rel_l2_clip.scale")         # [nh, d_rel]
        rs = l2clip(rs * scale[None], self.rel_thr)
        if not sliding:                       # full attn: LogScaledL2Clip; sliding: no log-scale
            rs = logscale(rs, pos)
        proj = self.W(pref + "rel_logits_proj.proj")       # [d_rel, rel_extent]
        rel = np.einsum("thn,ne->the", rs, proj)           # [T,nh,rel_extent]
        # bias[q,h,k] = rel[q,h, clamp(q-k,0,ext-1)], zero if dist<0 or >=ext
        q_idx = np.arange(T)[:, None]
        k_idx = np.arange(T)[None, :]
        dist = q_idx - k_idx                                # [T,T]
        clampd = np.clip(dist, 0, self.rel_extent - 1)
        bias = np.zeros((T, nh, T), F32)
        for qi in range(T):
            bias[qi] = rel[qi][:, clampd[qi]]              # [nh, T]
        mask = (dist < 0) | (dist >= self.rel_extent)      # [T,T]
        bias = np.where(mask[:, None, :], 0.0, bias)       # broadcast over heads
        return bias

    def attention(self, layer, q_in, k_in, v_in, x_for_bias, pos, sliding):
        pref = f"model.llm.layers.{layer}.attn."
        T = q_in.shape[0]
        nh, nkv, hd = self.nh, self.nkv, self.hd
        # Q: linear -> [T,nh,hd] -> LogScaledL2Clip(scale[24,128],qk_thr) -> logscale
        q = linear(q_in, self.W(pref + "wq_du.weight")).reshape(T, nh, hd)
        qs = self.W(pref + "q_l2_clip.scale")
        q = l2clip(q * qs[None], self.qk_thr)
        if not sliding:                       # full attn Q gets log-scale; sliding Q does not
            q = logscale(q, pos)
        # K: linear -> conv -> L2Clip ; V: linear -> conv -> unweighted rms
        # sliding layers use a static depthwise conv; full layers a dynamic one.
        def kv_conv(which, lin_out, dyn_in):
            if f"model.llm.layers.{layer}.attn.{which}.weight" in self.st.hdr:
                return self.short_conv(lin_out, self.W(f"model.llm.layers.{layer}.attn.{which}.weight"))
            return self.dyn_conv(lin_out, dyn_in, layer, which, nkv)
        k = linear(k_in, self.W(pref + "wk_dv.weight"))
        k = kv_conv("k_sconv", k, k_in)
        k = l2clip(k.reshape(T, nkv, hd), self.qk_thr)
        v = linear(v_in, self.W(pref + "wv_dv.weight"))
        v = kv_conv("v_sconv", v, v_in)
        v = unweighted_rms(v.reshape(T, nkv, hd), self.eps)
        # GQA expand
        rep = nh // nkv
        kk = np.repeat(k, rep, axis=1)   # [T,nh,hd]
        vv = np.repeat(v, rep, axis=1)
        scale = hd ** -0.5
        scores = np.einsum("qhd,khd->hqk", q, kk) * scale   # [nh,T,T]
        bias = self.rel_pos_bias(x_for_bias, layer, pos, sliding)  # [T,nh,T]
        scores = scores + bias.transpose(1, 0, 2)
        if sliding:
            qi = np.arange(T)[:, None]; ki = np.arange(T)[None, :]
            smask = (qi - ki) >= self.window
            scores = np.where(smask[None], -1e30, scores)
        causal = np.arange(T)[:, None] < np.arange(T)[None, :]
        scores = np.where(causal[None], -1e30, scores)
        # sinks: one extra logit per (head,query), zero value
        sinks = linear(x_for_bias, self.W(pref + "attn_sink_proj.weight"))  # [T,nh]
        comb = np.concatenate([scores, sinks.T[:, :, None]], axis=-1)  # [nh,T,T+1]
        comb = np.exp(comb - comb.max(-1, keepdims=True))
        comb /= comb.sum(-1, keepdims=True)
        attn = comb[..., :-1]
        out = np.einsum("hqk,khd->qhd", attn, vv).reshape(T, nh * hd)
        # gated output: attn *= sigmoid(gate_proj(x)) -> linear
        gate = sigmoid(linear(x_for_bias, self.W(pref + "gate_attn.weight")))
        out = out * gate
        out = linear(out, self.W(pref + "wo_ud.weight"))
        return out

    def moe(self, x, layer):
        pref = f"model.llm.layers.{layer}.mlp."
        T = x.shape[0]
        logits = linear(x, self.W(pref + "gate.weight"))          # [T,128]
        scores = sigmoid(logits)
        bias = self.W(pref + "gate.bias")
        idx = np.argsort(-(scores + bias[None]), axis=-1)[:, :8]  # [T,8]
        out = np.zeros_like(x)
        cache = {}   # per-layer expert cache (bounded memory)
        for t in range(T):
            sel = idx[t]
            w = scores[t, sel]
            w = w / (w.sum() + 1e-20) * self.route_scale
            acc = np.zeros(self.H, F32)
            for wi, e in zip(w, sel):
                e = int(e)
                if e not in cache:
                    cache[e] = self.expert(layer, e)
                W13, W2 = cache[e]
                gu = W13 @ x[t]
                gate, up = gu[:self.inter], gu[self.inter:]
                h = softcap(gate, self.gate_cap) * sigmoid(gate) * softcap(up, self.up_cap)
                acc += wi * (W2 @ h)
            out[t] = acc
        return out

    def layer(self, x, block_states, layer, pos):
        pref = f"model.llm.layers.{layer}."
        sliding = layer in self.local
        is_boundary = (layer % self.c["n_layers_per_attn_res_block"] == 0)
        block_residual = x
        if layer == 0:
            q_in = k_in = v_in = x
        else:
            aq = self.W(f"model.llm.attn_res.attn_queries.{layer - 1}")  # layers 1..23
            outs = self.block_residual(block_states, x, aq)
            if len(outs) == 3:
                q_in, k_in, v_in = outs
            else:
                q_in = k_in = v_in = outs[0]
        if sliding:
            qn = kn = vn = rms_norm(q_in, self.W(pref + "attn_norm.weight"), self.eps)
        else:
            qn = rms_norm(q_in, self.W(pref + "q_input_norm.weight"), self.eps)
            kn = rms_norm(k_in, self.W(pref + "k_input_norm.weight"), self.eps)
            vn = rms_norm(v_in, self.W(pref + "v_input_norm.weight"), self.eps)
        # sinks / output gate / rel-pos bias all use the normed q-input (qn)
        attn = self.attention(layer, qn, kn, vn, qn, pos, sliding)
        attn = self.short_conv(attn, self.W(pref + "attn_sconv.weight"))
        hidden = attn.astype(F32)
        if is_boundary:
            block_states = np.concatenate([block_states, block_residual[:, None, :]], axis=1)
            residual = hidden
        else:
            residual = block_residual + hidden
        mq = self.W(f"model.llm.attn_res.mlp_queries.{layer}")
        mlp_in = self.block_residual(block_states, residual, mq)[0]
        mlp_in = rms_norm(mlp_in, self.W(pref + "mlp_norm.weight"), self.eps)
        moe = self.moe(mlp_in, layer)
        moe = self.short_conv(moe, self.W(pref + "mlp_sconv.weight"))
        return residual + moe, block_states

    def forward(self, ids):
        pos = np.arange(len(ids))
        x = self.W("model.llm.embed.weight")[ids]               # [T,H]
        x = rms_norm(x, self.W("model.llm.embed_norm.weight"), self.eps)
        block_states = np.zeros((len(ids), 0, self.H), F32)
        for l in range(self.n_layers):
            x, block_states = self.layer(x, block_states, l, pos)
        # final_input block residual (1 query) + final norm
        q = self.W("model.llm.attn_res.output_query")
        if q.ndim == 1:
            q = q[None]
        stacked = np.concatenate([block_states, x[:, None, :]], axis=1)
        stacked = unweighted_rms(stacked, self.eps)
        scale = self.H ** -0.5
        scores = np.einsum("qh,tkh->tqk", q, stacked) * scale
        attn = np.exp(scores - scores.max(-1, keepdims=True)); attn /= attn.sum(-1, keepdims=True)
        x = np.einsum("tqk,tkh->tqh", attn, stacked)[:, 0, :]
        x = rms_norm(x, self.W("model.llm.norm.weight"), self.eps)
        logits = linear(x, self.W("model.llm.unembed.weight"))
        logits = softcap(logits, self.c["final_logit_softcapping"])
        return logits


def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    m = Model()
    ids = m.tok.encode(prompt)
    print("prompt ids:", ids)
    for _ in range(n):
        logits = m.forward(ids)
        nxt = int(np.argmax(logits[-1]))
        ids.append(nxt)
        print(f"  +{nxt} {m.tok.decode([nxt])!r}  (logit {logits[-1][nxt]:.3f})")
    print("generated:", repr(m.tok.decode(ids)))


if __name__ == "__main__":
    main()
