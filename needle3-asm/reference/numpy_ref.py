#!/usr/bin/env python3
"""Needle 3 — full forward pass in numpy (fp32).

Validated end-to-end against reference/oracle.npz (JAX bf16 model):
first-step logits argmax + greedy generation tokens must match.

Every intermediate of this reference is a trustworthy golden for the asm
kernels (export scripts dump slices of it).
"""
import json
import math
import os
import numpy as np
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CKPT = os.path.join(ROOT, "..", "checkpoints", "needle3.safetensors")

EPS = 1e-6
D_MODEL, N_HEADS, N_KV = 768, 12, 2
QK_HD, V_HD, TAPS = 48, 64, 3
N_LAYERS, LANES = 20, 4
VOCAB, N_PAD = 8192, 1024
ROPE_THETA = 100000.0
GLOBAL_LAYERS = (4, 9, 14, 19)
ENGRAM_LAYERS = (3, 7, 11, 15, 19)
ENGRAM_ORDERS = (2, 3)
ENGRAM_HEADS = 3
ENGRAM_SUB = 128
ENGRAM_SLOTS = 18432
ENGRAM_TAPS = 4
_ENGRAM_SEED = 0x9E3779B9
_ENGRAM_PRIME = 0x01000193


def zcrms(x, scale):
    rms = np.sqrt((x.astype(np.float32) ** 2).mean(-1, keepdims=True) + EPS)
    return (1.0 + scale) * x / rms


def rms_unit(x):
    xf = x.astype(np.float32)
    return xf / np.sqrt((xf ** 2).mean(-1, keepdims=True) + EPS)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def rope_tables(T):
    freqs = 1.0 / (ROPE_THETA ** (np.arange(0, QK_HD, 2, dtype=np.float32) / QK_HD))
    ang = np.outer(np.arange(T, dtype=np.float32), freqs)
    return np.cos(ang), np.sin(ang)


def apply_rope(x, cos, sin):
    # x [T,H,48]
    half = x.shape[-1] // 2
    c, s = cos[:, None, :], sin[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def conv_taps(z, taps):
    out = taps[0][None, :] * z
    out[1:] += taps[1][None, :] * z[:-1]
    out[2:] += taps[2][None, :] * z[:-2]
    return out


def kron_apply(z, a, b):
    T = z.shape[0]
    ba, bb = a.shape[0], b.shape[0]
    out = np.einsum("tij,ik,jl->tkl", z.reshape(T, ba, bb), a, b)
    return out.reshape(T, ba * bb)


def sinkhorn(logits, iters=20):
    log_K = logits
    for _ in range(iters):
        log_K = log_K - logsumexp(log_K, axis=-1, keepdims=True)
        log_K = log_K - logsumexp(log_K, axis=-2, keepdims=True)
    return np.exp(log_K)


def logsumexp(x, axis, keepdims):
    m = x.max(axis=axis, keepdims=True)
    return m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))


class NumpyNeedle:
    def __init__(self, ckpt=CKPT):
        f = safe_open(ckpt, "numpy")
        self.f = f
        g = lambda k: f.get_tensor(k).astype(np.float32)
        self.emb = g("embedding/embedding")                       # [V,768]
        self.final_scale = g("stack/final_norm/scale")            # [768]
        L = "stack/layers/block/"
        self.z0 = g(L + "ZCRMSNorm_0/scale")                      # [20,768]
        self.post_attn = g(L + "post_attn_norm/scale")
        self.pre_hada = g(L + "pre_hada_norm/scale")
        self.attn_gate = g(L + "attn_gate")                       # [20]
        A = L + "self_attn/"
        self.wq, self.wk, self.wv = g(A + "q_proj/kernel"), g(A + "k_proj/kernel"), g(A + "v_proj/kernel")
        self.wg, self.wo = g(A + "gate_proj/kernel"), g(A + "out_proj/kernel")
        self.qn, self.kn = g(A + "q_norm/scale"), g(A + "k_norm/scale")
        self.qt, self.kt, self.vt = g(A + "q_taps"), g(A + "k_taps"), g(A + "v_taps")
        H = L + "hadamard_mlp/"
        self.hada = {k: g(H + k) for k in
                     ("w1a", "w1b", "w2a", "w2b", "w3a", "w3b",
                      "d1", "d2", "d3", "d4", "b2", "cond_v", "cond_u")}
        from needle.model.architecture import _hada_perms
        self.p1, self.p2 = (np.asarray(p) for p in _hada_perms(N_PAD, False))
        S = "stack/"
        self.phi_pre, self.phi_post, self.phi_res = (g(S + f"mhc_phi_{k}") for k in ("pre", "post", "res"))
        self.b_pre, self.b_post, self.b_res = (g(S + f"mhc_b_{k}") for k in ("pre", "post", "res"))
        self.a_pre, self.a_post, self.a_res = (g(S + f"mhc_a_{k}") for k in ("pre", "post", "res"))
        self.engrams = []
        for s in range(len(ENGRAM_LAYERS)):
            E = f"engrams_{s}/"
            self.engrams.append({
                "emb": g(E + "embedding"),          # [6,18432,128]
                "key": g(E + "key_proj/kernel"),    # [768,768]
                "val": g(E + "value_proj/kernel"),
                "taps": g(E + "taps"),              # [4,768]
            })

    # ---- engram ----
    def engram_indices(self, tokens):
        # tokens [T] int64 -> [T, 6] int32
        u = tokens.astype(np.uint32)[None, :]                     # [1,T]
        idx = []
        for oi, order in enumerate(ENGRAM_ORDERS):
            for h in range(ENGRAM_HEADS):
                seed = (_ENGRAM_SEED * (oi * ENGRAM_HEADS + h + 1)) & 0xFFFFFFFF
                acc = np.full_like(u, np.uint32(seed))
                for j in range(order):
                    sh = np.zeros_like(u)
                    if j:
                        sh[:, j:] = u[:, :-j]
                    else:
                        sh = u.copy()
                    acc = (acc ^ sh) * np.uint32(_ENGRAM_PRIME)
                acc = acc ^ (acc >> np.uint32(15))
                idx.append((acc % np.uint32(ENGRAM_SLOTS)).astype(np.int32))
        return np.stack(idx, axis=-1)[0]                          # [T,6]

    def engram_kv(self, tokens):
        T = tokens.shape[0]
        indices = self.engram_indices(tokens)                     # [T,6]
        # ngram_ok [T,6]: 0 for t < order-1
        ngram_ok = np.ones((T, 6), np.float32)
        for oi, order in enumerate(ENGRAM_ORDERS):
            for h in range(ENGRAM_HEADS):
                ngram_ok[:order - 1, oi * ENGRAM_HEADS + h] = 0.0
        # tap_ok [4,T]: tap j zero for t < j*3
        tap_ok = np.ones((ENGRAM_TAPS, T), np.float32)
        for j in range(ENGRAM_TAPS):
            tap_ok[j, :j * max(ENGRAM_ORDERS)] = 0.0
        ks, vs = [], []
        for e in self.engrams:
            fetched = e["emb"][np.arange(6)[None, :], indices]    # [T,6,128]
            fetched = fetched * ngram_ok[:, :, None]
            ef = fetched.reshape(T, -1)                           # [T,768]
            k = ef @ e["key"]
            v = ef @ e["val"]
            v = sum(e["taps"][j][None, :] * np.vstack(
                [np.zeros((j * 3, 768), np.float32), v[:T - j * 3]]) * tap_ok[j][:, None]
                for j in range(ENGRAM_TAPS))
            ks.append(k)
            vs.append(v)
        return np.stack(ks), np.stack(vs)                         # [5,T,768] each

    # ---- attention ----
    def attention(self, x, li, cos, sin):
        T = x.shape[0]
        q = conv_taps(x @ self.wq[li], self.qt[li])
        k = conv_taps(x @ self.wk[li], self.kt[li])
        v = conv_taps(x @ self.wv[li], self.vt[li])
        qh = apply_rope(zcrms(q.reshape(T, N_HEADS, QK_HD), self.qn[li]), cos, sin)
        kh = apply_rope(zcrms(k.reshape(T, N_KV, QK_HD), self.kn[li]), cos, sin)
        vh = v.reshape(T, N_KV, V_HD)
        scale = 1.0 / math.sqrt(QK_HD)
        tt = np.arange(T)
        causal = tt[:, None] >= tt[None, :]
        att = np.zeros((T, N_HEADS, V_HD), np.float32)
        for h in range(N_HEADS):
            kvh = h // (N_HEADS // N_KV)
            s = (qh[:, h] @ kh[:, kvh].T) * scale
            s = np.where(causal, s, -np.inf)
            s = s - s.max(-1, keepdims=True)
            e = np.exp(s)
            att[:, h] = (e / e.sum(-1, keepdims=True)) @ vh[:, kvh]
        g = sigmoid(x @ self.wg[li])
        return att.reshape(T, -1) * g @ self.wo[li]

    # ---- hadamard mlp ----
    def hadamard(self, x, li):
        hd = {k: v[li] for k, v in self.hada.items()}
        c = x @ hd["cond_v"]
        c = np.exp(c - c.max(-1, keepdims=True))
        cond = 1.0 + (c / c.sum(-1, keepdims=True)) @ hd["cond_u"]
        z = np.pad(x, ((0, 0), (0, N_PAD - D_MODEL)))
        z = kron_apply(z * hd["d1"], hd["w1a"], hd["w1b"])[:, self.p1]
        u = hd["d2"] * cond * z + hd["b2"]
        z = kron_apply(u * sigmoid(u), hd["w2a"], hd["w2b"])[:, self.p2]
        z = kron_apply(z * hd["d3"], hd["w3a"], hd["w3b"])
        return (z * hd["d4"])[:, :D_MODEL]

    # ---- block ----
    def block(self, u, li, cos, sin, engram_kv=None, site=None):
        x = u
        if engram_kv is not None and site is not None:
            ek, ev = engram_kv[0][site], engram_kv[1][site]
            alpha = sigmoid((rms_unit(x) * rms_unit(ek)).sum(-1) / math.sqrt(D_MODEL))
            x = x + alpha[:, None] * ev
        skip = x
        a = self.attention(zcrms(x, self.z0[li]), li, cos, sin)
        x = skip + sigmoid(self.attn_gate[li]) * zcrms(a, self.post_attn[li])
        skip = x
        x = skip + self.hadamard(zcrms(x, self.pre_hada[li]), li)
        return x

    # ---- full forward ----
    def forward(self, tokens, collect=False, trace=None):
        T = tokens.shape[0]
        x0 = self.emb[tokens] * math.sqrt(D_MODEL)
        cos, sin = rope_tables(T)
        ekv = self.engram_kv(tokens)
        stream = np.broadcast_to(x0[:, None, :], (T, LANES, D_MODEL)).copy()
        if trace is not None:
            trace["x0"] = x0
            trace["stream_init"] = stream
            trace["ek"], trace["ev"] = ekv[0][0], ekv[1][0]
            trace["engram_idx"] = self.engram_indices(tokens)
        lane = np.eye(LANES, dtype=np.float32)
        hiddens = [x0]
        for li in range(N_LAYERS):
            ln = lane[li % LANES]
            pre_off = 8 * ln - 4
            post_off = -4 * (1 - ln)
            site = ENGRAM_LAYERS.index(li) if li in ENGRAM_LAYERS else None
            nx = rms_unit(stream.reshape(T, LANES * D_MODEL))      # [T,3072]
            hpre = sigmoid(self.a_pre[li] * (nx @ self.phi_pre[li]) + self.b_pre[li] + pre_off)
            u = np.einsum("tn,tnc->tc", hpre, stream)
            bout = self.block(u, li, cos, sin, engram_kv=ekv, site=site)
            y = bout - u
            hpost = 2 * sigmoid(self.a_post[li] * (nx @ self.phi_post[li]) + self.b_post[li] + post_off)
            res = (nx @ self.phi_res[li]).reshape(T, LANES, LANES)
            hres = sinkhorn(self.a_res[li] * res + self.b_res[li])
            stream = np.einsum("tij,tjc->tic", hres, stream) + hpost[:, :, None] * y[:, None, :]
            if trace is not None:
                trace[f"stream_{li}"] = stream.copy()
            if trace is not None and li == 0:
                trace["l0_nx"], trace["l0_hpre"], trace["l0_u"] = nx, hpre, u
                trace["l0_block_out"], trace["l0_hpost"], trace["l0_hres"] = bout, hpost, hres
                trace["l0_stream"] = stream
            if collect:
                hiddens.append(stream.mean(axis=1))
        x = stream.mean(axis=1)
        if trace is not None:
            trace["x_mean"] = x
        x = zcrms(x, self.final_scale)
        logits = x @ self.emb.T
        if trace is not None:
            trace["x_final"] = x
            trace["logits"] = logits
        if collect:
            return logits, hiddens, stream
        return logits


    # ---- confidence head ----
    def forward_confidence(self, tokens):
        _, hiddens, _ = self.forward(tokens, collect=True)
        cells = np.stack(hiddens, axis=1)                      # [T,21,768]
        g = lambda k: self.f.get_tensor("confidence_head/" + k).astype(np.float32)
        probes, gain, query, row_bias = g("probes"), g("gain"), g("query"), g("row_bias")
        proj, bias = g("proj/kernel"), g("proj/bias")
        scores = np.einsum("tld,lkd->lkt", cells, probes) / math.sqrt(D_MODEL)
        s = scores - scores.max(-1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(-1, keepdims=True)
        r = np.einsum("lkt,tld->lkd", p, cells)
        r = rms_unit(r) * gain[:, :, None]
        u = np.einsum("lkd,qd->qlk", r, query) / math.sqrt(D_MODEL) + row_bias
        w = u.reshape(4, -1)
        w = np.exp(w - w.max(-1, keepdims=True))
        w = w / w.sum(-1, keepdims=True)
        out = np.einsum("qm,md->qd", w, r.reshape(-1, D_MODEL)).reshape(-1)
        return float(out @ proj[:, 0] + bias[0])


def main():
    ref = NumpyNeedle()
    oracle = np.load(os.path.join(HERE, "oracle.npz"))
    prompt_ids = oracle["prompt_ids"].astype(np.int64)
    logits = ref.forward(prompt_ids)
    ref_logits = oracle["first_logits"]
    last = logits[-1]
    d = np.abs(last - ref_logits)
    print("first-step logits: max_abs", d.max(),
          "argmax ref/numpy:", int(np.argmax(ref_logits)), int(np.argmax(last)))
    # greedy decode
    gen = []
    ids = list(prompt_ids)
    for _ in range(20):
        lg = ref.forward(np.asarray(ids, dtype=np.int64))
        nxt = int(np.argmax(lg[-1]))
        gen.append(nxt)
        ids.append(nxt)
        if nxt == 1:
            break
    print("numpy gen:", gen)
    print("oracle gen:", oracle["gen_ids"].tolist())


if __name__ == "__main__":
    main()
