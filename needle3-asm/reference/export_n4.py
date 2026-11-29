#!/usr/bin/env python3
"""Needle 3 — N4: Hadamard/Kronecker MLP weight + golden export (layer 0).

Dumps layer-0 HadamardMLP weights (fp32), the fixed permutations p1/p2
(RandomState 11/13 over n=1024, split_perms=False since ladder_widths is
empty), and golden intermediates. Input is the layer-0 attention output
(attn0_out) — any [T,768] input works for kernel verification.

Goldens cross-checked numpy vs the real JAX HadamardMLP module.
"""
import json
import os
import numpy as np
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CKPT = os.path.join(ROOT, "..", "checkpoints", "needle3.safetensors")
DATA = os.path.join(ROOT, "data")

D_MODEL, N = 768, 1024
shapes = {}


def dump(name, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.tofile(os.path.join(DATA, name + ".f32"))
    shapes[name] = list(arr.shape)
    print(f"  {name}: {arr.shape}")


def kron_apply(z, a, b):
    # z [T, n] -> reshape [T, ba, bb]; out = a @ z @ b^T per row; flatten
    T = z.shape[0]
    ba, bb = a.shape[0], b.shape[0]
    Z = z.reshape(T, ba, bb)
    out = np.einsum("tij,ik,jl->tkl", Z, a, b)
    return out.reshape(T, ba * bb)


def main():
    from needle.model.architecture import _hada_perms
    f = safe_open(CKPT, "numpy")
    P = "stack/layers/block/hadamard_mlp/"

    def w(name):
        return f.get_tensor(P + name)[0].astype(np.float32)

    for name in ("w1a", "w1b", "w2a", "w2b", "w3a", "w3b"):
        dump(name, w(name))
    for name in ("d1", "d2", "d3", "d4", "b2"):
        dump(name, w(name))
    dump("cond_v", w("cond_v"))
    dump("cond_u", w("cond_u"))

    p1, p2 = (np.asarray(p, dtype=np.int32) for p in _hada_perms(N, False))
    dump("perm1", p1.astype(np.float32))   # stored as f32 for uniform loading
    dump("perm2", p2.astype(np.float32))
    np.save(os.path.join(DATA, "perm1.npy"), p1)
    np.save(os.path.join(DATA, "perm2.npy"), p2)

    x = np.fromfile(os.path.join(DATA, "attn0_out.f32"), dtype=np.float32)
    T = x.size // D_MODEL
    x = x.reshape(T, D_MODEL)
    dump("mlp_x", x)

    # ---- numpy re-implementation ----
    cond = 1.0 + (lambda c: c / c.sum(-1, keepdims=True))(  # softmax
        np.exp((x @ w("cond_v")) - (x @ w("cond_v")).max(-1, keepdims=True))) @ w("cond_u")
    dump("mlp_cond", cond)

    z = np.pad(x, ((0, 0), (0, N - D_MODEL)))
    z = kron_apply(z * w("d1"), w("w1a"), w("w1b"))[:, p1]
    dump("mlp_z1", z)
    u = w("d2") * cond * z + w("b2")
    z = kron_apply(u / (1.0 + np.exp(-u)), w("w2a"), w("w2b"))[:, p2]  # silu
    dump("mlp_z2", z)
    z = kron_apply(z * w("d3"), w("w3a"), w("w3b"))
    out = (z * w("d4"))[:, :D_MODEL]
    dump("mlp0_out", out)

    # ---- cross-check vs the real JAX module ----
    import jax.numpy as jnp
    from needle.model.architecture import HadamardMLP
    mlp = HadamardMLP(d_model=D_MODEL, dtype=jnp.float32, split_perms=False)
    params = {"params": {
        **{f"w{s}{ab}": jnp.asarray(w(f"w{s}{ab}")) for s in (1, 2, 3) for ab in ("a", "b")},
        **{k: jnp.asarray(w(k)) for k in ("d1", "d2", "d3", "d4", "b2")},
        "cond_v": jnp.asarray(w("cond_v")), "cond_u": jnp.asarray(w("cond_u")),
    }}
    y = np.asarray(mlp.apply(params, jnp.asarray(x)[None])[0], dtype=np.float32)
    diff = np.abs(y - out).max()
    rel = diff / np.abs(y).max()
    print(f"numpy vs JAX module: max_abs = {diff:.3e}  rel = {rel:.3e}")
    assert rel < 1e-5, "numpy re-implementation does not match JAX module"

    sj = os.path.join(DATA, "shapes.json")
    all_shapes = json.load(open(sj)) if os.path.exists(sj) else {}
    all_shapes.update(shapes)
    with open(sj, "w") as fh:
        json.dump(all_shapes, fh, indent=1)
    print("wrote data/ goldens + shapes.json")


if __name__ == "__main__":
    main()
