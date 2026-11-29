#!/usr/bin/env python3
"""Needle 3 — N5/N6: full weight + trace export for the asm engine.

Dumps every weight the engine needs (stacked fp32 .f32) plus the golden
intermediates (trace) of the numpy reference forward on the golden prompt.
The numpy reference is validated end-to-end against oracle.npz (argmax +
greedy tokens match the bf16 JAX model).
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

shapes = {}


def dump(name, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.tofile(os.path.join(DATA, name + ".f32"))
    shapes[name] = list(arr.shape)
    print(f"  {name}: {arr.shape}")


def main():
    from numpy_ref import NumpyNeedle
    f = safe_open(CKPT, "numpy")
    g = lambda k: f.get_tensor(k).astype(np.float32)

    # ---- stacked weights ----
    L = "stack/layers/block/"
    A = L + "self_attn/"
    H = L + "hadamard_mlp/"
    S = "stack/"
    weights = {
        "embedding": "embedding/embedding",
        "final_scale": S + "final_norm/scale",
        "z0_scale": L + "ZCRMSNorm_0/scale",
        "post_attn_scale": L + "post_attn_norm/scale",
        "pre_hada_scale": L + "pre_hada_norm/scale",
        "attn_gate": L + "attn_gate",
        "wq_all": A + "q_proj/kernel", "wk_all": A + "k_proj/kernel",
        "wv_all": A + "v_proj/kernel", "wg_all": A + "gate_proj/kernel",
        "wo_all": A + "out_proj/kernel",
        "qn_all": A + "q_norm/scale", "kn_all": A + "k_norm/scale",
        "qt_all": A + "q_taps", "kt_all": A + "k_taps", "vt_all": A + "v_taps",
        "phi_pre": S + "mhc_phi_pre", "phi_post": S + "mhc_phi_post",
        "phi_res": S + "mhc_phi_res",
        "b_pre": S + "mhc_b_pre", "b_post": S + "mhc_b_post", "b_res": S + "mhc_b_res",
        "a_pre": S + "mhc_a_pre", "a_post": S + "mhc_a_post", "a_res": S + "mhc_a_res",
    }
    for k in ("w1a", "w1b", "w2a", "w2b", "w3a", "w3b",
              "d1", "d2", "d3", "d4", "b2", "cond_v", "cond_u"):
        weights[f"hada_{k}"] = H + k
    for name, key in weights.items():
        dump(name, g(key))
    for s in range(5):
        E = f"engrams_{s}/"
        dump(f"eng{s}_emb", g(E + "embedding"))
        dump(f"eng{s}_key", g(E + "key_proj/kernel"))
        dump(f"eng{s}_val", g(E + "value_proj/kernel"))
        dump(f"eng{s}_taps", g(E + "taps"))

    from needle.model.architecture import _hada_perms
    p1, p2 = (np.asarray(p, dtype=np.float32) for p in _hada_perms(1024, False))
    dump("perm1", p1)
    dump("perm2", p2)

    # ---- trace goldens ----
    oracle = np.load(os.path.join(HERE, "oracle.npz"))
    prompt_ids = oracle["prompt_ids"].astype(np.int64)
    ref = NumpyNeedle()
    trace = {}
    logits = ref.forward(prompt_ids, trace=trace)
    dump("trace_prompt_ids", prompt_ids)
    for k, v in trace.items():
        dump(f"trace_{k}", v)
    # sanity: trace logits argmax matches oracle
    assert int(np.argmax(logits[-1])) == int(np.argmax(oracle["first_logits"]))

    for k in ("probes", "gain", "query", "row_bias"):
        dump(f"conf_{k}", g(f"confidence_head/{k}"))
    dump("conf_proj", g("confidence_head/proj/kernel"))
    dump("conf_bias", g("confidence_head/proj/bias"))
    conf = ref.forward_confidence(prompt_ids)
    dump("trace_conf", np.array([conf], dtype=np.float32))
    print(f"  confidence golden: {conf:.6f}")

    sj = os.path.join(DATA, "shapes.json")
    all_shapes = json.load(open(sj)) if os.path.exists(sj) else {}
    all_shapes.update(shapes)
    with open(sj, "w") as fh:
        json.dump(all_shapes, fh, indent=1)
    print("wrote data/ weights + trace goldens")


if __name__ == "__main__":
    main()
