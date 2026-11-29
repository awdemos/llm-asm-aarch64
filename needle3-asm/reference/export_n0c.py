#!/usr/bin/env python3
"""Needle 3 — N0c: kernel-level oracle + weight export.

Exports the weights the first kernels need (flat fp32 binaries) and captures
the golden intermediates (embedding output, first ZCRMSNorm output) so the asm
kernels can be verified in isolation.

Layout: data/<name>.f32 (row-major fp32) + data/shapes.json.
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

shapes = {}


def dump(name, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.tofile(os.path.join(DATA, name + ".f32"))
    shapes[name] = list(arr.shape)
    print(f"  {name}: {arr.shape}")


def zcrms(x, scale):
    rms = np.sqrt((x.astype(np.float32) ** 2).mean(-1, keepdims=True) + EPS)
    return (1.0 + scale) * x / rms


def main():
    os.makedirs(DATA, exist_ok=True)
    f = safe_open(CKPT, "numpy")

    oracle = np.load(os.path.join(HERE, "oracle.npz"))
    prompt_ids = oracle["prompt_ids"].astype(np.int64)
    dump("prompt_ids", prompt_ids.astype(np.int32))

    emb = f.get_tensor("embedding/embedding").astype(np.float32)   # [8192,768]
    dump("embedding", emb)
    scale0 = f.get_tensor("stack/layers/block/ZCRMSNorm_0/scale")[0].astype(np.float32)  # [768]
    dump("zcrms0_scale", scale0)

    # golden intermediates for the golden prompt
    embed_scale = math.sqrt(768)
    x0 = emb[prompt_ids] * embed_scale                             # [T,768]
    dump("embed_out", x0)
    x1 = zcrms(x0, scale0)                                          # first ZCRMSNorm
    dump("zcrms0_out", x1)

    with open(os.path.join(DATA, "shapes.json"), "w") as fh:
        json.dump(shapes, fh, indent=1)
    print("wrote data/ + shapes.json")


if __name__ == "__main__":
    main()
