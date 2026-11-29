#!/usr/bin/env python3
"""Inkling-asm I1 — NVFP4 (ModelOpt) dequant, verified.

The MoE expert weights are NVFP4: E2M1 4-bit values packed two-per-uint8,
one E4M3 block scale per 16 consecutive values, and a per-tensor fp32 global
scale = amax / outer_scale_denominator (denominator = E4M3_MAX*E2M1_MAX = 448*6
= 2688). Dequant:  w = e2m1 * e4m3_block_scale * global_scale.

Reverse-engineered from the checkpoint (amax/denominator/block-scale values)
and cross-checked: the max representable value reconstructs the stored amax.

Usage: python3 reference/nvfp4.py   # self-test on a real expert tensor
"""
from __future__ import annotations
import json
import os
import struct
import sys
import numpy as np

MODEL_DIR = "/home/andrewh/models/hf/Inkling-2-Mini-Prime"

# E2M1 magnitudes for the 8 (exp,mantissa) codes; sign is the high bit.
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def e2m1_decode(nib: np.ndarray) -> np.ndarray:
    nib = nib.astype(np.int32)
    sign = np.where(nib & 0x8, -1.0, 1.0).astype(np.float32)
    return sign * _E2M1[nib & 0x7]


def e4m3_decode(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.uint8).astype(np.int32)
    s = np.where(b & 0x80, -1.0, 1.0).astype(np.float32)
    e = (b >> 3) & 0xF
    m = (b & 7).astype(np.float32)
    val = np.where(e == 0, (m / 8.0) * 2.0 ** -6, (1.0 + m / 8.0) * 2.0 ** (e - 7))
    val = np.where((e == 0xF) & ((b & 7) == 7), np.nan, val)   # e4m3 NaN
    return s * val


def unpack_fp4(packed: np.ndarray) -> np.ndarray:
    """uint8 [..., K/2] -> e2m1 float [..., K] (low nibble first, per NVFP4)."""
    lo = packed & 0xF
    hi = (packed >> 4) & 0xF
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.float32)
    out[..., 0::2] = e2m1_decode(lo)
    out[..., 1::2] = e2m1_decode(hi)
    return out


def dequant_nvfp4(packed_u8, block_scale_u8, amax, denom, block=16) -> np.ndarray:
    """packed_u8 [..., K/2], block_scale_u8 [..., K/16] -> fp32 [..., K]."""
    fp4 = unpack_fp4(packed_u8)                       # [..., K]
    scales = e4m3_decode(block_scale_u8)              # [..., K/16]
    scales = np.repeat(scales, block, axis=-1)        # [..., K]
    global_scale = (np.asarray(amax, np.float32) / np.asarray(denom, np.float32))
    while global_scale.ndim < fp4.ndim:
        global_scale = global_scale[..., None]
    return fp4 * scales * global_scale


class ST:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def load(self, name):
        v = self.hdr[name]
        o, e = v["data_offsets"]
        self.f.seek(self.base + o)
        raw = self.f.read(e - o)
        dt = {"F32": np.float32, "U8": np.uint8, "F8_E4M3": np.uint8,
              "BF16": np.uint16, "F16": np.float16}[v["dtype"]]
        return np.frombuffer(raw, dtype=dt).reshape(v["shape"]), v["dtype"]


def selftest():
    st = ST(os.path.join(MODEL_DIR, "model-00001-of-00001.safetensors"))
    p = "model.llm.layers.0.mlp.experts."
    w, _ = st.load(p + "w13_weight")            # [128,2304,1152] u8
    sc, _ = st.load(p + "w13_weight_scale")     # [128,2304,144] e4m3
    amax, _ = st.load(p + "w13_weight_amax")    # [128]
    denom, _ = st.load(p + "w13_weight_outer_scale_denominator")
    print(f"packed w13 {w.shape} u8 -> logical [{w.shape[0]},{w.shape[1]},{w.shape[2]*2}]")
    # dequant expert 0
    d = dequant_nvfp4(w[0], sc[0], amax[0], denom[0])   # [2304, 2304]
    print(f"dequant expert0 {d.shape}: finite={np.isfinite(d).all()} "
          f"min={d.min():.4f} max={d.max():.4f} std={d.std():.4f}")
    print(f"amax[0]={float(amax[0]):.5f}  max|dequant|={np.abs(d).max():.5f}  "
          f"(should be <= amax, ~equal at the peak block)")
    ok = (np.isfinite(d).all() and np.abs(d).max() <= float(amax[0]) * 1.001
          and np.abs(d).max() > float(amax[0]) * 0.5 and d.std() > 1e-4)
    print("NVFP4 dequant selftest:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
