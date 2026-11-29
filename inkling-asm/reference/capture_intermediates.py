#!/usr/bin/env python3
"""Capture per-layer hidden states from the HF Inkling model (golden prompt).

Loads the model via transformers (dequants NVFP4/MXFP8 on the GPU), runs the
golden prompt, and saves the per-layer hidden states + final logits so the
numpy reference (forward_ref.py) can be compared layer-by-layer to localize
where it diverges.
"""
import json
import os
import sys
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_DIR = "/home/andrewh/models/hf/Inkling-2-Mini-Prime"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_intermediates.npz")
PROMPT = "The capital of France is"


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map="cuda").eval()
    ids = tok(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
    print("ids:", ids.tolist())
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    hs = out.hidden_states   # tuple: embed, layer0..layer23 -> each [1, T, H]
    arr = np.stack([h[0, -1].float().cpu().numpy() for h in hs])  # [25, H] last token
    logits = out.logits[0, -1].float().cpu().numpy()             # [vocab]
    nxt = int(logits.argmax())
    print("HF next token:", nxt, repr(tok.decode([nxt])), "logit", float(logits[nxt]))
    np.savez(OUT, hidden=arr, logits=logits, ids=ids[0].cpu().numpy())
    print("saved", arr.shape, "->", OUT)


if __name__ == "__main__":
    main()
