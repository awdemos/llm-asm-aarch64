#!/usr/bin/env python3
"""Inkling-asm I0 — capture a golden reference from the running SGLang server.

Greedy (temperature 0) raw completions + per-token logprobs for a fixed set of
probe prompts. The bare-metal asm engine must reproduce these tokens and
logprobs (within numerical tolerance) to be considered correct. Captured
through the already-loaded server so we don't reload the 19.5 GB model.

Usage: python3 reference/capture_golden.py [out.json] [server_url]
"""
from __future__ import annotations
import json
import os
import sys
import urllib.request

SERVER = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "golden.json")

PROBES = [
    "The capital of France is",
    "1 2 3 4 5 6 7 8 9",
    "def fibonacci(n):",
    "The quick brown fox",
    "Once upon a time",
    "Q: What is 17 + 25?\nA:",
    "The three primary colors are",
    "import numpy as np\nx = np.",
]


def complete(prompt, max_tokens=24):
    body = json.dumps({
        "model": "inkling-2-mini-prime", "prompt": prompt,
        "max_tokens": max_tokens, "temperature": 0, "logprobs": 1,
    }).encode()
    req = urllib.request.Request(SERVER + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    c = d["choices"][0]
    lp = c.get("logprobs", {})
    return {
        "prompt": prompt,
        "text": c["text"],
        "tokens": lp.get("tokens", []),
        "token_logprobs": [round(x, 5) if x is not None else None
                           for x in lp.get("token_logprobs", [])],
        "finish_reason": c.get("finish_reason"),
    }


def main():
    ref = {"model": "inkling-2-mini-prime", "server": SERVER,
           "note": "greedy (temp=0) raw completions + per-token logprobs; "
                   "the asm engine must reproduce tokens + logprobs",
           "probes": []}
    for p in PROBES:
        try:
            r = complete(p)
            ref["probes"].append(r)
            print(f"[ok] {p!r:40} -> {r['text'][:40]!r} ({len(r['tokens'])} tok)")
        except Exception as e:
            print(f"[FAIL] {p!r}: {e}")
    with open(OUT, "w") as f:
        json.dump(ref, f, indent=2)
    print(f"\nwrote {len(ref['probes'])} reference probes -> {OUT}")


if __name__ == "__main__":
    main()
