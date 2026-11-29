#!/usr/bin/env python3
"""Inkling-asm I2 — byte-level BPE reference tokenizer + table extractor.

Implements the byte-level BPE (GPT-2 family) that Inkling-2-Mini-Prime uses,
matching the HF fast tokenizer (tokenizer.json). This is the reference the
bare-metal asm tokenizer must reproduce. Also extracts the vocab + ranked
merges into a compact table for the asm BPE.

Usage:
  python3 reference/tokenizer_ref.py verify      # check vs HF on test strings
  python3 reference/tokenizer_ref.py extract OUT # write bpe tables (json)
"""
from __future__ import annotations
import json
import os
import regex as re
import sys

MODEL_DIR = "/home/andrewh/models/hf/Inkling-2-Mini-Prime"

# GPT-2 byte -> unicode mapping (so every byte is a printable token char).
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

BYTE2UNI = bytes_to_unicode()
UNI2BYTE = {v: k for k, v in BYTE2UNI.items()}

# GPT-2-style pre-tokenization pattern (from tokenizer.json pre_tokenizer).
PAT = re.compile(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class BPETokenizer:
    def __init__(self, model_dir=MODEL_DIR):
        t = json.load(open(os.path.join(model_dir, "tokenizer.json")))
        m = t["model"]
        self.vocab = m["vocab"]                      # str -> id
        self.merges = [tuple(x) for x in m["merges"]]  # ranked pairs
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.cache = {}
        # added/special tokens (exact-match, highest priority)
        self.special = {a["content"]: a["id"] for a in t.get("added_tokens", [])}

    def _bpe(self, token: str) -> list[str]:
        if token in self.cache:
            return self.cache[token]
        word = list(token)
        if len(word) == 1:
            return word
        pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
        while True:
            bigram = min(pairs, key=lambda p: self.rank.get(p, 1e18))
            if bigram not in self.rank:
                break
            a, b = bigram
            new = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new.append(a + b)
                    i += 2
                else:
                    new.append(word[i])
                    i += 1
            word = new
            if len(word) == 1:
                break
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
        self.cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        ids = []
        # split out special tokens first (exact, left-to-right)
        for chunk in self._split_special(text):
            if chunk in self.special:
                ids.append(self.special[chunk])
                continue
            for word in re.findall(PAT, chunk):
                uni = "".join(BYTE2UNI[b] for b in word.encode("utf-8"))
                for sym in self._bpe(uni):
                    ids.append(self.vocab[sym])
        return ids

    def _split_special(self, text):
        if not self.special:
            return [text]
        pat = "(" + "|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True)) + ")"
        return [c for c in re.split(pat, text) if c != ""]

    def decode(self, ids: list[int]) -> str:
        inv = {v: k for k, v in self.vocab.items()}
        for a, i in self.special.items():
            inv[i] = a
        s = "".join(inv[i] for i in ids)
        return bytearray(UNI2BYTE[c] for c in s).decode("utf-8", errors="replace")


def verify():
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(MODEL_DIR)
    ref = BPETokenizer()
    tests = [
        "The capital of France is Paris.",
        "def fibonacci(n):\n    return n if n<=1 else fib(n-1)+fib(n-2)",
        "Hello, world! 123 4567 'tis a test. Don't stop.",
        "import numpy as np\nx = np.array([1,2,3])",
        "Café, naïve, 日本語, emoji 🚀 test",
        "   leading and trailing   ",
        "line1\nline2\n\nline3",
    ]
    ok = 0
    for s in tests:
        a = ref.encode(s)
        b = hf(s, add_special_tokens=False)["input_ids"]
        match = a == b
        ok += match
        print(f"[{'ok' if match else 'FAIL'}] {s[:40]!r}  ({len(a)} vs {len(b)} ids)")
        if not match:
            print("   ref:", a[:12])
            print("   hf :", b[:12])
    print(f"{ok}/{len(tests)} match HF")
    return ok == len(tests)


def extract(out_path):
    t = BPETokenizer()
    data = {
        "vocab": t.vocab,
        "merges": [list(p) for p in t.merges],
        "special": t.special,
        "byte2uni": {str(k): v for k, v in BYTE2UNI.items()},
    }
    with open(out_path, "w") as f:
        json.dump(data, f)
    print(f"wrote {len(t.vocab)} vocab, {len(t.merges)} merges, "
          f"{len(t.special)} special -> {out_path}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if cmd == "verify":
        sys.exit(0 if verify() else 1)
    elif cmd == "extract":
        extract(sys.argv[2] if len(sys.argv) > 2 else
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_tables.json"))
