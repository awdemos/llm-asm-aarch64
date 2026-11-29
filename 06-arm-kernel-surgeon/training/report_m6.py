#!/usr/bin/env python3
"""ARM Kernel Surgeon — M6 held-out pass@1 report.

Greedy pass@1 on the family-disjoint test split, scored by the L1/L2 verifier,
broken down per family and per action, for one or more models (e.g. the base
Qwen3-0.6B vs the SFT/GRPO surgeon). Emits a markdown table.

  ~/venvs/rse/bin/python training/report_m6.py BASE_DIR TRAINED_DIR
"""
from __future__ import annotations
import json
import os
import sys
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "dataset"))
sys.path.insert(0, os.path.join(ROOT, "verifier"))
from scenarios_arm64 import Scenario
from verifier_arm64 import verify_one


def eval_model(model_dir, rows):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    per_fam = defaultdict(lambda: [0, 0])
    per_act = defaultdict(lambda: [0, 0])
    total = [0, 0]
    for r in rows:
        sc = Scenario(**r)
        pt = tok.apply_chat_template([{"role": "user", "content": sc.render_prompt()}],
                                     add_generation_prompt=True, tokenize=False)
        ids = tok(pt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=80, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        ok = 1 if verify_one(sc, gen).reward == 1.0 else 0
        per_fam[sc.family_id][0] += ok
        per_fam[sc.family_id][1] += 1
        per_act[sc.expected_action][0] += ok
        per_act[sc.expected_action][1] += 1
        total[0] += ok
        total[1] += 1
    del model
    torch.cuda.empty_cache()
    return per_fam, per_act, total


def main():
    dirs = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not dirs:
        dirs = [os.path.join(ROOT, "runs", "sft_out", "merged")]
    labels = [os.path.basename(os.path.dirname(d.rstrip("/"))) or os.path.basename(d.rstrip("/"))
              for d in dirs]
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "runs", "corpus_arm64.jsonl"))
            if json.loads(l)["split"] == "test"]

    results = [eval_model(d, rows) for d in dirs]

    print(f"\n## Held-out pass@1 (test split, n={len(rows)}, greedy)\n")
    # per-action table
    actions = sorted({a for _, pa, _ in results for a in pa})
    print("| action | " + " | ".join(labels) + " |")
    print("|" + "---|" * (len(labels) + 1))
    for a in actions:
        cells = []
        for _, pa, _ in results:
            ok, n = pa.get(a, [0, 0])
            cells.append(f"{ok}/{n} ({100*ok/n:.0f}%)" if n else "-")
        print(f"| {a} | " + " | ".join(cells) + " |")
    cells = [f"{t[0]}/{t[1]} ({100*t[0]/t[1]:.1f}%)" for _, _, t in results]
    print("| **overall** | " + " | ".join(cells) + " |")

    # per-family table
    fams = sorted({f for pf, _, _ in results for f in pf})
    print("\n| family | " + " | ".join(labels) + " |")
    print("|" + "---|" * (len(labels) + 1))
    for f in fams:
        cells = []
        for pf, _, _ in results:
            ok, n = pf.get(f, [0, 0])
            cells.append(f"{ok}/{n}" if n else "-")
        print(f"| {f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
