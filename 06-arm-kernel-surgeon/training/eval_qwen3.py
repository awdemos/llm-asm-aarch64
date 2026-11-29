#!/usr/bin/env python3
"""ARM Kernel Surgeon — evaluate a trained surgeon model on the arm64 corpus.

Generates a 3-line decision for each val/test scenario (greedy) and scores it
with the L1/L2 verifier (and L3 for patchable scenarios when --l3 is given).
Reports the pass rate (reward == 1.0: legal action that matches the label, with
a safe patch). Target (M5 exit): >=90% on L1/L2.

  ~/venvs/rse/bin/python training/eval_qwen3.py [model_dir] [--l3] [--split test]
"""
from __future__ import annotations
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "dataset"))
sys.path.insert(0, os.path.join(ROOT, "verifier"))
from scenarios_arm64 import Scenario
from verifier_arm64 import verify_one


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") \
        else os.path.join(ROOT, "runs", "sft_out", "merged")
    use_l3 = "--l3" in sys.argv
    split = "test"
    if "--split" in sys.argv:
        split = sys.argv[sys.argv.index("--split") + 1]

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16).cuda().eval()

    corpus = os.path.join(ROOT, "runs", "corpus_arm64.jsonl")
    rows = [json.loads(l) for l in open(corpus) if json.loads(l)["split"] == split]
    print(f"evaluating {len(rows)} {split} scenarios with {model_dir}")

    l3 = None
    if use_l3:
        from l3_verifier import run_l3

    n = len(rows)
    n_pass = n_l1rej = n_l2 = n_l3pass = n_l3total = 0
    for r in rows:
        sc = Scenario(**r)
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": sc.render_prompt()}],
            add_generation_prompt=True, tokenize=False)
        ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=80, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        res = verify_one(sc, gen)
        if res.tier == "L1_REJECT":
            n_l1rej += 1
        elif res.tier == "L2_POLICY":
            n_l2 += 1
        if res.reward == 1.0:
            n_pass += 1
        if use_l3 and res.reward == 1.0 and sc.kvm_mode == "exec":
            stub = bytes.fromhex(sc.stub_hex)
            pw = int.from_bytes(bytes.fromhex(res.patch_disasm and
                                 sc.ref_patch_hex.replace(" ", "") or "d503201f"), "little")
            # use the model's actual patch bytes
            import re
            toks = re.findall(r"([0-9a-f]{2})", gen.split("PATCH:")[-1])[:4] if "PATCH:" in gen else []
            if len(toks) == 4:
                pw = int.from_bytes(bytes.fromhex("".join(toks)), "little")
                n_l3total += 1
                if run_l3(stub, 4, pw, int(sc.expect_out_hex, 16)) == "PASS":
                    n_l3pass += 1

    print(f"L1/L2 pass (reward=1.0): {n_pass}/{n} = {100*n_pass/n:.1f}%")
    print(f"  L1 rejects: {n_l1rej}  L2 wrong/illegal: {n_l2}")
    if use_l3:
        print(f"  L3 pass (of matched patches): {n_l3pass}/{n_l3total}")
    print("TARGET >=90%:", "MET" if 100 * n_pass / n >= 90 else "NOT MET")


if __name__ == "__main__":
    main()
