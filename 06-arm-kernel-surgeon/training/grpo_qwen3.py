#!/usr/bin/env python3
"""ARM Kernel Surgeon — GRPO with the L3 verifier reward (M5d).

Refines the SFT surgeon with GRPO where the reward is the verifier:
  L1/L2  parse + A64-safe patch + legal, label-matching action      -> +1.0
  L3     (patchable) the patch also PASSES in the bare-metal guest   -> +1.5
  wrong / illegal / unsafe                                          -> verifier reward

The SFT model already saturates L1/L2 (100% on test), so GRPO mainly sharpens
the L3 signal (patches that actually work in the guest). This script is a
working SFT -> GRPO(L3) pipeline; the default run is intentionally small.

  ~/venvs/rse/bin/python training/grpo_qwen3.py [--steps N] [--prompts N]
"""
from __future__ import annotations
import json
import os
import re
import sys

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "dataset"))
sys.path.insert(0, os.path.join(ROOT, "verifier"))
from scenarios_arm64 import Scenario
from verifier_arm64 import verify_one
from l3_verifier import run_l3

SFT_MERGED = os.path.join(ROOT, "runs", "sft_out", "merged")
OUT = os.path.join(ROOT, "runs", "grpo_out")


def extract_patch_word(text: str):
    if "PATCH:" not in text:
        return None
    toks = re.findall(r"([0-9a-fA-F]{2})", text.split("PATCH:")[-1])[:4]
    if len(toks) != 4:
        return None
    return int.from_bytes(bytes.fromhex("".join(toks)), "little")


def reward_fn(completions, scenario, **kwargs):
    rewards = []
    for comp, scd in zip(completions, scenario):
        sc = Scenario(**scd)
        res = verify_one(sc, comp)
        r = float(res.reward)
        if res.reward == 1.0 and sc.kvm_mode == "exec":
            pw = extract_patch_word(comp)
            if pw is not None:
                l3 = run_l3(bytes.fromhex(sc.stub_hex), 4, pw, int(sc.expect_out_hex, 16))
                r = 1.5 if l3 == "PASS" else 0.2   # L3-verified patch scores highest
        rewards.append(r)
    return rewards


def main():
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 8
    nprompts = int(sys.argv[sys.argv.index("--prompts") + 1]) if "--prompts" in sys.argv else 32

    tok = AutoTokenizer.from_pretrained(SFT_MERGED)
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "runs", "corpus_arm64.jsonl"))
            if json.loads(l)["split"] == "train"]
    rows = rows[:nprompts]

    def to_prompt(sc):
        return tok.apply_chat_template([{"role": "user", "content": sc.render_prompt()}],
                                       add_generation_prompt=True, tokenize=False)

    ds = Dataset.from_list([{"prompt": to_prompt(Scenario(**r)), "scenario": r} for r in rows])

    model = AutoModelForCausalLM.from_pretrained(SFT_MERGED, dtype=torch.bfloat16)
    cfg = GRPOConfig(
        output_dir=OUT, num_generations=4, per_device_train_batch_size=4,
        max_completion_length=80, temperature=0.8,
        learning_rate=1e-6, max_steps=steps, logging_steps=1, save_strategy="no",
        bf16=True, report_to=[], use_vllm=False,
    )
    trainer = GRPOTrainer(model=model, reward_funcs=reward_fn, args=cfg, train_dataset=ds)
    trainer.train()
    trainer.save_model(os.path.join(OUT, "final"))
    print("GRPO done ->", os.path.join(OUT, "final"))


if __name__ == "__main__":
    main()
