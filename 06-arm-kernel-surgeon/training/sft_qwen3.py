#!/usr/bin/env python3
"""ARM Kernel Surgeon — SFT Qwen3-0.6B (LoRA) on the arm64 surgeon corpus.

Trains the surgeon's decision format (DIAGNOSIS / ACTION / PATCH) on the
prompt/completion pairs from dataset/build_sft.py, using the Qwen3 chat
template so the result matches the bare-metal engine's tok_build_chat_prompt
(<|im_start|>user ... <|im_end|> <|im_start|>assistant ...). Loss is masked to
the completion tokens only. Saves a merged model ready for export to .asmbin.

Run in the rse venv (torch+CUDA):
  ~/venvs/rse/bin/python training/sft_qwen3.py
"""
from __future__ import annotations
import json
import os
import sys

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
BASE = os.environ.get("SFT_BASE", os.path.join(REPO, "models", "qwen3-0.6b-bf16"))
SFT_DIR = os.path.join(ROOT, "runs", "sft")
OUT = os.path.join(ROOT, "runs", "sft_out")
MAXLEN = 512


def load_pairs(split):
    path = os.path.join(SFT_DIR, f"sft_{split}.jsonl")
    return [json.loads(l) for l in open(path)]


def main():
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def encode(ex):
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": ex["prompt"]}],
            add_generation_prompt=True, tokenize=False)
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        comp_ids = tok(ex["completion"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + comp_ids)[:MAXLEN]
        labels = ([-100] * len(prompt_ids) + comp_ids)[:MAXLEN]
        return {"input_ids": input_ids, "labels": labels,
                "attention_mask": [1] * len(input_ids)}

    train = Dataset.from_list([encode(e) for e in load_pairs("train")])
    val = Dataset.from_list([encode(e) for e in load_pairs("val")])

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        input_ids, labels, attn = [], [], []
        for b in batch:
            n = maxlen - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad] * n)
            labels.append(b["labels"] + [-100] * n)
            attn.append(b["attention_mask"] + [0] * n)
        return {"input_ids": torch.tensor(input_ids),
                "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attn)}

    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=OUT, per_device_train_batch_size=8, gradient_accumulation_steps=2,
        num_train_epochs=3, learning_rate=1e-4, lr_scheduler_type="cosine",
        warmup_steps=5, logging_steps=10, eval_strategy="epoch",
        save_strategy="no", bf16=True, report_to=[], seed=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      eval_dataset=val, data_collator=collate)
    trainer.train()

    merged = model.merge_and_unload()
    save_dir = os.path.join(OUT, "merged")
    merged.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    print("saved merged model ->", save_dir)


if __name__ == "__main__":
    main()
