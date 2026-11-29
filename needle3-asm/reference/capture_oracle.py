#!/usr/bin/env python3
"""Needle 3 — N0b oracle: capture prompt ids + logits + generated tokens.

Runs the JAX reference model on the golden prompt and saves the exact inputs
and outputs the asm engine must reproduce: the tokenized prompt, the full
logits at the first generation step, and the greedy generated token ids.
"""
import json
import os
import sys
import numpy as np
import jax
import jax.numpy as jnp

from needle.model.run import load_checkpoint, build_prompt
from needle.model.tokenizer import get_tokenizer, BOS_ID, EOS_ID, PAD_ID
from needle.model.architecture import SimpleAttentionNetwork

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "..", "..", "checkpoints", "needle3.safetensors")
TOOLS = os.path.join(HERE, "sample_tools.json")
QUERY = "What's the weather in Paris?"


def main():
    params, config = load_checkpoint(CKPT)
    model = SimpleAttentionNetwork(config)
    tok = get_tokenizer(config.vocab_size)
    with open(TOOLS) as f:
        tools = json.load(f)
    prompt = build_prompt(QUERY, tools)
    prompt_ids = [BOS_ID] + tok.encode(prompt)
    print("prompt_ids:", prompt_ids)
    print("prompt text:", repr(prompt))

    buf_len = len(prompt_ids) + 32
    buf = jnp.full((1, buf_len), PAD_ID, dtype=jnp.int32)
    buf = buf.at[0, :len(prompt_ids)].set(jnp.array(prompt_ids, dtype=jnp.int32))

    def fwd(b):
        return model.apply({"params": params}, b)

    # generate greedily, capturing logits at the first step
    gen = []
    first_logits = None
    b = buf
    for pos in range(len(prompt_ids) - 1, buf_len - 1):
        logits = fwd(b)[0, pos]
        if first_logits is None:
            first_logits = np.asarray(logits, np.float32)
        nxt = int(jnp.argmax(logits))
        if nxt == EOS_ID:
            break
        gen.append(nxt)
        b = b.at[0, pos + 1].set(nxt)

    print("generated ids:", gen)
    print("generated text:", repr(tok.decode(gen)))
    print("first-step top-5:", np.argsort(-first_logits)[:5].tolist(),
          first_logits[np.argsort(-first_logits)[:5]].round(3).tolist())

    np.savez(os.path.join(HERE, "oracle.npz"),
             prompt_ids=np.array(prompt_ids, np.int32),
             gen_ids=np.array(gen, np.int32),
             first_logits=first_logits)
    print("saved oracle.npz")


if __name__ == "__main__":
    main()
