#!/bin/sh
# needle3-asm end-to-end verification.
# Rebuilds the engine, runs the golden prompt + greedy decode, and compares
# every stage against the numpy-reference goldens (data/trace_*.f32) and the
# JAX oracle (reference/oracle.npz).
#
# Prereqs: data/*.f32 exported (reference/export_n0c.py, export_n3b.py,
# export_n4.py, export_n5.py) and the whistle venv python.
set -e
cd "$(dirname "$0")"
PY=${PY:-/home/andrewh/.venvs/whistle/bin/python}

make -f engine/Makefile test_zcrms test_attn test_mlp needle

echo "== kernel harnesses =="
./build/test_zcrms data/embed_out.f32 data/zcrms0_scale.f32 data/zcrms_asm.f32 99 768
$PY compare.py data/zcrms_asm.f32 data/zcrms0_out.f32
./build/test_attn 99 data/attn_asm.f32
$PY compare.py data/attn_asm.f32 data/attn0_out.f32
./build/test_mlp 99 data/mlp_asm.f32
$PY compare.py data/mlp_asm.f32 data/mlp0_out.f32

echo "== full engine: forward + confidence =="
./build/needle 0
echo "== full engine: greedy decode 32 tokens =="
./build/needle 32

$PY - <<'EOF'
import numpy as np, sys
ok = True
def chk(name, a, b, tol=1e-4):
    global ok
    a = np.fromfile(a, np.float32); b = np.fromfile(b, np.float32)
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    d = np.abs(a-b).max(); rel = d/(np.abs(b).max()+1e-30)
    good = rel < tol
    ok &= good
    print(f"{name:14s} rel={rel:.3e} {'PASS' if good else 'FAIL'}")
chk("logits", "data/eng_logits.f32", "data/trace_logits.f32")
chk("x_final", "data/eng_xfinal.f32", "data/trace_x_final.f32")
chk("l0_u", "data/eng_l0_u.f32", "data/trace_l0_u.f32")
chk("l0_block", "data/eng_l0_block_out.f32", "data/trace_l0_block_out.f32")
chk("ek0", "data/eng_ek0.f32", "data/trace_ek.f32")
chk("ev0", "data/eng_ev0.f32", "data/trace_ev.f32")
chk("conf", "data/eng_conf.f32", "data/trace_conf.f32")
gen = np.fromfile("data/gen_ids.i32", np.int32)
oracle = np.load("reference/oracle.npz")
want = np.concatenate([oracle["prompt_ids"], oracle["gen_ids"]])
m = (gen == want).all() and len(gen) == len(want)
ok &= m
print("gen tokens   ", "PASS (32/32 exact)" if m else "FAIL")
sys.exit(0 if ok else 1)
EOF

# optional: bare-metal run under QEMU (same 32-token decode via semihosting)
if command -v qemu-system-aarch64 >/dev/null 2>&1; then
    echo "== bare-metal (QEMU, semihosting) =="
    make -f engine/Makefile needle-bare
    rm -f data/gen_ids.i32
    timeout 280 qemu-system-aarch64 -M virt -cpu cortex-a57 -m 1G -nographic \
        -semihosting -kernel build/needle.elf || true
    $PY - <<'EOF2'
import numpy as np, sys, os
if not os.path.exists("data/gen_ids.i32"):
    print("bare-metal: no gen_ids.i32 produced"); sys.exit(1)
gen = np.fromfile("data/gen_ids.i32", np.int32)
oracle = np.load("reference/oracle.npz")
want = np.concatenate([oracle["prompt_ids"], oracle["gen_ids"]])
m = (gen == want).all() and len(gen) == len(want)
print("bare-metal gen", "PASS (32/32 exact)" if m else "FAIL")
sys.exit(0 if m else 1)
EOF2
fi
