# AMD RDNA3 (`gfx1100`, RX 7900 XTX) — Linux-static engine

Pure x86-64 NASM driver over raw `amdkfd` ioctls plus hand-assembled RDNA3
kernels, and a dense Qwen3 inference engine on top of them. No libc,
libhsakmt, ROCr, or clang. `llvm-mc` is used only to check encodings.

Host sources are shared with `gfx1032` via `%ifdef GFX1100` (CONTRIBUTING.md:
no fork-copies). The `gfx1100/Makefile` compiles `../gfx1032/kfd.asm` and
`../gfx1032/gpu_model.asm` with `-DGFX1100` to select RDNA3 acceptance and
RSRC1_GFX11 descriptors.

```sh
make            # tests + build/asm-llm-rdna3 (static), GPU only

make test-hello # queue smoke test on GPU 0 (./build/test_hello <index> for another)
make test-gemv  # Q8_0 GEMV: exact vs CPU, then bandwidth from VRAM and from RAM
make test-gemv-k # Q4_K / Q5_K / Q6_K / IQ4_XS GEMV: exact vs CPU, then bandwidth from VRAM
make bench-bw   # GPU read bandwidth: VRAM vs GTT vs USERPTR
make verify-isa # hand-assembled bytes == llvm-mc -mcpu=gfx1100

build/asm-llm-rdna3 -m Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 32
build/asm-llm-rdna3 -m Qwen3-8B-Q4_K_M.gguf --chat           # fits in VRAM
```

## Engine

`asm-llm-rdna3` is the `sm86/dense` host (CLI, chat, GGUF loader, BPE
tokenizer) linked with the shared `gfx1032/gpu_model.asm` (compiled with
`-DGFX1100`) in place of the NVIDIA backend. One decode step is a pre-baked
chain of about `9 * layers + 5` barrier-ordered AQL packets behind one
doorbell write. The host writes `{token, pos, cos, sin}` and the token's
embedding row (dequantized on the CPU from the mmapped GGUF) to GTT pages per
step and reads back the argmax.

Weights are repacked at upload, per tensor, by quant type:

- **Q8_0**: SoA, all quants then all f16 scales.
- **Q4_K / Q5_K / Q6_K**: nibble-packed sub-blocks, separate scale/min regions.
- **IQ4_XS**: 16-byte nibble groups, 6-bit scales unpacked to one i8 per 32 values.

Kernels (`*_kernel.inc`, each checked byte-for-byte by `verify-isa`). In the four K-quant GEMVs the
4 rows of a wave are interleaved instruction by instruction (`tools/ilp_rows.py`): each row keeps its own
temporaries, so a row's `v_cvt_f32_ubyte` -> `v_fmac_f32` chain no longer stalls on the previous
instruction. The order of operations inside every row is unchanged, so results are bit-identical
(same generated tokens as before for Q4_K_M, Q5_K_M, IQ4_XS and 8B Q4_K_M).

| Kernel | Work |
|---|---|
| `gemv_q8` | `y (+)= W x`, one wave per 4 rows, `v_cvt_f32_ubyte` + FMA |
| `gemv_q4k` | Q4_K: `d*sc*Σqx - dmin*m*Σx` per sub-block |
| `gemv_q5k` | Q4_K plus bit 4 via `v_and_or_b32` |
| `gemv_iq4xs` | IQ4_XS: table lookup by `v_perm_b32` |
| `gemv_q6k` | Q6_K: top 2 bits merged, two i8 scales per sub-block |
| `rmsnorm` | one 256-thread group, LDS cross-wave sum |
| `qkrope` | per-head QK-RMSNorm, NeoX RoPE, K/V append to cache |
| `attn` | one q head per group: scores in LDS, softmax, `P·V` |
| `swiglu` | `silu(g) * u` with `v_exp_f32` / `v_rcp_f32` |
| `argmax` | two passes, lowest index wins ties |


## Measured (RX 7900 XTX, Linux 7.3, amdgpu/KFD, 2026-12-14)

GEMV, `make test-gemv-k` / `make test-gemv` (best of 20, including dispatch and wait; range over runs).
The K-quant test matrix is 32768 x 4096; for Q4_K (75 MB), Q5_K (92 MB) and IQ4_XS (71 MB) it fits in
the 96 MB Infinity Cache, so those figures can include cache hits:

| Kernel | GB/s | Before the row interleave |
|---|---:|---:|
| `gemv_q8` (151936 x 1024, 165 MB) | 830 | 830 |
| `gemv_q4k` | 828-841 | 350-356 |
| `gemv_q5k` | 903-908 | 378-398 |
| `gemv_q6k` (110 MB) | 938-957 | 441-450 |
| `gemv_iq4xs` | 547-550 | 239-262 |

`make bench-bw` (1536 MB, best of 5): 889 GB/s on the first run after the GPU was idle, 741-752 GB/s
on runs started right after it (not investigated further).

Engine, `-p "$(python3 -c "print('The quick brown fox jumps over the lazy dog. ' * 100)")" -n 128`,
median of 3 after one warm-up run:

| Model | Prefill (1013 tokens, token by token) | Decode |
|---|---:|---:|
| Qwen3-0.6B Q8_0 | 333 tok/s | 257 tok/s (127 tokens) |
| Qwen3-0.6B Q4_K_M | 321 tok/s | 271 tok/s (98 tokens, EOS) |
| Qwen3-8B Q4_K_M | 91 tok/s | 80 tok/s (127 tokens) |

Greedy tokens against `../gfx1032/tools/qwen3_ref.py`: Q8_0 8/8, 48/48 and 16/16 after a 1013-token
prompt; Q4_K_M, Q5_K_M and IQ4_XS 48/48 each (closest top-1/top-2 gaps 0.025, 0.023, 0.051); 8B Q4_K_M
32/32 (closest gap 0.023). 20 repeated runs give identical output.

Known limits: prompts are read token by token (no batched GEMM yet); the GEMVs of a real layer are small
(e.g. 1024-row K/V projections are ~1 wave per SIMD), so decode is bound by memory latency and the
~330 dispatches per token more than by bandwidth; `max_seq` defaults to 2048 as on gfx1032.

## Files

| File | Role |
|---|---|
| `rdna3.inc` | NASM macros that emit RDNA3 machine code and the 64-byte HSA kernel descriptor |
| `*_kernel.s` | llvm-mc (`-mcpu=gfx1100`) reference sources of all 13 kernels |
| `*_kernel.inc` | gfx1100's own kernels: the four K-quant GEMVs (rows interleaved) and `bw`; the other eight are `../gfx1032/*_kernel.inc` assembled with `rdna3.inc` (same macro calls, RDNA3 encodings) |
| `../gfx1032/test_hello.asm` | M1 (GTT output) + M2 (VRAM output) smoke test |
| `../gfx1032/test_gemv.asm` | `gemv_q8` exactness + bandwidth |
| `../gfx1032/test_gemv_k.asm` | Q4_K / Q5_K / Q6_K / IQ4_XS GEMV exactness + bandwidth |
| `../gfx1032/test_bw.asm` + `bw_kernel.inc` | Read bandwidth by placement |
| `make verify-isa` | runs `../gfx1032/verify_isa.sh` for gfx1100: hand-assembled bytes == llvm-mc -mcpu=gfx1100 |
| `tools/ilp_rows.py` | Dev tool (not linked): interleaves the row blocks of a K-quant GEMV in its `.s` and `.inc` |
| `Makefile` | Builds from shared gfx1032 host + sm86/dense, -DGFX1100 |

## Queue bring-up notes

See `../gfx1032/README.md` for the full set of lessons learned (DRM ioctl
before ACQUIRE_VM, rptr/wptr page in GTT not USERPTR, CWSR sizing, doorbell
mapping, VRAM reserve, etc.). The RDNA3 path inherits all of them; the only
difference is the ISA encoding (RSRC1_GFX11 vs RSRC1_GFX10) and the
gfx_target_version acceptance range (110000..110099 vs 100300..100399).