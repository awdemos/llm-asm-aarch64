# Native AArch64 NEON Port Implementation Plan

> **STATUS: COMPLETE (2026-11-28).** All three phases are ported and verified; this plan covered Phase 1, and Phases 2–3 followed the same approach. See [docs/AARCH64.md](../../AARCH64.md) for the shipped result, verification numbers, and the porting-notes distillation of everything this plan's execution uncovered.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a native static AArch64/NEON ELF of Phase 1 that runs Qwen3-0.6B without QEMU and produces bit-exact output versus the x86 `FAST_Q8=1` build.

**Architecture:** Add a parallel `aarch64/` source tree in GNU-as syntax, porting each Phase 1 module one-for-one while keeping the `.asmbin` format, context offsets, tokenizer hash table, KV-cache layout, CLI and REPL unchanged. Establish syscall/runtime and kernel parity first (unit tests), then thread pool, model/tokenizer, and finally transformer + CLI with end-to-end byte comparison against the x86 binary.

**Tech Stack:** GNU `as`/`ld` for AArch64 (native binutils 2.47 on host; `aarch64-linux-gnu-as` override), AArch64 NEON/FP, raw Linux `svc` syscalls, existing Python verification scripts.

## Global Constraints

- Static ELF, zero libc, zero dynamic dependencies; raw Linux syscalls only.
- Reuse `models/qwen3-0.6b-q8_0.asmbin` unchanged (`.asmbin` v2, FP16 scales, flags=0x7).
- Same CLI flags and `--chat` behavior as `01-qwen3-inference/main.asm`.
- Bit-exact parity with x86 `FAST_Q8=1` on reference prompts is a hard gate.
- NEON is the baseline; SVE2/`i8mm` fast paths are out of scope for this plan.
- No changes to any existing x86-64 source file or Makefile target.
- `FAST_Q8=1` only; v1 FP32-scale path need not be ported.
- New sources are AArch64 GNU-as `.S` files; no NASM.
- Host feature detection is unnecessary in v1 (all AArch64 CPUs have NEON; FP16 conversion is available via `fcvt`).

## File Structure

| Path | Responsibility |
|---|---|
| `aarch64/constants.inc` | AArch64 syscall numbers plus verbatim copies of `.asmbin`, tokenizer, `CTX_*`, limits from `shared/constants.inc:41-157` |
| `aarch64/syscalls.S` | `svc` wrappers, EINTR-safe I/O, string/number formatting |
| `aarch64/math.S` | exp/sincos/log/rope/norm/softmax/silu/argmax/top-p kernels |
| `aarch64/matmul.S` | Q8 dequant/quantize/GEMV/dot/saxpy |
| `aarch64/threads.S` | clone/futex thread pool and work dispatch |
| `aarch64/tokenizer.S` | BPE encode, chat template, token stdout write |
| `aarch64/transformer.S` | `g_ctx`, `model_init/free`, forward pass, GQA attention range |
| `aarch64/main.S` | CLI, single-shot/CSV mode, `--chat` REPL, timing stats |
| `aarch64/test_math.S` | Same binary protocol as `01-qwen3-inference/test_math.asm` |
| `aarch64/test_math_scalar.S` | Early scalar exp/sincos smoke test before matmul exists |
| `aarch64/test_threads.S` | Deterministic thread-pool matmul smoke test |
| `aarch64/test_model.S` | Model-header and tokenizer-table smoke test |
| `scripts/check_threads_aarch64.py` | Verifies raw float output of `test_threads.S` |
| `scripts/check_model_aarch64.py` | Verifies raw u64 header values of `test_model.S` |
| `Makefile` (modify) | Add `AARCH64_AS`, `arm64`, `arm64-test-math`, `arm64-test-threads`, `arm64-test-model`, `arm64-check` |

---

### Task 1: Build scaffolding, constants and syscall layer

**Files:**
- Create: `aarch64/constants.inc`
- Create: `aarch64/syscalls.S`
- Create: `aarch64/smoke.S`
- Modify: `Makefile` (toolchain variables, patterns, `arm64-smoke` target, `.PHONY`)

**Interfaces:**
- Consumes: `shared/constants.inc:41-157` (data layout only), `shared/syscalls.asm:176-371` (formatting algorithms).
- Produces: symbols `sys_openat_ro(x0=path)->x0=fd`, `sys_openat_wr`, `sys_close(x0=fd)`, `sys_fstat(x0=fd,x1=buf)`, `sys_mmap_file(x0=size,x1=fd)->x0=addr`, `sys_mmap_anon(x0=size)->x0=addr`, `sys_munmap(x0=addr,x1=size)`, `sys_write_all(x0=fd,x1=buf,x2=len)->x0=0/<0`, `sys_clock_ns()->x0=ns`, `sys_exit_group(x0=code)`, `str_len`, `str_eq`, `parse_u64`, `parse_f32`, `write_cstr`, `write_u64`, `write_f64_2dp`. AArch64 uses x0-x7 args and preserves x19-x28.

- [ ] **Step 1: Create the constant file**

```bash
mkdir -p aarch64
```

Write `aarch64/constants.inc` with these syscall constants verbatim:

```
SYS_read=63, SYS_write=64, SYS_close=57, SYS_fstat=80, SYS_mmap=222,
SYS_munmap=215, SYS_clone=220, SYS_exit=93, SYS_futex=98,
SYS_clock_gettime=228, SYS_exit_group=94, SYS_openat=56
AT_FDCWD=-100, O_RDONLY=0, O_WRONLY_CREAT_TR=0x241, MODE_0644=0o644,
PROT_READ=1, PROT_RW=3, MAP_PRIVATE=2, MAP_PRIV_ANON=0x22,
CLOCK_MONOTONIC=1, CLONE_THREAD_FLAGS=0x00010F00,
FUTEX_WAIT_PRIVATE=128, FUTEX_WAKE_PRIVATE=129, FUTEX_WAKE_ALL=0x7FFFFFFF,
STAT_SIZE=128, STAT_ST_SIZE=48
```

Then append lines 41-157 of `shared/constants.inc` verbatim (`.asmbin` header, tokenizer offsets, special token IDs, limits, all `CTX_*` offsets and `CTX_SIZE=384`). Use `;` comments in GNU-as format. Do not alter any value.

- [ ] **Step 2: Create `aarch64/syscalls.S` with the `svc` layer**

Use this exact wrapper pattern for every syscall:

```
.macro SVC nr
    mov x8, \nr
    svc #0
.endm
```

Implement `sys_write_all` exactly as follows, preserving the EINTR retry (`-4`) and partial-write behavior of `shared/syscalls.asm:115-147`:

```
sys_write_all:
    stp     x19, x20, [sp, #-16]!
    mov     w19, w0
    mov     x20, x1
.loop:
    cbz     x2, .done
    mov     x0, x19
    mov     x1, x20
    SVC     SYS_write
    cmn     x0, #4
    b.eq    .loop
    cmp     x0, #0
    b.le    .err
    add     x20, x20, x0
    sub     x2, x2, x0
    b       .loop
.done:
    mov     x0, #0
    ldp     x19, x20, [sp], #16
    ret
.err:
    ldp     x19, x20, [sp], #16
    ret
```

Implement `sys_clock_ns` with an AArch64 16-byte `timespec`:

```
sys_clock_ns:
    sub     sp, sp, #16
    mov     w0, #CLOCK_MONOTONIC
    mov     x1, sp
    SVC     SYS_clock_gettime
    ldr     x9, [sp]
    mov     x10, #1000000000
    mul     x9, x9, x10
    ldr     x10, [sp, #8]
    add     x0, x9, x10
    add     sp, sp, #16
    ret
```

Translate `str_len`, `str_eq`, `parse_u64`, `parse_f32`, `write_cstr`, `write_u64` and `write_f64_2dp` from `shared/syscalls.asm:176-371` line-for-line using scalar AArch64 ops: `ldrb`, `cbz`, `mul`, `udiv`, `scvtf`/`fcvtzs`, `fmov`, `fmul`, `fdiv` and `movz/movk` constants. Keep the same decimal formatting and sign behavior. `sys_exit_group` uses `SVC SYS_exit_group` followed by `brk #0`.

- [ ] **Step 3: Create the smoke binary**

```
.section .rodata
msg:        .ascii  "aarch64-syscall-smoke ok\n"
.equ MSG_LEN, . - msg
.text
.global _start
_start:
    mov     x0, #1
    adr     x1, msg
    mov     x2, #MSG_LEN
    SVC     SYS_write
    mov     x0, #0
    SVC     SYS_exit_group
```

- [ ] **Step 4: Add Makefile targets**

```
AARCH64_AS   ?= as
AARCH64_LD   ?= ld
ARM64_BUILD  := build/arm64

$(ARM64_BUILD):
	mkdir -p $@

$(ARM64_BUILD)/%.o: aarch64/%.S | $(ARM64_BUILD)
	$(AARCH64_AS) -I aarch64/ $< -o $@

arm64-smoke: $(ARM64_BUILD)/smoke.o
	$(AARCH64_LD) $< -o $(ARM64_BUILD)/smoke
	./$(ARM64_BUILD)/smoke
```

Add `arm64-smoke` to `.PHONY`.

- [ ] **Step 5: Verify and commit**

Run: `make arm64-smoke`
Expected output: `aarch64-syscall-smoke ok` and exit status 0.

```bash
git add Makefile aarch64/constants.inc aarch64/syscalls.S aarch64/smoke.S
git commit -m "feat(aarch64): add syscall layer and smoke binary"
```

---

### Task 2: Math kernels and unit harness

**Files:**
- Create: `aarch64/math.S`
- Create: `aarch64/test_math.S`
- Create: `aarch64/test_math_scalar.S`
- Modify: `Makefile`

**Interfaces:**
- Consumes: `sys_write_all`, `sys_exit_group`, `str_len` from Task 1; `shared/math.asm` algorithms.
- Produces: `fast_expf_avx2(v0.4s)->v0.4s`; `fast_sincosf(s0)->s0=sin,s1=cos`; `fast_sincos_f64(d0)->d0=sin,d1=cos`; `log_f64(d0)->d0`; `exp_f64(d0)->d0`; `init_rope_freqs(x0=out,x1=head_dim,d0=theta)`; `compute_rope_cs(x0=cos,x1=sin,x2=inv_freq,x3=half_dim,x4=pos)`; `rope_apply_avx2(x0=vec,x1=cos,x2=sin,x3=n_heads,x4=head_dim)`; `rmsnorm_avx2(x0=out,x1=in,x2=w,x3=n,s0=eps)`; `softmax_avx2(x0=x,x1=n)`; `silu_mul_avx2(x0=gate,x1=up,x2=n)`; `vec_add_avx2(x0=dst,x1=src,x2=n,s0=alpha)`; `argmax_f32(x0=x,x1=n)->x0=index`; `sample_top_p(x0=logits,x1=probs,x2=vocab,s0=temp,s1=topp,x3=&rng)->x0=token`.

- [ ] **Step 1: Create `aarch64/math.S` with the export list**

```
.text
.global fast_expf_avx2, fast_expf_scalar, fast_sincos_f64, fast_sincosf
.global log_f64, exp_f64, init_rope_freqs, compute_rope_cs
.global rope_apply_avx2, rmsnorm_avx2, softmax_avx2, silu_mul_avx2
.global vec_add_avx2, argmax_f32, sample_top_p
.include "constants.inc"
```

- [ ] **Step 2: Translate the procedures in source order**

Use these exact instruction mappings; do not algebraically reorder any operation:

| x86 source | AArch64 equivalent |
|---|---|
| `vfmadd132ps/vfmadd231ps` | `fmadd` with operands in the same multiply-then-add order |
| `vfnmadd*` | `fmsub`/`fnmadd` preserving sign |
| `vaddps/vsubps/vmulps/vmaxps/vminps` | `fadd/fsub/fmul/fmax/fmin` on `v.4s` |
| `vbroadcastss` | `dup vN.4s, vM.s[k]` |
| `vcvtph2ps` | `ldrh` + `fmov sN, hM` + `fcvt sN, hN` (FP16→FP32) |
| `vcvtss2si`, `vcvtsi2ss` | `fcvtzs`, `scvtf` |
| `vsqrtps`, `vdivps` | `fsqrt`, `fdiv` |
| `vhaddps` | `faddp` pairs in the exact order of `shared/math.asm` reduction code |
| `vpermilps`, `vperm2f128`, `vshufps` | `ins`, `ext`, `zip1/zip2`, `trn1/trn2`, `tbl` as needed to reproduce lane positions |
| scalar SSE2 `mulsd/addsd/subsd/divss` | `fmul/fadd/fsub/fdiv` with `d0`/`s0` registers |

Translate by these exact source ranges: `fast_expf_avx2` 49-91, `fast_expf_scalar` 92-102, `fast_sincos_f64` 103-162, `fast_sincosf` 163-174, `log_f64` 175-221, `exp_f64` 222-255, `init_rope_freqs` 256-294, `compute_rope_cs` 295-340, `rope_apply_avx2` 341-377, `rmsnorm_avx2` 378-438, `softmax_avx2` 439-526, `silu_mul_avx2` 527-566, `vec_add_avx2` 567-594, `argmax_f32` 595-671, `sample_top_p` 672-810. Copy all polynomial coefficients and constants from `shared/math.asm` `.rodata` verbatim into an AArch64 `.rodata` section.

- [ ] **Step 3: Create `aarch64/test_math.S` with the unchanged binary protocol**

Input and output layouts are exactly those in `01-qwen3-inference/test_math.asm:6-14` (`IN_TOTAL_BYTES = 2304+576+544`). Implement `read_all` with `SVC SYS_read` and EINTR retry:

```
read_all:
    stp     x19, x20, [sp, #-16]!
    mov     x19, x0
    mov     x20, x1
.loop:
    cbz     x20, .done
    mov     x0, #0
    mov     x1, x19
    mov     x2, x20
    SVC     SYS_read
    cmn     x0, #4
    b.eq    .loop
    cmp     x0, #0
    b.le    .done
    add     x19, x19, x0
    sub     x20, x20, x0
    b       .loop
.done:
    ldp     x19, x20, [sp], #16
    ret
```

Execute the same eight phases as `test_math.asm:77-190` (exp 64 floats, sincos 64 floats, rope 512 B of f64, rmsnorm 128 floats, silu 64 floats, 8 v1 matmul rows, 8 v2 matmul rows), write the raw output buffer with `sys_write_all(1, out, OUT_TOTAL_BYTES)`, then call `sys_exit_group(0)`. Declare `extern quantize_x_q8_0` and `extern matmul_q8_0_range` for the FAST_Q8=1 path.

- [ ] **Step 4: Add a scalar math smoke test**

`aarch64/test_math_scalar.S` calls `fast_sincosf(0.0f)` and `fast_expf_avx2(1.0f)` and stores the three raw floats in this order: sin, cos, exp:

```
.section .bss
buf:    .skip 12
.text
.global _start
_start:
    fmov    s0, wzr
    bl      fast_sincosf
    adr     x9, buf
    str     s0, [x9]
    str     s1, [x9, #4]
    fmov    s0, #1.0
    bl      fast_expf_avx2
    str     s0, [x9, #8]
    mov     x0, #1
    adr     x1, buf
    mov     x2, #12
    bl      sys_write_all
    mov     x0, #0
    bl      sys_exit_group
```

Makefile target:

```
arm64-test-math-scalar: $(ARM64_BUILD)/test_math_scalar.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o
	$(AARCH64_LD) $^ -o $(ARM64_BUILD)/test_math_scalar
	python3 -c 'import struct,subprocess; v=struct.unpack("<3f",subprocess.check_output(["build/arm64/test_math_scalar"])); assert v==(0.0,1.0,1.0),v; print("scalar math ok:",v)'
```

Run: `make arm64-test-math-scalar`
Expected: `scalar math ok: (0.0, 1.0, 1.0)`.

The full `aarch64/test_math.S` harness is linked and run in Task 3 Step 6, after `aarch64/matmul.S` exists.

- [ ] **Step 5: Commit**

```bash
git add Makefile aarch64/math.S aarch64/test_math.S aarch64/test_math_scalar.S
git commit -m "feat(aarch64): port math kernels and scalar smoke test"
```

---

### Task 3: Q8 matmul kernels

**Files:**
- Create: `aarch64/matmul.S`
- Modify: `Makefile` (link `matmul.o` already declared in Task 2; no new target)

**Interfaces:**
- Consumes: math kernel style from Task 2; globals `q8_xq[16384]`, `q8_xs[512]` in `.bss`.
- Produces: `matmul_set_fp16(x0!=0)`, `dequant_row_q8_0(x0=row,x1=out,x2=K)`, `quantize_x_q8_0(x0=x,x1=K)`, `matmul_q8_0_range(x0=W,x1=x,x2=out,x3=K,x4=r0,x5=r1)`, `dot_f32_avx2(x0=a,x1=b,x2=n)->s0`, `saxpy_f32_avx2(x0=dst,x1=src,x2=n,s0=alpha)`.

- [ ] **Step 1: Create `aarch64/matmul.S` skeleton**

```
.text
.global matmul_set_fp16, dequant_row_q8_0, quantize_x_q8_0
.global matmul_q8_0_range, dot_f32_avx2, saxpy_f32_avx2
.include "constants.inc"
.equ Q8_MAX_K, 16384
.bss
q8_xq:  .skip Q8_MAX_K
q8_xs:  .skip Q8_MAX_K / 32 * 4
.text
```

- [ ] **Step 2: Port `dequant_row_q8_0` (`shared/matmul.asm:73-117`)**

For each 32-element block: load 32 signed bytes with four `ld1 {vN.16b}`, widen to 32-bit signed with `sxtl`/`sxtl2`, convert with `scvtf`, load the scale with `ldr w9, [xScales, xB, lsl #2]` (v1) or `ldrh w9, [xScales, xB, lsl #1]` + `fmov s9,h9` + `fcvt s9,h9` (v2), duplicate with `dup vS.4s, v9.s[0]`, multiply with `fmul`, and store four `v.4s` registers. Row strides: v1 `K+K/8`, v2 `K+K/16`.

- [ ] **Step 3: Port `quantize_x_q8_0` (`shared/matmul.asm:127-200`)**

Preserve this exact order per 32-float block:
1. Four `ldr q` loads of 16 floats each; compute `fabs` with `fabs v.4s`.
2. Horizontal max with `fmax`, `fmaxp`, and scalar lanes to obtain `max_abs` exactly as `shared/matmul.asm:156-165`.
3. `fmov s5, s4; fdiv s5, s5, sScale127` for `scale = max_abs/127.0f`; store to `q8_xs[b*4]`.
4. If `max_abs == 0`, set `inv_scale=0`; otherwise `fmov s6, s14; fdiv s6, s6, s4` (`127.0f/max_abs`).
5. `dup` inv_scale, `fmul` the four float vectors, `fcvtzs` to 32-bit integers, `sqxtn`/`sqxtn2` to 16-bit, `sqxtn`/`sqxtn2` to bytes in the same linear order. Clamp with `smax v.16b, vQ.16b, vMinus127.16b` so -128 never reaches the GEMV.
6. Store 32 bytes to `q8_xq[b*32]`.

- [ ] **Step 4: Port `matmul_q8_0_range` (`shared/matmul.asm:267-440`)**

Keep four independent FP32 accumulators `v0.4s`-`v3.4s`, the 128-byte unrolled block loop, and separate v1/v2 scale paths. For each 16-byte sub-block, translate `vpabsb`/`vpsignb`/`vpmaddubsw`/`vpmaddwd` exactly:

```
ld1     {v4.16b}, [xQ]          // |q| from q8_xq
abs     v5.16b, v4.16b
ld1     {v16.16b}, [xW]         // signed weight bytes
cmlt    t0.16b, v4.16b, #0      // q < 0
ceq     t1.16b, v4.16b, #0      // q == 0
neg     v17.16b, v16.16b
sel     v16.16b, v17.16b, v16.16b, t0.16b
bic     v16.16b, v16.16b, t1.16b
smull   v18.8h, v5.8b, v16.8b
smlal2  v18.8h, v5.16b, v16.16b
uzp1    t2.8h, v18.8h, v18.8h
uzp2    t3.8h, v18.8h, v18.8h
sqadd   v18.8h, t2.8h, t3.8h    // vpmaddubsw equivalent
saddlp  v19.4s, v18.8h          // vpmaddwd with ones
```

Then `scvtf v19.4s, v19.4s`, load the matching 4 scale products (v1: `ldr q` × fp32 scale_x; v2: four `ldrh` + `fcvt`), duplicate each with `ins`, and run `fmadd vAcc.4s, v19.4s, vScale.4s, vAcc.4s` in the same accumulator order as `INT8_1ROW_4BLK` (`shared/matmul.asm:212-255`). Do not substitute `udot`/`sudot`/`smmla` here.

Reproduce the final reduction of `shared/matmul.asm:345-353` (v1) and `419-427` (v2) using `fadd`, `faddp` on `v.4s`, and the final scalar `fadd s0, s0, s1` from the high lane. Store one `s` result per output row, advancing the output pointer by 4 bytes. Use `prfm pldl1keep` for the monotonic next-row prefetch.

- [ ] **Step 5: Port `dot_f32_avx2` and `saxpy_f32_avx2`**

Translate `shared/matmul.asm:715-749` with `faddp`/`fadd` reduction order unchanged and `fmadd` for the SAXPY alpha.

- [ ] **Step 6: Verify matmul parity and commit**

Run: `make arm64-test-math && python3 scripts/test_math.py build/test_math_aarch64`
Expected: v1 matmul max error ≤9.537e-7 and v2 (FAST_Q8=1) max error ≤5.960e-7; all other thresholds still pass (quoted from `01-qwen3-inference/README.md:146-161`).

```bash
git add aarch64/matmul.S
git commit -m "feat(aarch64): parity-first Q8 GEMV kernels"
```

---

### Task 4: Thread pool

**Files:**
- Create: `aarch64/threads.S`
- Create: `aarch64/test_threads.S`
- Create: `scripts/check_threads_aarch64.py`
- Modify: `Makefile`

**Interfaces:**
- Consumes: `matmul_set_fp16`, `matmul_q8_0_range`, `gqa_attn_range` (declared `extern`, defined in Task 6), `sys_*` wrappers.
- Produces: `tp_init(x0=requested)->x0=actual`, `tp_shutdown()`, `tp_matmul_q8_0(x0=W,x1=x,x2=out,x3=M,x4=K)`, `tp_gqa_attn(x0=layer_kv_base,x1=pos,x2=scale_gqa_packed,x3=n_heads)`; globals `tp_gen`, `tp_stop`, `tp_waiters`, `tp_done_arr[MAX_THREADS*64]`; `MAX_THREADS=64`, `WORKER_STACK_SIZE=65536`.

- [ ] **Step 1: Create `aarch64/threads.S`**

Declare the globals above, plus `extern matmul_q8_0_range`, `extern sys_mmap_anon`, `extern sys_munmap`, `extern sys_futex`. Because `gqa_attn_range` is not defined until Task 6 but `tp_gqa_attn` references it, put a temporary weak stub in `aarch64/threads.S` so this task links independently:

```
.weak   gqa_attn_range
gqa_attn_range:
    ret
```

Task 6 adds the strong definition in `aarch64/transformer.S`, which overrides the weak stub at final link time. Allocate worker stacks with `sys_mmap_anon(WORKER_STACK_SIZE)` and store the stack top in `x1` for `clone`.

- [ ] **Step 2: Port `tp_init` (`shared/threads.asm:47-244`) including worker entry**

Clone call on AArch64:

```
mov     x0, #CLONE_THREAD_FLAGS
mov     x1, xStackTop        // child SP
mov     x2, xParentTidPtr
mov     x3, xzr              // TLS = 0
mov     x4, xChildTidPtr
SVC     SYS_clone
```

The child resumes after `svc` with `x0=0` in the child and `x0=tid` in the parent. Store `tp` pointer and thread id on the child stack before clone (at `[xStackTop, #-16]`) and load them into `x19`/`x20` in `worker_entry`. Keep the same balanced ceiling row/head partitioning as `shared/threads.asm:161-204`; only the synchronization primitives change:

| x86 | AArch64 |
|---|---|
| `lock xadd/inc/dec` | `ldaddal` (LSE) or `ldxr/stxr` loop with `dmb ish` |
| plain done-flag store | `stlr wN, [xFlag]` |
| done-flag read in spin/wait | `ldar wN, [xFlag]` |
| `pause` | `yield` |
| `lfence` | `dmb ishld` |
| `FUTEX_WAIT_PRIVATE/WAKE_PRIVATE` | `SVC SYS_futex` with x0=addr, x1=op, x2=val, x3=timeout |

Port `tp_shutdown`, `tp_matmul_q8_0` (`shared/threads.asm:245-383`) and `tp_gqa_attn` (`:384-423`) with the same job codes (`tp_K=0` means attention job) and work-slice computation.

- [ ] **Step 3: Create the deterministic thread test**

`aarch64/test_threads.S` must:
1. Call `matmul_set_fp16(1)`.
2. Build four 34-byte rows in `.bss`: 32 bytes of `0x7F` followed by one FP16 `1.0` (`0x3C00`).
3. Build a 32-float `x` buffer of `1.0f` (`0x3F800000`).
4. Call `tp_init(4)`, then `tp_matmul_q8_0(W, x, out, 4, 32)`, then `tp_shutdown()`.
5. Write the 16 raw output bytes to fd 1 and `sys_exit_group(0)`.

Expected result for each row: `sum(127 × 32) × (1/127) = 32.0f`, because `quantize_x_q8_0` produces q=127 and scale=1/127 for x=1.0.

`scripts/check_threads_aarch64.py`:

```
import struct, subprocess, sys
raw = subprocess.check_output(["build/arm64/test_threads"])
vals = struct.unpack("<4f", raw)
assert all(v == 32.0 for v in vals), vals
print("thread pool ok:", vals)
```

- [ ] **Step 4: Add target, run, commit**

```
arm64-test-threads: $(ARM64_BUILD)/test_threads.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o $(ARM64_BUILD)/matmul.o $(ARM64_BUILD)/threads.o
	$(AARCH64_LD) $^ -o $(ARM64_BUILD)/test_threads
	python3 scripts/check_threads_aarch64.py
```

Run: `make arm64-test-threads`
Expected: `thread pool ok: (32.0, 32.0, 32.0, 32.0)`.

```bash
git add Makefile aarch64/threads.S aarch64/test_threads.S scripts/check_threads_aarch64.py
git commit -m "feat(aarch64): thread pool with acquire/release dispatch"
```

---

### Task 5: Tokenizer and model initialization

**Files:**
- Create: `aarch64/tokenizer.S`
- Create: `aarch64/transformer.S` (first portion: `g_ctx`, `model_init`, `model_free`)
- Create: `aarch64/test_model.S`
- Create: `scripts/check_model_aarch64.py`
- Modify: `Makefile`

**Interfaces:**
- Consumes: `sys_openat_ro`, `sys_fstat`, `sys_mmap_file`, `sys_munmap`, `sys_write_all`, `sys_exit_group`, `str_len` from Task 1.
- Produces: `g_ctx` (384 B `.bss`), `model_init(x0=path,x1=max_seq_override)->x0=0/<0`, `model_free()`, `tok_encode_bpe(x0=text,x1=len,x2=out,x3=max)->x0=n`, `tok_build_chat_prompt(x0=prompt,x1=out,x2=max,x3=raw,x4=think)->x0=n`, `tok_write_stdout(x0=token_id)`.

- [ ] **Step 1: Port `aarch64/tokenizer.S` (`shared/tokenizer.asm:27-236`)**

Keep the Fibonacci hash exactly: `key=(left<<32)|right`, `slot=(key*0x9E3779B97F4A7C15)>>45`, mask with `0x7FFFF`, linear probe, empty rank `0xFFFFFFFF`. AArch64: `mul x9, xKey, xFib` then `lsr x9, x9, #45`; 32-bit rank compare with `ldr w`. Byte-to-token, token offsets and UTF-8 pool pointers come from the tokenizer header offsets already in `constants.inc`. Chat template token IDs and `/think` handling are unchanged.

- [ ] **Step 2: Port `g_ctx`, `model_init` and `model_free` (`shared/transformer.asm:51-372`)**

`g_ctx: .skip CTX_SIZE` in `.bss`, aligned 64. `model_init` must:
1. `sys_openat_ro(path)`, `sys_fstat(fd, statbuf)` and read `st_size` from `STAT_ST_SIZE=48` into a 128-byte stat buffer.
2. `sys_mmap_file(size, fd)`, close fd, validate `magic=="ASML"`, `version==2`, and `file_size==size`.
3. Fill `CTX_*` fields from the 128-byte header at the offsets in `constants.inc`, set `CTX_FP16_SCALES=1` and `CTX_SCALE_SHIFT=4` when flags include 4, call `matmul_set_fp16(1)`, and set `dequant_row_q8_0`/K strides from `K+16`.
4. Allocate the 64 B-aligned arena with `sys_mmap_anon` and assign all 20 scratch/KV pointers exactly as `shared/transformer.asm:212-310`, including head-major KV layout.
5. Return 0 on success; on failure write a message to stderr and return the negative error code.

- [ ] **Step 3: Create the model smoke test**

`aarch64/test_model.S`: take model path from `x1[1]` (argv[1]), call `model_init(path,0)`, then write raw little-endian u64 values from `g_ctx` in this order: `CTX_DIM`, `CTX_HIDDEN_DIM`, `CTX_N_LAYERS`, `CTX_N_HEADS`, `CTX_N_KV_HEADS`, `CTX_VOCAB_SIZE`, `CTX_HT_MASK`, `CTX_MMAP_SIZE`, `CTX_FP16_SCALES`, `CTX_SCALE_SHIFT`. Then call `model_free()` and `sys_exit_group(0)`.

`scripts/check_model_aarch64.py`:

```
import struct, subprocess, sys
raw = subprocess.check_output(["build/arm64/test_model", "models/qwen3-0.6b-q8_0.asmbin"])
v = struct.unpack("<10Q", raw)
expected = (1024, 3072, 28, 16, 8, 151936, 524287, 643469504, 1, 4)
assert v == expected, v
print("model header ok:", v)
```

- [ ] **Step 4: Add target, run, commit**

```
arm64-test-model: $(ARM64_BUILD)/test_model.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o $(ARM64_BUILD)/matmul.o $(ARM64_BUILD)/threads.o $(ARM64_BUILD)/tokenizer.o $(ARM64_BUILD)/transformer.o
	$(AARCH64_LD) $^ -o $(ARM64_BUILD)/test_model
	python3 scripts/check_model_aarch64.py
```

Run: `make arm64-test-model`
Expected: `model header ok: (1024, 3072, 28, 16, 8, 151936, 524287, 643469504, 1, 4)`.

```bash
git add Makefile aarch64/tokenizer.S aarch64/transformer.S aarch64/test_model.S scripts/check_model_aarch64.py
git commit -m "feat(aarch64): tokenizer and model header loading"
```

---

### Task 6: Transformer forward pass, CLI/REPL and end-to-end parity

**Files:**
- Modify: `aarch64/transformer.S` (add `transformer_forward`, `gqa_attn_range`)
- Create: `aarch64/main.S`
- Modify: `Makefile`

**Interfaces:**
- Consumes: every symbol from Tasks 1-5.
- Produces: `build/asm-llm-aarch64`; `transformer_forward(x0=token,x1=pos,x2=compute_logits)`; `gqa_attn_range(x0=layer_kv_base,x1=pos,x2=(gqa_ratio<<32)|att_scale_bits,x3=h0,x4=h1)`.

- [ ] **Step 1: Port `transformer_forward` (`shared/transformer.asm:373-844`)**

Follow the same per-layer sequence: RMSNorm ×3 → `tp_matmul_q8_0(Q,K,V)` → per-head QK norm → `compute_rope_cs` and `rope_apply_avx2` → head-major KV store → `tp_gqa_attn` → `tp_matmul_q8_0(o)` + `vec_add` → norm → `tp_matmul_q8_0(gate,up)` → `silu_mul` → `tp_matmul_q8_0(down)` + `vec_add`; final norm and tied LM-head GEMV for `151936×1024` when `compute_logits!=0`. Keep all `CTX_*` accesses and the `1/sqrt(head_dim)` constant identical. Port `gqa_attn_range` from `:845-980` using `dot_f32_avx2`, `softmax_avx2` and `saxpy_f32_avx2` already ported in Task 3.

- [ ] **Step 2: Port `main.S` (`01-qwen3-inference/main.asm:41-1029`)**

AArch64 `_start` receives `x0=argc`, `x1=argv`; keep SP 16-byte aligned. Preserve defaults (128 tokens, 32 threads, ctx 2048, temp 0, topp 0.95, seed 42) and all flag strings at `main.asm:940-955`. Port `run_tokens`, `read_stdin_line`, `pick_next_token`, `write_tok_csv_stderr` and the `--chat` commands (`/quit /exit exit /clear /new /reset /think /nothink`) with identical output text and stats formatting.

- [ ] **Step 3: Complete Makefile targets**

```
arm64: $(ARM64_BUILD)/main.o $(ARM64_BUILD)/syscalls.o $(ARM64_BUILD)/math.o \
       $(ARM64_BUILD)/matmul.o $(ARM64_BUILD)/threads.o $(ARM64_BUILD)/tokenizer.o \
       $(ARM64_BUILD)/transformer.o
	$(AARCH64_LD) $^ -o build/asm-llm-aarch64

arm64-check: arm64 arm64-test-math arm64-test-threads arm64-test-model
	ls -la build/asm-llm-aarch64 build/test_math_aarch64
	file build/asm-llm-aarch64
	readelf -d build/asm-llm-aarch64 || true
```

Add `arm64`, `arm64-test-math`, `arm64-test-threads`, `arm64-test-model`, `arm64-check` to `.PHONY`.

- [ ] **Step 4: Build x86 oracle and native binary**

Run: `make arm64-check FAST_Q8=1 && make inference FAST_Q8=1`
Expected: no dynamic section for `build/asm-llm-aarch64`; all four unit/smoke checks pass; x86 `build/asm-llm` exists at 14,712 B.

- [ ] **Step 5: Byte-exact single-shot comparison**

Run:

```
./build/asm-llm-aarch64 -m models/qwen3-0.6b-q8_0.asmbin -p "Hello, who are you?" -n 8 -t 1 --tokens > /tmp/arm64.tokens
./build/asm-llm         -m models/qwen3-0.6b-q8_0.asmbin -p "Hello, who are you?" -n 8 -t 1 --tokens > /tmp/x86.tokens
cmp /tmp/arm64.tokens /tmp/x86.tokens
```

Expected: `cmp` exits 0 and both files contain the same 8 token IDs.

- [ ] **Step 6: Reference verification and chat parity**

Run:

```
python3 scripts/verify_ref.py --model models/qwen3-0.6b-q8_0.asmbin \
  --ref-dir models/qwen3-0.6b-bf16 --compare-asm build/asm-llm-aarch64 --threads 1
python3 scripts/verify_ref.py --model models/qwen3-0.6b-q8_0.asmbin \
  --ref-dir models/qwen3-0.6b-bf16 --compare-asm build/asm-llm-aarch64 --threads 16
printf 'Hello\n/quit\n' | ./build/asm-llm-aarch64 -m models/qwen3-0.6b-q8_0.asmbin --chat -t 1 > /tmp/arm64.chat
printf 'Hello\n/quit\n' | ./build/asm-llm         -m models/qwen3-0.6b-q8_0.asmbin --chat -t 1 > /tmp/x86.chat
cmp /tmp/arm64.chat /tmp/x86.chat
```

Expected: 34/34 tokenizer match, 64/64 exact greedy tokens, cosine ≈0.9996517 vs PyTorch FP32, identical results at 1 and 16 threads; `cmp` exits 0 for chat. Reference numbers are in `01-qwen3-inference/README.md:165-182`.

- [ ] **Step 7: Commit**

```bash
git add Makefile aarch64/transformer.S aarch64/main.S
git commit -m "feat(aarch64): native Phase 1 engine with x86 parity"
```

---

## Self-Review

- **Spec coverage:** syscall remap and STAT_SIZE → Task 1; math kernels → Task 2; Q8 parity kernel → Task 3; AArch64 memory ordering/thread pool → Task 4; tokenizer/model/context → Task 5; transformer/CLI/REPL and all verification stages → Task 6. Optional `i8mm`/SVE2 is explicitly deferred in the spec and absent here.
- **Placeholder scan:** no TBD/TODO markers or "similar to" steps; every code step contains exact instructions, file paths, commands and expected output.
- **Type consistency:** symbol names and register contracts are identical across Interfaces blocks (`sys_write_all`, `matmul_q8_0_range`, `tp_matmul_q8_0`, `model_init`, `transformer_forward`, `gqa_attn_range`); `g_ctx` offsets come from the single copied `constants.inc`.
