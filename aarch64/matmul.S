// ============================================================================
// matmul.S — High-throughput NEON Q8_0 matmul kernels (zero libc)
// AArch64 port of shared/matmul.asm, FAST_Q8=1 only. Bit-exact with x86:
//   - vpmaddubsw+vpmaddwd emulated integer-exactly via smull/smull2 -> addp
//     -> saddlp (identical 4-consecutive-product s32 grouping, no saturation
//     possible since |q|<=127 and w in [-127,127])
//   - vcvtps2dq == fcvtns (round-nearest-even)
//   - vcvtph2ps == fcvtl (exact widening)
//   - 4 ymm accumulators emulated as 8 v.4s lo/hi pairs; identical reduction
//
// Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
//   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
//     row_stride = K + (K >> 4); [row+K]: K/32 fp16 block scales
//   v1 (FP32 scales, legacy):
//     row_stride = K + (K >> 3); [row+K]: K/32 fp32 block scales
//
// Functions:
//   matmul_set_fp16   : (x0 = is_fp16)
//   quantize_x_q8_0   : (x0 = const float *x, x1 = K)
//   dequant_row_q8_0  : (x0 = row_ptr, x1 = out, x2 = K)
//   matmul_q8_0_range : (x0 = W, x1 = x, x2 = out, x3 = K, x4 = r0, x5 = r1)
//   dot_f32_avx2      : (x0 = a, x1 = b, x2 = n) -> s0
//   saxpy_f32_avx2    : (x0 = dst, x1 = src, x2 = n, s0 = alpha)
// ============================================================================

.include "constants.inc"

.equ Q8_MAX_K, 16384

.section .text

.global matmul_set_fp16
.global quantize_x_q8_0
.global dequant_row_q8_0
.global matmul_q8_0_range
.global dot_f32_avx2
.global saxpy_f32_avx2
.global q8_xq
.global q8_xs

// ----------------------------------------------------------------------------
// One 16-byte chunk of the INT8xINT8 GEMV: exact vpsignb + vpmaddubsw +
// vpmaddwd(ones) + vcvtdq2ps + vfmadd231ps emulation.
// In:  x11 = q ptr (post-inc), x12 = w ptr (post-inc), v12 = 4 scale products
//      \acc = accumulator v.4s, \sel = scale lane index
// ----------------------------------------------------------------------------
.macro Q8CHUNK acc, sel
    ld1     {v4.16b}, [x11], #16    // q (int8, in [-127,127])
    ld1     {v21.16b}, [x12], #16   // w (int8)
    abs     v5.16b, v4.16b          // |q|
    cmlt    v6.16b, v4.16b, #0      // q < 0
    cmeq    v7.16b, v4.16b, #0      // q == 0
    neg     v22.16b, v21.16b
    bsl     v6.16b, v22.16b, v21.16b    // vpsignb(w, q): q<0 -> -w else w
    bic     v21.16b, v6.16b, v7.16b             //               q==0 -> 0
    smull   v23.8h, v5.8b, v21.8b   // p[0..7]  = |q|*w' (s16, exact)
    smull2  v24.8h, v5.16b, v21.16b // p[8..15]
    addp    v23.8h, v23.8h, v24.8h  // r[i] = p[2i]+p[2i+1]  (== vpmaddubsw)
    saddlp  v25.4s, v23.8h          // s32[j] = r[2j]+r[2j+1] (== vpmaddwd)
    scvtf   v25.4s, v25.4s          // exact (|s32| < 2^24)
    dup     v8.4s, v12.s[\sel]
    fmla    \acc, v25.4s, v8.4s     // acc += val * scale (fused)
.endm

// Tail-block chunk: scale already broadcast in v8.
.macro Q8TAILCHUNK acc
    ld1     {v4.16b}, [x11], #16
    ld1     {v21.16b}, [x12], #16
    abs     v5.16b, v4.16b
    cmlt    v6.16b, v4.16b, #0
    cmeq    v7.16b, v4.16b, #0
    neg     v22.16b, v21.16b
    bsl     v6.16b, v22.16b, v21.16b
    bic     v21.16b, v6.16b, v7.16b
    smull   v23.8h, v5.8b, v21.8b
    smull2  v24.8h, v5.16b, v21.16b
    addp    v23.8h, v23.8h, v24.8h
    saddlp  v25.4s, v23.8h
    scvtf   v25.4s, v25.4s
    fmla    \acc, v25.4s, v8.4s
.endm

// 1-row x 4-block (128 bytes) body. Accumulators: v0/v16 (blk0 lo/hi),
// v1/v17 (blk1), v2/v18 (blk2), v3/v19 (blk3). v12 = 4 scale products.
.macro INT8_1ROW_4BLK
    add     x13, x21, x22
    prfm    pldl1keep, [x13]        // monotonic next-row scale prefetch
    prfm    pldl1keep, [x13, #64]
    add     x11, x9, x22            // q ptr
    add     x12, x19, x22           // w ptr
    Q8CHUNK v0.4s, 0
    Q8CHUNK v16.4s, 0
    Q8CHUNK v1.4s, 1
    Q8CHUNK v17.4s, 1
    Q8CHUNK v2.4s, 2
    Q8CHUNK v18.4s, 2
    Q8CHUNK v3.4s, 3
    Q8CHUNK v19.4s, 3
.endm

// Final accumulator reduction == x86 vaddps/vhaddps/vextractf128/vaddss chain.
.macro Q8_REDUCE
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v16.4s, v16.4s, v18.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   v16.4s, v16.4s, v16.4s
    fadd    s0, s0, s16             // vaddss xmm0, xmm0, xmm1
.endm

// ----------------------------------------------------------------------------
// void matmul_set_fp16(uint64 is_fp16)
// ----------------------------------------------------------------------------
matmul_set_fp16:
    cmp     x0, #0
    cset    w9, ne
    adr     x10, g_fp16_scales
    str     w9, [x10]
    ret

// ----------------------------------------------------------------------------
// void dequant_row_q8_0(x0=row_ptr, x1=out, x2=K)   (K multiple of 32)
// ----------------------------------------------------------------------------
dequant_row_q8_0:
    add     x8, x0, x2              // scales_ptr = row_ptr + K
    lsr     x9, x2, #5              // nb = K / 32
    adr     x10, g_fp16_scales
    ldr     w10, [x10]
    mov     x11, xzr                // b = 0
.Ldq_lp:
    cmp     x11, x9
    b.hs    .Ldq_done
    cbz     w10, .Ldq_sc_f32
    ldrh    w12, [x8, x11, lsl #1]  // v2 fp16 scale[b]
    fmov    s4, w12
    fcvt    s4, h4
    b       .Ldq_sc_ok
.Ldq_sc_f32:
    ldr     s4, [x8, x11, lsl #2]   // v1 fp32 scale[b]
.Ldq_sc_ok:
    dup     v4.4s, v4.s[0]
    add     x12, x0, x11, lsl #5    // q ptr = row + b*32
    add     x13, x1, x11, lsl #7    // out ptr = out + b*128
    ldr     d0, [x12]
    sxtl    v0.8h, v0.8b
    sxtl    v2.4s, v0.4h
    sxtl2   v3.4s, v0.8h
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v4.4s
    str     q2, [x13]
    str     q3, [x13, #16]
    ldr     d0, [x12, #8]
    sxtl    v0.8h, v0.8b
    sxtl    v2.4s, v0.4h
    sxtl2   v3.4s, v0.8h
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v4.4s
    str     q2, [x13, #32]
    str     q3, [x13, #48]
    ldr     d0, [x12, #16]
    sxtl    v0.8h, v0.8b
    sxtl    v2.4s, v0.4h
    sxtl2   v3.4s, v0.8h
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v4.4s
    str     q2, [x13, #64]
    str     q3, [x13, #80]
    ldr     d0, [x12, #24]
    sxtl    v0.8h, v0.8b
    sxtl    v2.4s, v0.4h
    sxtl2   v3.4s, v0.8h
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v4.4s
    str     q2, [x13, #96]
    str     q3, [x13, #112]
    add     x11, x11, #1
    b       .Ldq_lp
.Ldq_done:
    ret

// ----------------------------------------------------------------------------
// void quantize_x_q8_0(x0=x, x1=K)   (K multiple of 32, <= Q8_MAX_K)
// Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
//   q8_xq[0..K-1]  : int8 in [-127, 127]
//   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
// ----------------------------------------------------------------------------
quantize_x_q8_0:
    lsr     x9, x1, #5              // nb = K / 32
    adr     x10, q8_xq
    adr     x11, q8_xs
    ldr     s12, q8_abs_mask
    dup     v12.4s, v12.s[0]        // 0x7FFFFFFF
    ldr     s13, q8_inv_127         // 1.0f / 127.0f
    ldr     s14, q8_f127            // 127.0f
    fmov    s15, wzr                // 0.0f
    mov     w12, #-127
    dup     v10.16b, w12            // -127 clamp

    mov     x13, xzr                // b = 0
    mov     x14, xzr                // x byte offset (b * 128)
    mov     x15, xzr                // xq byte offset (b * 32)
.Lq_lp:
    cmp     x13, x9
    b.hs    .Lq_done
    add     x16, x0, x14
    ldr     q0, [x16]
    ldr     q1, [x16, #16]
    ldr     q2, [x16, #32]
    ldr     q3, [x16, #48]
    ldr     q4, [x16, #64]
    ldr     q5, [x16, #80]
    ldr     q6, [x16, #96]
    ldr     q7, [x16, #112]

    and     v16.16b, v0.16b, v12.16b
    and     v17.16b, v1.16b, v12.16b
    and     v18.16b, v2.16b, v12.16b
    and     v19.16b, v3.16b, v12.16b
    and     v20.16b, v4.16b, v12.16b
    and     v21.16b, v5.16b, v12.16b
    and     v22.16b, v6.16b, v12.16b
    and     v23.16b, v7.16b, v12.16b
    // max reduction (max is exact; order-independent)
    fmax    v16.4s, v16.4s, v17.4s
    fmax    v18.4s, v18.4s, v19.4s
    fmax    v20.4s, v20.4s, v21.4s
    fmax    v22.4s, v22.4s, v23.4s
    fmax    v16.4s, v16.4s, v18.4s
    fmax    v20.4s, v20.4s, v22.4s
    fmax    v16.4s, v16.4s, v20.4s
    fmaxp   v16.4s, v16.4s, v16.4s
    fmaxp   v16.4s, v16.4s, v16.4s  // s16 = max_abs

    fmul    s8, s16, s13            // scale_x = max_abs * (1/127)
    str     s8, [x11, x13, lsl #2]

    fmov    s8, wzr                 // inv_scale = 0.0f if max_abs == 0
    fcmp    s16, s15
    b.le    .Lq_inv_ok
    fdiv    s8, s14, s16            // inv_scale = 127.0f / max_abs
.Lq_inv_ok:
    dup     v9.4s, v8.s[0]

    fmul    v0.4s, v0.4s, v9.4s
    fmul    v1.4s, v1.4s, v9.4s
    fmul    v2.4s, v2.4s, v9.4s
    fmul    v3.4s, v3.4s, v9.4s
    fmul    v4.4s, v4.4s, v9.4s
    fmul    v5.4s, v5.4s, v9.4s
    fmul    v6.4s, v6.4s, v9.4s
    fmul    v7.4s, v7.4s, v9.4s

    fcvtns  v0.4s, v0.4s            // == vcvtps2dq (round-nearest-even)
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    fcvtns  v6.4s, v6.4s
    fcvtns  v7.4s, v7.4s

    // Narrow int32 -> int16 -> int8 (saturating, linear order) == vpackssdw/
    // vpacksswb + vpermd, then clamp >= -127 == vpmaxsb
    sqxtn   v16.4h, v0.4s
    sqxtn2  v16.8h, v1.4s
    sqxtn   v17.4h, v2.4s
    sqxtn2  v17.8h, v3.4s
    sqxtn   v18.4h, v4.4s
    sqxtn2  v18.8h, v5.4s
    sqxtn   v19.4h, v6.4s
    sqxtn2  v19.8h, v7.4s
    sqxtn   v20.8b, v16.8h
    sqxtn2  v20.16b, v17.8h
    sqxtn   v21.8b, v18.8h
    sqxtn2  v21.16b, v19.8h
    smax    v20.16b, v20.16b, v10.16b
    smax    v21.16b, v21.16b, v10.16b

    add     x16, x10, x15
    str     q20, [x16]              // q8_xq[b*32 .. b*32+31]
    str     q21, [x16, #16]

    add     x14, x14, #128
    add     x15, x15, #32
    add     x13, x13, #1
    b       .Lq_lp
.Lq_done:
    ret

// ----------------------------------------------------------------------------
// void matmul_q8_0_range(x0=W, x1=x, x2=out, x3=K, x4=r0, x5=r1)
// FAST_Q8=1: 1-row sequential 4-block (128B) unrolled INT8xINT8 kernel with
// monotonic next-row software prefetch. 100% bit-for-bit identical per row
// for ANY partitioning (1T..64T), and bit-exact with the x86 FAST_Q8=1 build.
// ----------------------------------------------------------------------------
matmul_q8_0_range:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]

    sub     x25, x5, x4             // rows_left = r1 - r0
    cmp     x25, #0
    b.le    .Lmm_exit

    add     x24, x2, x4, lsl #2     // out_ptr = out + r0 * 4
    adr     x9, q8_xq
    adr     x10, q8_xs
    mov     x26, x3                 // K
    and     x27, x3, #-128          // K_128 = K & ~127

    adr     x11, g_fp16_scales
    ldr     w11, [x11]
    cbnz    w11, .Lmm_fast_fp16

    // ========================================================================
    // FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    // ========================================================================
    lsr     x28, x26, #3
    add     x28, x28, x26           // row_stride
    mul     x19, x4, x28
    add     x19, x19, x0            // w_cur = W + r0 * row_stride

.Lmm_row_f32:
    add     x20, x19, x28           // w_next
    add     x21, x19, x26           // s_cur (fp32)

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    mov     x22, xzr                // b_q: 0, 128, ...
    mov     x23, xzr                // b_s: 0, 16, ... (fp32 scale & xs offset)
    cbz     x27, .Lmm_tail_f32

.Lmm_blk4_f32:
    ldr     q12, [x21, x23]         // 4x fp32 scale_w
    ldr     q13, [x10, x23]         // 4x fp32 scale_x
    fmul    v12.4s, v12.4s, v13.4s  // 4 scale products

    INT8_1ROW_4BLK

    add     x22, x22, #128
    add     x23, x23, #16
    cmp     x22, x27
    b.lo    .Lmm_blk4_f32

.Lmm_tail_f32:
    cmp     x22, x26
    b.hs    .Lmm_red_f32
    ldr     s8, [x21, x23]
    ldr     s13, [x10, x23]
    fmul    s8, s8, s13
    dup     v8.4s, v8.s[0]
    add     x11, x9, x22
    add     x12, x19, x22
    Q8TAILCHUNK v0.4s
    Q8TAILCHUNK v16.4s
    add     x22, x22, #32
    add     x23, x23, #4
    b       .Lmm_tail_f32

.Lmm_red_f32:
    Q8_REDUCE
    str     s0, [x24]
    add     x24, x24, #4
    mov     x19, x20
    subs    x25, x25, #1
    b.ne    .Lmm_row_f32
    b       .Lmm_exit

    // ========================================================================
    // FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
    // ========================================================================
.Lmm_fast_fp16:
    lsr     x28, x26, #4
    add     x28, x28, x26           // row_stride
    mul     x19, x4, x28
    add     x19, x19, x0            // w_cur = W + r0 * row_stride

.Lmm_row_f16:
    add     x20, x19, x28           // w_next
    add     x21, x19, x26           // s_cur (fp16)

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    mov     x22, xzr                // b_q: 0, 128, ...
    mov     x23, xzr                // b_s: 0, 8, ... (fp16 scale offset; xs = b_s*2)
    cbz     x27, .Lmm_tail_f16

.Lmm_blk4_f16:
    add     x11, x21, x23
    ld1     {v12.4h}, [x11]         // 4x fp16 scale_w
    fcvtl   v12.4s, v12.4h          // -> 4x fp32 (exact, == vcvtph2ps)
    add     x11, x10, x23, lsl #1
    ldr     q13, [x11]              // 4x fp32 scale_x
    fmul    v12.4s, v12.4s, v13.4s  // 4 scale products

    INT8_1ROW_4BLK

    add     x22, x22, #128
    add     x23, x23, #8
    cmp     x22, x27
    b.lo    .Lmm_blk4_f16

.Lmm_tail_f16:
    cmp     x22, x26
    b.hs    .Lmm_red_f16
    ldrh    w11, [x21, x23]
    fmov    s8, w11
    fcvt    s8, h8
    add     x11, x10, x23, lsl #1
    ldr     s13, [x11]
    fmul    s8, s8, s13
    dup     v8.4s, v8.s[0]
    add     x11, x9, x22
    add     x12, x19, x22
    Q8TAILCHUNK v0.4s
    Q8TAILCHUNK v16.4s
    add     x22, x22, #32
    add     x23, x23, #2
    b       .Lmm_tail_f16

.Lmm_red_f16:
    Q8_REDUCE
    str     s0, [x24]
    add     x24, x24, #4
    mov     x19, x20
    subs    x25, x25, #1
    b.ne    .Lmm_row_f16

.Lmm_exit:
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ----------------------------------------------------------------------------
// float dot_f32_avx2(x0=a, x1=b, x2=n) -> s0   (n multiple of 32)
// ----------------------------------------------------------------------------
dot_f32_avx2:
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    lsl     x2, x2, #2
    mov     x8, xzr
.Ldot_lp:
    cmp     x8, x2
    b.hs    .Ldot_red
    add     x9, x0, x8
    add     x10, x1, x8
    ldr     q4, [x9]
    ldr     q5, [x9, #16]
    ldr     q6, [x9, #32]
    ldr     q7, [x9, #48]
    ldr     q20, [x10]
    ldr     q21, [x10, #16]
    ldr     q22, [x10, #32]
    ldr     q23, [x10, #48]
    fmla    v0.4s, v4.4s, v20.4s
    fmla    v16.4s, v5.4s, v21.4s
    fmla    v1.4s, v6.4s, v22.4s
    fmla    v17.4s, v7.4s, v23.4s
    ldr     q4, [x9, #64]
    ldr     q5, [x9, #80]
    ldr     q6, [x9, #96]
    ldr     q7, [x9, #112]
    ldr     q20, [x10, #64]
    ldr     q21, [x10, #80]
    ldr     q22, [x10, #96]
    ldr     q23, [x10, #112]
    fmla    v2.4s, v4.4s, v20.4s
    fmla    v18.4s, v5.4s, v21.4s
    fmla    v3.4s, v6.4s, v22.4s
    fmla    v19.4s, v7.4s, v23.4s
    add     x8, x8, #128
    b       .Ldot_lp
.Ldot_red:
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v16.4s, v16.4s, v18.4s
    fadd    v0.4s, v0.4s, v16.4s    // vextractf128 + vaddps
    faddp   v0.4s, v0.4s, v0.4s     // vhaddps x2
    faddp   v0.4s, v0.4s, v0.4s
    ret

// ----------------------------------------------------------------------------
// void saxpy_f32_avx2(x0=dst, x1=src, x2=n, s0=alpha)   (n multiple of 32)
// dst[i] += alpha * src[i]
// ----------------------------------------------------------------------------
saxpy_f32_avx2:
    dup     v0.4s, v0.s[0]
    lsl     x2, x2, #2
    mov     x8, xzr
.Lsax_lp:
    cmp     x8, x2
    b.hs    .Lsax_done
    add     x9, x0, x8
    add     x10, x1, x8
    ldr     q1, [x9]
    ldr     q2, [x9, #16]
    ldr     q3, [x9, #32]
    ldr     q4, [x9, #48]
    ldr     q5, [x10]
    ldr     q6, [x10, #16]
    ldr     q7, [x10, #32]
    ldr     q20, [x10, #48]
    fmla    v1.4s, v0.4s, v5.4s
    fmla    v2.4s, v0.4s, v6.4s
    fmla    v3.4s, v0.4s, v7.4s
    fmla    v4.4s, v0.4s, v20.4s
    str     q1, [x9]
    str     q2, [x9, #16]
    str     q3, [x9, #32]
    str     q4, [x9, #48]
    add     x8, x8, #64
    b       .Lsax_lp
.Lsax_done:
    ret

// ============================================================================
.section .rodata
.balign 4
q8_abs_mask:  .word 0x7FFFFFFF
q8_f127:      .word 0x42FE0000      // 127.0f
q8_inv_127:   .word 0x3C010204      // 1.0f / 127.0f

.section .bss
.balign 64
g_fp16_scales: .skip 4
.balign 64
q8_xq:        .skip Q8_MAX_K
.balign 64
q8_xs:        .skip (Q8_MAX_K / 32) * 4
