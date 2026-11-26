// ============================================================================
// matmul.S - Native AArch64/NEON Q8_0 kernels (FAST_Q8=1 parity path)
//
// One-for-one port of shared/matmul.asm.  Both v1 (FP32 scales) and v2
// (FP16 scales) paths are implemented.  Accumulator order, scale products and
// integer dot translation follow the x86 AVX2 source so scripts/test_math.py
// thresholds hold bit-for-bit where possible.
// ============================================================================
    .include "constants.inc"

    .equ Q8_MAX_K, 16384

    .text
    .global matmul_set_fp16
    .global dequant_row_q8_0
    .global quantize_x_q8_0
    .global matmul_q8_0_range
    .global dot_f32_avx2
    .global saxpy_f32_avx2

// ----------------------------------------------------------------------------
// void matmul_set_fp16(uint64 is_fp16)
// ----------------------------------------------------------------------------
matmul_set_fp16:
    mov     w9, #0
    cbz     x0, .Lset_store
    mov     w9, #1
.Lset_store:
    adrp    x10, g_fp16_scales
    add     x10, x10, :lo12:g_fp16_scales
    str     w9, [x10]
    ret

// ----------------------------------------------------------------------------
// void dequant_row_q8_0(const void *row, float *out, uint64 K)
// ----------------------------------------------------------------------------
dequant_row_q8_0:
    add     x8, x0, x2                  // scales_ptr = row + K
    lsr     x9, x2, #5                  // nb = K / 32
    adrp    x10, g_fp16_scales
    add     x10, x10, :lo12:g_fp16_scales
    ldr     w10, [x10]
    mov     x11, #0                     // block index
.Ldeq_lp:
    cmp     x11, x9
    b.hs    .Ldeq_done
    cbz     w10, .Ldeq_f32
    ldrh    w9, [x8, x11, lsl #1]
    dup     v9.4h, w9                   // scalar FP16 unsupported: use NEON
    fcvtl   v9.4s, v9.4h
    b       .Ldeq_scale
.Ldeq_f32:
    ldr     s9, [x8, x11, lsl #2]
.Ldeq_scale:
    dup     v4.4s, v9.s[0]

    lsl     x12, x11, #5                // q byte offset
    lsl     x13, x11, #7                // out byte offset
    add     x14, x0, x12
    ldr     q16, [x14]
    ldr     q17, [x14, #16]
    sxtl    v5.8h, v16.8b               // bytes 0..7  -> 8 int16
    sxtl2   v6.8h, v16.16b              // bytes 8..15 -> 8 int16
    sxtl    v10.8h, v17.8b              // bytes 16..23
    sxtl2   v11.8h, v17.16b             // bytes 24..31
    sxtl    v0.4s, v5.4h
    sxtl2   v1.4s, v5.8h
    sxtl    v2.4s, v6.4h
    sxtl2   v3.4s, v6.8h
    sxtl    v12.4s, v10.4h
    sxtl2   v13.4s, v10.8h
    sxtl    v14.4s, v11.4h
    sxtl2   v15.4s, v11.8h
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    scvtf   v12.4s, v12.4s
    scvtf   v13.4s, v13.4s
    scvtf   v14.4s, v14.4s
    scvtf   v15.4s, v15.4s
    fmul    v0.4s, v0.4s, v4.4s
    fmul    v1.4s, v1.4s, v4.4s
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v4.4s
    fmul    v12.4s, v12.4s, v4.4s
    fmul    v13.4s, v13.4s, v4.4s
    fmul    v14.4s, v14.4s, v4.4s
    fmul    v15.4s, v15.4s, v4.4s
    add     x15, x1, x13
    str     q0, [x15], #16
    str     q1, [x15], #16
    str     q2, [x15], #16
    str     q3, [x15], #16
    str     q12, [x15], #16
    str     q13, [x15], #16
    str     q14, [x15], #16
    str     q15, [x15]
    add     x11, x11, #1
    b       .Ldeq_lp
.Ldeq_done:
    ret

// ----------------------------------------------------------------------------
// void quantize_x_q8_0(const float *x, uint64 K)
// ----------------------------------------------------------------------------
quantize_x_q8_0:
    lsr     x9, x1, #5                  // nb
    adrp    x10, q8_xq
    add     x10, x10, :lo12:q8_xq
    adrp    x11, q8_xs
    add     x11, x11, :lo12:q8_xs
    ldr     s13, q8_inv_127
    ldr     s14, q8_f127
    fmov    s15, wzr
    ldr     s31, q8_min_i8
    dup     v31.16b, v31.b[0]           // -127 clamp mask

    mov     x12, #0                     // block index
    mov     x13, #0                     // x byte offset
    mov     x14, #0                     // q byte offset
.Lq_lp:
    cmp     x12, x9
    b.hs    .Lq_done

    add     x15, x0, x13
    ldr     q0, [x15], #16
    ldr     q16, [x15], #16
    ldr     q1, [x15], #16
    ldr     q17, [x15], #16
    ldr     q2, [x15], #16
    ldr     q18, [x15], #16
    ldr     q3, [x15], #16
    ldr     q19, [x15], #16

    // lane-wise |x| maxima across the 32 floats
    fabs    v4.4s, v0.4s
    fabs    v5.4s, v1.4s
    fabs    v6.4s, v2.4s
    fabs    v7.4s, v3.4s
    fabs    v20.4s, v16.4s
    fabs    v21.4s, v17.4s
    fabs    v22.4s, v18.4s
    fabs    v23.4s, v19.4s
    fmax    v4.4s, v4.4s, v5.4s
    fmax    v6.4s, v6.4s, v7.4s
    fmax    v20.4s, v20.4s, v21.4s
    fmax    v22.4s, v22.4s, v23.4s
    fmax    v4.4s, v4.4s, v6.4s
    fmax    v20.4s, v20.4s, v22.4s
    fmax    v4.4s, v4.4s, v20.4s

    // horizontal max (equivalent to vextractf128 + vshufps chain)
    ext     v24.16b, v4.16b, v4.16b, #8
    fmax    v4.4s, v4.4s, v24.4s
    dup     v24.4s, v4.s[1]
    fmax    s4, s4, s24                // s4 = max_abs

    fmul    s5, s4, s13                 // scale_x = max_abs / 127
    str     s5, [x11, x12, lsl #2]

    fmov    s6, wzr
    fcmp    s4, s15
    b.ls    .Lq_inv_ok
    fdiv    s6, s14, s4                 // inv_scale = 127 / max_abs
.Lq_inv_ok:
    dup     v6.4s, v6.s[0]

    fmul    v0.4s, v0.4s, v6.4s
    fmul    v16.4s, v16.4s, v6.4s
    fmul    v1.4s, v1.4s, v6.4s
    fmul    v17.4s, v17.4s, v6.4s
    fmul    v2.4s, v2.4s, v6.4s
    fmul    v18.4s, v18.4s, v6.4s
    fmul    v3.4s, v3.4s, v6.4s
    fmul    v19.4s, v19.4s, v6.4s

    // x86 vcvtps2dq uses round-to-nearest-even
    fcvtns  v0.4s, v0.4s
    fcvtns  v16.4s, v16.4s
    fcvtns  v1.4s, v1.4s
    fcvtns  v17.4s, v17.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v18.4s, v18.4s
    fcvtns  v3.4s, v3.4s
    fcvtns  v19.4s, v19.4s

    sqxtn   v24.4h, v0.4s
    sqxtn2  v24.8h, v16.4s
    sqxtn   v25.4h, v1.4s
    sqxtn2  v25.8h, v17.4s
    sqxtn   v26.4h, v2.4s
    sqxtn2  v26.8h, v18.4s
    sqxtn   v27.4h, v3.4s
    sqxtn2  v27.8h, v19.4s
    sqxtn   v28.8b, v24.8h
    sqxtn2  v28.16b, v25.8h
    sqxtn   v29.8b, v26.8h
    sqxtn2  v29.16b, v27.8h

    smax    v28.16b, v28.16b, v31.16b   // clamp >= -127
    smax    v29.16b, v29.16b, v31.16b
    add     x15, x10, x14
    str     q28, [x15], #16
    str     q29, [x15]

    add     x13, x13, #128
    add     x14, x14, #32
    add     x12, x12, #1
    b       .Lq_lp
.Lq_done:
    ret

// ----------------------------------------------------------------------------
// DOT32: one 32-byte Q8 block -> 8 FP32 lanes in ACCLO/ACCHI.
//   QOFF/WOFF are byte offsets from q8_xq (x21) and current row (x23).
//   SCALE is a 4-lane FP32 vector holding the scale product (already
//   duplicated across the four lanes).
// Translation of vpabsb + vpsignb + vpmaddubsw + vpmaddwd + vcvtdq2ps +
// vfmadd231ps, preserving the x86 integer reduction order.
// ----------------------------------------------------------------------------
.macro DOT32 QOFF, WOFF, ACCLO, ACCHI, SCALE
    add     x27, x21, x25              // dynamic 128-byte block base
    add     x28, x23, x25
    ldr     q16, [x27, #\QOFF]
    ldr     q17, [x27, #(\QOFF+16)]
    abs     v18.16b, v16.16b
    abs     v19.16b, v17.16b
    ldr     q20, [x28, #\WOFF]
    ldr     q21, [x28, #(\WOFF+16)]

    // half A: apply sign(q) to w
    cmlt    v22.16b, v16.16b, #0
    cmeq    v23.16b, v16.16b, #0
    neg     v24.16b, v20.16b
    bsl     v22.16b, v24.16b, v20.16b
    bic     v20.16b, v22.16b, v23.16b
    // half B
    cmlt    v22.16b, v17.16b, #0
    cmeq    v23.16b, v17.16b, #0
    neg     v24.16b, v21.16b
    bsl     v22.16b, v24.16b, v21.16b
    bic     v21.16b, v22.16b, v23.16b

    // vpmaddubsw + vpmaddwd for half A:
    // x86 first forms 8 adjacent-pair i16 sums from the 16 bytes, then adds
    // adjacent pairs of those into 4 i32 lanes.  Mirror that grouping:
    // smull/smull2 -> 8 products per 8-byte half, saddlp -> 4 pair sums per
    // half (i32), addp -> bytes 0..3 / 4..7 and 8..11 / 12..15, then combine.
    smull   v24.8h, v18.8b, v20.8b
    smull2  v25.8h, v18.16b, v20.16b
    saddlp  v24.4s, v24.8h
    saddlp  v25.4s, v25.8h
    addp    v24.4s, v24.4s, v24.4s
    addp    v25.4s, v25.4s, v25.4s
    ins     v24.s[2], v25.s[0]
    ins     v24.s[3], v25.s[1]
    scvtf   v24.4s, v24.4s
    fmla    \ACCLO\().4s, v24.4s, \SCALE\().4s

    // half B
    smull   v24.8h, v19.8b, v21.8b
    smull2  v25.8h, v19.16b, v21.16b
    saddlp  v24.4s, v24.8h
    saddlp  v25.4s, v25.8h
    addp    v24.4s, v24.4s, v24.4s
    addp    v25.4s, v25.4s, v25.4s
    ins     v24.s[2], v25.s[0]
    ins     v24.s[3], v25.s[1]
    scvtf   v24.4s, v24.4s
    fmla    \ACCHI\().4s, v24.4s, \SCALE\().4s
.endm

.macro DOT32_DYN ACCLO, ACCHI, SCALE
// x25 = dynamic byte offset into q8_xq (x21) and current row (x23)
    add     x27, x21, x25              // q ptr
    add     x28, x23, x25              // w ptr
    ldr     q16, [x27]
    ldr     q17, [x27, #16]
    abs     v18.16b, v16.16b
    abs     v19.16b, v17.16b
    ldr     q20, [x28]
    ldr     q21, [x28, #16]

    // half A: apply sign(q) to w
    cmlt    v22.16b, v16.16b, #0
    cmeq    v23.16b, v16.16b, #0
    neg     v24.16b, v20.16b
    bsl     v22.16b, v24.16b, v20.16b
    bic     v20.16b, v22.16b, v23.16b
    // half B
    cmlt    v22.16b, v17.16b, #0
    cmeq    v23.16b, v17.16b, #0
    neg     v24.16b, v21.16b
    bsl     v22.16b, v24.16b, v21.16b
    bic     v21.16b, v22.16b, v23.16b

    // vpmaddubsw + vpmaddwd for half A:
    // x86 first forms 8 adjacent-pair i16 sums from the 16 bytes, then adds
    // adjacent pairs of those into 4 i32 lanes.  Mirror that grouping:
    // smull/smull2 -> 8 products per 8-byte half, saddlp -> 4 pair sums per
    // half (i32), addp -> bytes 0..3 / 4..7 and 8..11 / 12..15, then combine.
    smull   v24.8h, v18.8b, v20.8b
    smull2  v25.8h, v18.16b, v20.16b
    saddlp  v24.4s, v24.8h
    saddlp  v25.4s, v25.8h
    addp    v24.4s, v24.4s, v24.4s
    addp    v25.4s, v25.4s, v25.4s
    ins     v24.s[2], v25.s[0]
    ins     v24.s[3], v25.s[1]
    scvtf   v24.4s, v24.4s
    fmla    \ACCLO\().4s, v24.4s, \SCALE\().4s

    // half B
    smull   v24.8h, v19.8b, v21.8b
    smull2  v25.8h, v19.16b, v21.16b
    saddlp  v24.4s, v24.8h
    saddlp  v25.4s, v25.8h
    addp    v24.4s, v24.4s, v24.4s
    addp    v25.4s, v25.4s, v25.4s
    ins     v24.s[2], v25.s[0]
    ins     v24.s[3], v25.s[1]
    scvtf   v24.4s, v24.4s
    fmla    \ACCHI\().4s, v24.4s, \SCALE\().4s
.endm

// ----------------------------------------------------------------------------
// void matmul_q8_0_range(W, x, out, K, r0, r1)
// x0=W  x1=x (unused)  x2=out  x3=K  x4=r0  x5=r1
// ----------------------------------------------------------------------------
matmul_q8_0_range:
    sub     sp, sp, #96                 // preserve callee-saved regs (ABI)
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    sub     x9, x5, x4                  // rows_left
    cmp     x9, #0
    b.le    .Lmm_exit
    add     x2, x2, x4, lsl #2          // out_ptr

    adrp    x21, q8_xq
    add     x21, x21, :lo12:q8_xq
    adrp    x22, q8_xs
    add     x22, x22, :lo12:q8_xs
    adrp    x13, g_fp16_scales
    add     x13, x13, :lo12:g_fp16_scales
    ldr     w10, [x13]                  // fp16 flag
    mov     x11, x3                     // K
    mov     x12, x3
    and     x12, x12, #-128             // K_128

    cbnz    w10, .Lmm_f16

    // ---------------- v1: FP32 scales, stride = K + K/8 ----------------
    lsr     x14, x3, #3
    add     x14, x14, x3
    mul     x15, x4, x14
    add     x23, x0, x15
.Lmm_f32_row:
    add     x19, x23, x14               // next row
    add     x24, x23, x11               // scale_w
    movi    v0.4s, #0
    movi    v4.4s, #0
    movi    v1.4s, #0
    movi    v5.4s, #0
    movi    v2.4s, #0
    movi    v6.4s, #0
    movi    v3.4s, #0
    movi    v7.4s, #0
    mov     x25, #0                     // weight byte offset
    mov     x26, #0                     // scale byte offset
    cbz     x12, .Lmm_f32_tail
.Lmm_f32_blk4:
    prfm    pldl1keep, [x24, x26]
    ldr     q12, [x24, x26]
    ldr     q13, [x22, x26]
    fmul    v12.4s, v12.4s, v13.4s
    dup     v8.4s, v12.s[0]
    dup     v9.4s, v12.s[1]
    dup     v10.4s, v12.s[2]
    dup     v11.4s, v12.s[3]
    DOT32   0,   0,   v0, v4, v8
    DOT32   32,  32,  v1, v5, v9
    DOT32   64,  64,  v2, v6, v10
    DOT32   96,  96,  v3, v7, v11
    add     x25, x25, #128
    add     x26, x26, #16
    cmp     x25, x12
    b.lo    .Lmm_f32_blk4
.Lmm_f32_tail:
    cmp     x25, x11
    b.hs    .Lmm_reduce
    ldr     s12, [x24, x26]
    ldr     s13, [x22, x26]
    fmul    s12, s12, s13
    dup     v8.4s, v12.s[0]
    DOT32_DYN v0, v4, v8
    add     x25, x25, #32
    add     x26, x26, #4
    b       .Lmm_f32_tail

    // ---------------- v2: FP16 scales, stride = K + K/16 ----------------
.Lmm_f16:
    lsr     x14, x3, #4
    add     x14, x14, x3
    mul     x15, x4, x14
    add     x23, x0, x15
.Lmm_f16_row:
    add     x19, x23, x14
    add     x24, x23, x11
    movi    v0.4s, #0
    movi    v4.4s, #0
    movi    v1.4s, #0
    movi    v5.4s, #0
    movi    v2.4s, #0
    movi    v6.4s, #0
    movi    v3.4s, #0
    movi    v7.4s, #0
    mov     x25, #0
    mov     x26, #0
    cbz     x12, .Lmm_f16_tail
.Lmm_f16_blk4:
    add     x15, x24, x26
    ld1     {v12.4h}, [x15]
    fcvtl   v12.4s, v12.4h
    add     x15, x22, x26, lsl #1
    ldr     q13, [x15]
    fmul    v12.4s, v12.4s, v13.4s
    dup     v8.4s, v12.s[0]
    dup     v9.4s, v12.s[1]
    dup     v10.4s, v12.s[2]
    dup     v11.4s, v12.s[3]
    DOT32   0,   0,   v0, v4, v8
    DOT32   32,  32,  v1, v5, v9
    DOT32   64,  64,  v2, v6, v10
    DOT32   96,  96,  v3, v7, v11
    add     x25, x25, #128
    add     x26, x26, #8
    cmp     x25, x12
    b.lo    .Lmm_f16_blk4
.Lmm_f16_tail:
    cmp     x25, x11
    b.hs    .Lmm_reduce
    ldrh    w15, [x24, x26]
    dup     v12.4h, w15                 // scalar FP16 unsupported: use NEON
    fcvtl   v12.4s, v12.4h
    add     x15, x22, x26, lsl #1
    ldr     s13, [x15]
    fmul    s12, s12, s13
    dup     v8.4s, v12.s[0]
    DOT32_DYN v0, v4, v8
    add     x25, x25, #32
    add     x26, x26, #2
    b       .Lmm_f16_tail

.Lmm_reduce:
    // (acc0+acc1)+(acc2+acc3), low and high halves separately
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v6.4s, v6.4s, v7.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v4.4s, v4.4s, v6.4s
    // two vhaddps-equivalent steps -> all lanes hold the 4-lane sum
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v4.4s, v4.4s, v4.4s
    faddp   v4.4s, v4.4s, v4.4s
    mov     s1, v4.s[0]
    fadd    s0, s0, s1                 // vaddss of both 128-bit lane sums
    str     s0, [x2], #4

    mov     x23, x19
    sub     x9, x9, #1
    cbz     x9, .Lmm_exit
    cbnz    w10, .Lmm_f16_row
    b       .Lmm_f32_row
.Lmm_exit:
    ldp     x19, x20, [sp, #0]
    ldp     x21, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldp     x25, x26, [sp, #48]
    ldp     x27, x28, [sp, #64]
    ldr     x30, [sp, #80]
    add     sp, sp, #96
    ret

// ----------------------------------------------------------------------------
// float dot_f32_avx2(const float *a, const float *b, uint64 n) -> s0
// ----------------------------------------------------------------------------
dot_f32_avx2:
    movi    v0.4s, #0
    movi    v4.4s, #0
    movi    v1.4s, #0
    movi    v5.4s, #0
    movi    v2.4s, #0
    movi    v6.4s, #0
    movi    v3.4s, #0
    movi    v7.4s, #0
    lsl     x9, x2, #2
    mov     x10, #0
.Ldot_lp:
    cmp     x10, x9
    b.hs    .Ldot_red
    add     x11, x0, x10
    add     x12, x1, x10
    ldr     q16, [x11], #16
    ldr     q20, [x11], #16
    ldr     q17, [x11], #16
    ldr     q21, [x11], #16
    ldr     q18, [x11], #16
    ldr     q22, [x11], #16
    ldr     q19, [x11], #16
    ldr     q23, [x11], #16
    ldr     q24, [x12], #16
    ldr     q25, [x12], #16
    ldr     q26, [x12], #16
    ldr     q27, [x12], #16
    ldr     q28, [x12], #16
    ldr     q29, [x12], #16
    ldr     q30, [x12], #16
    ldr     q31, [x12], #16
    fmla    v0.4s, v16.4s, v24.4s
    fmla    v4.4s, v20.4s, v25.4s
    fmla    v1.4s, v17.4s, v26.4s
    fmla    v5.4s, v21.4s, v27.4s
    fmla    v2.4s, v18.4s, v28.4s
    fmla    v6.4s, v22.4s, v29.4s
    fmla    v3.4s, v19.4s, v30.4s
    fmla    v7.4s, v23.4s, v31.4s
    add     x10, x10, #128
    b       .Ldot_lp
.Ldot_red:
    // Match x86 vaddps/vhaddps association: low and high 128-bit halves are
    // added elementwise before horizontal reduction.  v0/v4 hold the low/high
    // halves of ymm0, v1/v5 of ymm1, v2/v6 of ymm2, v3/v7 of ymm3.
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v6.4s, v6.4s, v7.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v4.4s, v4.4s, v6.4s
    fadd    v0.4s, v0.4s, v4.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    ret

// ----------------------------------------------------------------------------
// void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
// ----------------------------------------------------------------------------
saxpy_f32_avx2:
    dup     v0.4s, v0.s[0]              // alpha broadcast
    lsl     x9, x2, #2
    mov     x10, #0
.Lsaxpy_lp:
    cmp     x10, x9
    b.hs    .Lsaxpy_done
    add     x11, x0, x10
    add     x12, x1, x10
    ldr     q1, [x11]
    ldr     q16, [x11, #16]
    ldr     q2, [x11, #32]
    ldr     q17, [x11, #48]
    ldr     q3, [x11, #64]
    ldr     q18, [x11, #80]
    ldr     q4, [x11, #96]
    ldr     q19, [x11, #112]
    ldr     q5, [x12]
    ldr     q20, [x12, #16]
    ldr     q6, [x12, #32]
    ldr     q21, [x12, #48]
    ldr     q7, [x12, #64]
    ldr     q22, [x12, #80]
    ldr     q8, [x12, #96]
    ldr     q23, [x12, #112]
    fmla    v1.4s, v0.4s, v5.4s
    fmla    v16.4s, v0.4s, v20.4s
    fmla    v2.4s, v0.4s, v6.4s
    fmla    v17.4s, v0.4s, v21.4s
    fmla    v3.4s, v0.4s, v7.4s
    fmla    v18.4s, v0.4s, v22.4s
    fmla    v4.4s, v0.4s, v8.4s
    fmla    v19.4s, v0.4s, v23.4s
    str     q1, [x11]
    str     q16, [x11, #16]
    str     q2, [x11, #32]
    str     q17, [x11, #48]
    str     q3, [x11, #64]
    str     q18, [x11, #80]
    str     q4, [x11, #96]
    str     q19, [x11, #112]
    add     x10, x10, #128
    b       .Lsaxpy_lp
.Lsaxpy_done:
    ret

    .section .bss
    .balign 64
g_fp16_scales: .word 0
q8_xq:         .skip Q8_MAX_K
q8_xs:         .skip (Q8_MAX_K / 32) * 4

    .section .rodata
    .balign 16
q8_inv_127:  .float 0.00787401574803149606
q8_f127:     .float 127.0
q8_min_i8:   .word 0xFFFFFF81            // low byte = -127

    .section .note.GNU-stack,"",@progbits
