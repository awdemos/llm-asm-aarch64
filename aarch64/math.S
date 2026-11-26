# ============================================================================
# math.S - Native AArch64/NEON math primitives (ZERO libm!)
#
# One-for-one port of shared/math.asm. Operation order, constants and rounding
# are preserved so results match the x86 FAST_Q8=1 build bit-for-bit per lane.
# ============================================================================

    .text
    .global fast_expf_avx2, fast_expf_scalar, fast_sincos_f64, fast_sincosf
    .global log_f64, exp_f64, init_rope_freqs, compute_rope_cs
    .global rope_apply_avx2, rmsnorm_avx2, softmax_avx2, silu_mul_avx2
    .global vec_add_avx2, argmax_f32, sample_top_p
    .include "constants.inc"

# ----------------------------------------------------------------------------
# v0.4s = fast_expf_avx2(v0.4s)
# Clobbers v0..v5 only// v6+ and v8..v15 are preserved.
# ----------------------------------------------------------------------------
fast_expf_avx2:
    sub     sp, sp, #16
    ldr     s4, f_exp_lo
    dup     v4.4s, v4.s[0]
    fcmge   v5.4s, v0.4s, v4.4s
    str     q5, [sp]
    fmax    v0.4s, v0.4s, v4.4s
    ldr     s4, f_exp_hi
    dup     v4.4s, v4.s[0]
    fmin    v0.4s, v0.4s, v4.4s

    ldr     s4, f_log2e
    dup     v4.4s, v4.s[0]
    fmul    v1.4s, v0.4s, v4.4s
    frintn  v1.4s, v1.4s
    fcvtzs  v2.4s, v1.4s

    // r = (x - k_f*ln2_hi) - k_f*ln2_lo
    ldr     s4, f_ln2_hi
    dup     v4.4s, v4.s[0]
    fmls    v0.4s, v1.4s, v4.4s
    ldr     s4, f_ln2_lo
    dup     v4.4s, v4.s[0]
    fmls    v0.4s, v1.4s, v4.4s

    // Horner: c6 -> c5 -> ... -> 1 -> 1
    ldr     s3, f_exp_c6
    dup     v3.4s, v3.s[0]
    ldr     s4, f_exp_c5
    dup     v4.4s, v4.s[0]
    mov     v5.16b, v3.16b
    mov     v3.16b, v4.16b
    fmla    v3.4s, v0.4s, v5.4s
    ldr     s4, f_exp_c4
    dup     v4.4s, v4.s[0]
    mov     v5.16b, v3.16b
    mov     v3.16b, v4.16b
    fmla    v3.4s, v0.4s, v5.4s
    ldr     s4, f_exp_c3
    dup     v4.4s, v4.s[0]
    mov     v5.16b, v3.16b
    mov     v3.16b, v4.16b
    fmla    v3.4s, v0.4s, v5.4s
    ldr     s4, f_exp_c2
    dup     v4.4s, v4.s[0]
    mov     v5.16b, v3.16b
    mov     v3.16b, v4.16b
    fmla    v3.4s, v0.4s, v5.4s
    fmov    s4, #1.0
    dup     v4.4s, v4.s[0]
    mov     v5.16b, v3.16b
    mov     v3.16b, v4.16b
    fmla    v3.4s, v0.4s, v5.4s
    mov     v5.16b, v3.16b
    mov     v3.16b, v4.16b
    fmla    v3.4s, v0.4s, v5.4s

    // 2^k via IEEE-754 exponent bits: (k + 127) << 23
    ldr     w9, i_127
    dup     v4.4s, w9
    add     v2.4s, v2.4s, v4.4s
    shl     v2.4s, v2.4s, #23
    fmul    v0.4s, v3.4s, v2.4s
    ldr     q5, [sp]
    add     sp, sp, #16
    and     v0.16b, v0.16b, v5.16b
    ret

# ----------------------------------------------------------------------------
# s0 = fast_expf_scalar(s0)
# ----------------------------------------------------------------------------
fast_expf_scalar:
    b       fast_expf_avx2

# ----------------------------------------------------------------------------
# (d0=sin, d1=cos) = fast_sincos_f64(d0=angle)
# ----------------------------------------------------------------------------
fast_sincos_f64:
    ldr     d9, d_inv_pio2
    fmul    d1, d0, d9
    frintn  d1, d1
    fcvtzs  x9, d1

    ldr     d9, d_pio2_hi
    fmsub   d0, d1, d9, d0
    ldr     d9, d_pio2_lo
    fmsub   d0, d1, d9, d0

    fmul    d2, d0, d0

    ldr     d9, d_sin_s5
    ldr     d10, d_sin_s4
    fmadd   d9, d2, d9, d10
    ldr     d10, d_sin_s3
    fmadd   d9, d2, d9, d10
    ldr     d10, d_sin_s2
    fmadd   d9, d2, d9, d10
    ldr     d10, d_sin_s1
    fmadd   d9, d2, d9, d10
    ldr     d10, d_one
    fmadd   d9, d2, d9, d10
    fmul    d3, d9, d0

    ldr     d9, d_cos_c5
    ldr     d10, d_cos_c4
    fmadd   d9, d2, d9, d10
    ldr     d10, d_cos_c3
    fmadd   d9, d2, d9, d10
    ldr     d10, d_cos_c2
    fmadd   d9, d2, d9, d10
    ldr     d10, d_cos_c1
    fmadd   d9, d2, d9, d10
    ldr     d10, d_one
    fmadd   d4, d2, d9, d10

    and     w9, w9, #3
    cbz     w9, .Lsc_q0
    cmp     w9, #1
    b.eq    .Lsc_q1
    cmp     w9, #2
    b.eq    .Lsc_q2
    ldr     d9, d_sign_mask
    eor     v0.8b, v4.8b, v9.8b
    fmov    d1, d3
    ret
.Lsc_q0:
    fmov    d0, d3
    fmov    d1, d4
    ret
.Lsc_q1:
    fmov    d0, d4
    ldr     d9, d_sign_mask
    eor     v1.8b, v3.8b, v9.8b
    ret
.Lsc_q2:
    ldr     d9, d_sign_mask
    eor     v0.8b, v3.8b, v9.8b
    eor     v1.8b, v4.8b, v9.8b
    ret

# ----------------------------------------------------------------------------
# (s0=sin, s1=cos) = fast_sincosf(s0=angle)
# ----------------------------------------------------------------------------
fast_sincosf:
    str     x30, [sp, #-16]!
    fcvt    d0, s0
    bl      fast_sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    ldr     x30, [sp], #16
    ret

# ----------------------------------------------------------------------------
# d0 = log_f64(d0), x > 0
# ----------------------------------------------------------------------------
log_f64:
    fmov    x9, d0
    lsr     x10, x9, #52
    and     w10, w10, #0x7FF
    sub     x10, x10, #1023

    ldr     x11, =0x000FFFFFFFFFFFFF
    and     x9, x9, x11
    ldr     x11, =0x3FF0000000000000
    orr     x9, x9, x11
    fmov    d0, x9

    ldr     d18, d_sqrt2
    fcmp    d0, d18
    b.lo    .Llog_reduced
    ldr     d18, d_half
    fmul    d0, d0, d18
    add     x10, x10, #1
.Llog_reduced:
    ldr     d9, d_one
    fsub    d2, d0, d9
    fadd    d3, d0, d9
    fdiv    d0, d2, d3
    fmul    d2, d0, d0

    ldr     d9, d_inv13
    ldr     d10, d_inv11
    fmadd   d9, d2, d9, d10
    ldr     d10, d_inv9
    fmadd   d9, d2, d9, d10
    ldr     d10, d_inv7
    fmadd   d9, d2, d9, d10
    ldr     d10, d_inv5
    fmadd   d9, d2, d9, d10
    ldr     d10, d_inv3
    fmadd   d9, d2, d9, d10
    ldr     d10, d_one
    fmadd   d9, d2, d9, d10
    fmul    d3, d9, d0
    fadd    d3, d3, d3

    scvtf   d4, x10
    ldr     d9, d_ln2_full
    fmadd   d3, d4, d9, d3
    fmov    d0, d3
    ret

# ----------------------------------------------------------------------------
# d0 = exp_f64(d0)
# ----------------------------------------------------------------------------
exp_f64:
    ldr     d9, d_log2e
    fmul    d1, d0, d9
    frintn  d1, d1
    fcvtzs  x9, d1

    ldr     d9, d_ln2_hi
    fmsub   d0, d1, d9, d0
    ldr     d9, d_ln2_lo
    fmsub   d0, d1, d9, d0

    ldr     d9, d_e10
    ldr     d10, d_e9
    fmadd   d9, d0, d9, d10
    ldr     d10, d_e8
    fmadd   d9, d0, d9, d10
    ldr     d10, d_e7
    fmadd   d9, d0, d9, d10
    ldr     d10, d_e6
    fmadd   d9, d0, d9, d10
    ldr     d10, d_e5
    fmadd   d9, d0, d9, d10
    ldr     d10, d_e4
    fmadd   d9, d0, d9, d10
    ldr     d10, d_e3
    fmadd   d9, d0, d9, d10
    ldr     d10, d_half
    fmadd   d9, d0, d9, d10
    ldr     d10, d_one
    fmadd   d9, d0, d9, d10
    fmadd   d3, d0, d9, d10

    add     x9, x9, #1023
    lsl     x9, x9, #52
    fmov    d2, x9
    fmul    d0, d3, d2
    ret

# ----------------------------------------------------------------------------
# void init_rope_freqs(double *out, uint64 head_dim, float theta)
# x0=out, x1=head_dim, s0=theta
# ----------------------------------------------------------------------------
init_rope_freqs:
    stp     x19, x20, [sp, #-80]!
    str     x30, [sp, #48]
    str     x21, [sp, #56]
    mov     x19, x0
    mov     x20, x1
    fcvt    d0, s0
    bl      log_f64
    scvtf   d1, x20
    fdiv    d0, d0, d1
    ldr     d18, d_sign_mask
    eor     v0.8b, v0.8b, v18.8b
    str     d0, [sp, #32]

    lsr     x20, x20, #1
    mov     x21, #0
.Lrope_init_lp:
    cmp     x21, x20
    b.hs    .Lrope_init_done
    add     x10, x21, x21
    scvtf   d0, x10
    ldr     d18, [sp, #32]
    fmul    d0, d0, d18
    bl      exp_f64
    str     d0, [x19, x21, lsl #3]
    add     x21, x21, #1
    b       .Lrope_init_lp
.Lrope_init_done:
    ldr     x21, [sp, #56]
    ldr     x30, [sp, #48]
    ldp     x19, x20, [sp], #80
    ret

# ----------------------------------------------------------------------------
# void compute_rope_cs(float *cos, float *sin, const double *inv_freq,
#                      uint64 half_dim, uint64 pos)
# ----------------------------------------------------------------------------
compute_rope_cs:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    str     x23, [sp, #56]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    str     x30, [sp, #40]
    scvtf   d0, x4
    str     d0, [sp, #32]

    mov     x23, #0
.Lrope_cs_lp:
    cmp     x23, x22
    b.hs    .Lrope_cs_done
    ldr     d0, [sp, #32]
    ldr     d18, [x21, x23, lsl #3]
    fmul    d0, d0, d18
    bl      fast_sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x20, x23, lsl #2]
    str     s1, [x19, x23, lsl #2]
    add     x23, x23, #1
    b       .Lrope_cs_lp
.Lrope_cs_done:
    ldr     x23, [sp, #56]
    ldp     x21, x22, [sp, #16]
    ldr     x30, [sp, #40]
    ldp     x19, x20, [sp], #64
    ret

# ----------------------------------------------------------------------------
# void rope_apply_avx2(float *vec, float *cos, float *sin,
#                      uint64 n_heads, uint64 head_dim)
# ----------------------------------------------------------------------------
rope_apply_avx2:
    lsr     x9, x4, #1
    lsl     x9, x9, #2             // half_bytes
    add     x12, x9, x9            // head_bytes
.Lrope_head:
    cbz     x3, .Lrope_apply_done
    add     x10, x0, x9
    mov     x11, #0
.Lrope_dim:
    cmp     x11, x9
    b.hs    .Lrope_next_head
    add     x13, x0, x11
    ldr     q0, [x13]
    ldr     q1, [x10, x11]
    ldr     q2, [x1, x11]
    ldr     q3, [x2, x11]
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s
    fmul    v5.4s, v1.4s, v2.4s
    fmla    v5.4s, v0.4s, v3.4s
    str     q4, [x13]
    str     q5, [x10, x11]
    add     x11, x11, #16
    b       .Lrope_dim
.Lrope_next_head:
    add     x0, x0, x12
    sub     x3, x3, #1
    b       .Lrope_head
.Lrope_apply_done:
    ret

# ----------------------------------------------------------------------------
# void rmsnorm_avx2(float *out, float *x, float *w, uint64 n, float eps)
# ----------------------------------------------------------------------------
rmsnorm_avx2:
    fmov    s24, s0                     // preserve eps (v0 is reused below)
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    lsl     x10, x3, #2
    mov     x11, x3
    mov     x9, #0
.Lrms_ss:
    cmp     x9, x10
    b.hs    .Lrms_reduce
    add     x12, x1, x9
    ldr     q0, [x12, #0]
    ldr     q1, [x12, #16]
    ldr     q2, [x12, #32]
    ldr     q3, [x12, #48]
    ldr     q4, [x12, #64]
    ldr     q5, [x12, #80]
    ldr     q6, [x12, #96]
    ldr     q7, [x12, #112]
    fmla    v16.4s, v0.4s, v0.4s
    fmla    v17.4s, v1.4s, v1.4s
    fmla    v18.4s, v2.4s, v2.4s
    fmla    v19.4s, v3.4s, v3.4s
    fmla    v20.4s, v4.4s, v4.4s
    fmla    v21.4s, v5.4s, v5.4s
    fmla    v22.4s, v6.4s, v6.4s
    fmla    v23.4s, v7.4s, v7.4s
    add     x9, x9, #128
    b       .Lrms_ss
.Lrms_reduce:
    // Mirror x86: ymm1 += ymm2, ymm3 += ymm4, ymm1 += ymm3,
    // then extract/add high half and two vhaddps reductions.
    fadd    v16.4s, v16.4s, v18.4s
    fadd    v17.4s, v17.4s, v19.4s
    fadd    v20.4s, v20.4s, v22.4s
    fadd    v21.4s, v21.4s, v23.4s
    fadd    v16.4s, v16.4s, v20.4s
    fadd    v17.4s, v17.4s, v21.4s
    fadd    v16.4s, v16.4s, v17.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   v16.4s, v16.4s, v16.4s
    scvtf   s17, x11
    fdiv    s16, s16, s17
    fadd    s16, s16, s24
    fsqrt   s16, s16
    fmov    s17, #1.0
    fdiv    s16, s17, s16
    dup     v16.4s, v16.s[0]

    mov     x9, #0
.Lrms_scale:
    cmp     x9, x10
    b.hs    .Lrms_done
    add     x12, x1, x9
    add     x13, x2, x9
    ldr     q2, [x12]
    ldr     q3, [x12, #16]
    ldr     q6, [x13]
    ldr     q7, [x13, #16]
    fmul    v2.4s, v2.4s, v16.4s
    fmul    v3.4s, v3.4s, v16.4s
    fmul    v2.4s, v2.4s, v6.4s
    fmul    v3.4s, v3.4s, v7.4s
    str     q2, [x0, x9]
    add     x13, x0, x9
    str     q3, [x13, #16]
    add     x9, x9, #32
    b       .Lrms_scale
.Lrms_done:
    ret

# ----------------------------------------------------------------------------
# void softmax_avx2(float *x, uint64 n)
# ----------------------------------------------------------------------------
softmax_avx2:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #48]
    mov     x19, x0
    mov     x20, x1

    ldr     s16, [x19]
    mov     x21, #1
.Lsm_max:
    cmp     x21, x20
    b.hs    .Lsm_max_done
    ldr     s22, [x19, x21, lsl #2]
    fmax    s16, s16, s22
    add     x21, x21, #1
    b       .Lsm_max
.Lsm_max_done:
    dup     v16.4s, v16.s[0]
    movi    v17.4s, #0
    movi    v18.4s, #0

    mov     x21, #0
.Lsm_exp8:
    add     x10, x21, #8
    cmp     x10, x20
    b.hi    .Lsm_exp_reduce
    add     x11, x19, x21, lsl #2
    ldr     q0, [x11]
    ldr     q6, [x11, #16]
    fsub    v0.4s, v0.4s, v16.4s
    fsub    v6.4s, v6.4s, v16.4s
    bl      fast_expf_avx2
    str     q0, [x11]
    fadd    v17.4s, v17.4s, v0.4s
    // fast_expf_avx2 clobbers v0..v5, so the second half must live in v6+.
    mov     v0.16b, v6.16b
    bl      fast_expf_avx2
    str     q0, [x11, #16]
    fadd    v18.4s, v18.4s, v0.4s
    add     x21, x21, #8
    b       .Lsm_exp8
.Lsm_exp_reduce:
    fadd    v17.4s, v17.4s, v18.4s
    faddp   v17.4s, v17.4s, v17.4s
    faddp   v17.4s, v17.4s, v17.4s
    fmov    s19, s17

.Lsm_tail:
    cmp     x21, x20
    b.hs    .Lsm_norm
    ldr     s0, [x19, x21, lsl #2]
    fsub    s0, s0, s16
    bl      fast_expf_scalar
    str     s0, [x19, x21, lsl #2]
    fadd    s19, s19, s0
    add     x21, x21, #1
    b       .Lsm_tail
.Lsm_norm:
    fmov    s0, #1.0
    fdiv    s19, s0, s19
    dup     v19.4s, v19.s[0]

    mov     x21, #0
.Lsm_norm8:
    add     x10, x21, #8
    cmp     x10, x20
    b.hi    .Lsm_norm_tail
    add     x11, x19, x21, lsl #2
    ldr     q0, [x11]
    ldr     q1, [x11, #16]
    fmul    v0.4s, v0.4s, v19.4s
    fmul    v1.4s, v1.4s, v19.4s
    str     q0, [x11]
    str     q1, [x11, #16]
    add     x21, x21, #8
    b       .Lsm_norm8
.Lsm_norm_tail:
    cmp     x21, x20
    b.hs    .Lsm_done
    ldr     s0, [x19, x21, lsl #2]
    fmul    s0, s0, s19
    str     s0, [x19, x21, lsl #2]
    add     x21, x21, #1
    b       .Lsm_norm_tail
.Lsm_done:
    ldp     x21, x22, [sp, #16]
    ldr     x30, [sp, #48]
    ldp     x19, x20, [sp], #64
    ret

# ----------------------------------------------------------------------------
# void silu_mul_avx2(float *gate, float *up, uint64 n)
# ----------------------------------------------------------------------------
silu_mul_avx2:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    lsl     x21, x2, #2

    ldr     w9, i_abs_mask
    dup     v16.4s, w9
    ldr     w9, i_sign_mask
    dup     v17.4s, w9
    fmov    s18, #1.0
    dup     v18.4s, v18.s[0]            // all four lanes = 1.0

    mov     x22, #0
.Lsilu_lp:
    cmp     x22, x21
    b.hs    .Lsilu_done
    ldr     q6, [x19, x22]
    ldr     q7, [x20, x22]
    and     v19.16b, v6.16b, v17.16b
    cmeq    v19.4s, v19.4s, #0          // all-ones where sign bit is clear
    and     v0.16b, v6.16b, v16.16b
    eor     v0.16b, v0.16b, v17.16b
    bl      fast_expf_avx2
    bic     v1.16b, v0.16b, v19.16b
    and     v20.16b, v18.16b, v19.16b
    orr     v1.16b, v1.16b, v20.16b
    fadd    v0.4s, v0.4s, v18.4s
    fmul    v1.4s, v1.4s, v6.4s
    fdiv    v1.4s, v1.4s, v0.4s
    fmul    v1.4s, v1.4s, v7.4s
    str     q1, [x19, x22]
    add     x22, x22, #16               // one NEON block = four floats
    b       .Lsilu_lp
.Lsilu_done:
    ldp     x21, x22, [sp, #16]
    ldr     x30, [sp, #32]
    ldp     x19, x20, [sp], #48
    ret

# ----------------------------------------------------------------------------
# void vec_add_avx2(float *dst, float *src, uint64 n)
# ----------------------------------------------------------------------------
vec_add_avx2:
    lsl     x9, x2, #2
    mov     x10, #0
.Lvecadd_lp:
    cmp     x10, x9
    b.hs    .Lvecadd_done
    add     x11, x0, x10
    add     x12, x1, x10
    ldr     q0, [x11]
    ldr     q1, [x11, #16]
    ldr     q2, [x11, #32]
    ldr     q3, [x11, #48]
    ldr     q4, [x12]
    ldr     q5, [x12, #16]
    ldr     q6, [x12, #32]
    ldr     q7, [x12, #48]
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    str     q0, [x11]
    str     q1, [x11, #16]
    str     q2, [x11, #32]
    str     q3, [x11, #48]
    add     x10, x10, #64
    b       .Lvecadd_lp
.Lvecadd_done:
    ret

# ----------------------------------------------------------------------------
# uint64 argmax_f32(const float *x, uint64 n) -> first index of max
# ----------------------------------------------------------------------------
argmax_f32:
    cbz     x1, .Largmax_zero
    ldr     s0, [x0]
    mov     x2, #1
    mov     x9, #0                      // best index
.Largmax_lp:
    cmp     x2, x1
    b.hs    .Largmax_done
    ldr     s1, [x0, x2, lsl #2]
    fcmp    s1, s0
    b.ls    .Largmax_next
    fmov    s0, s1
    mov     x9, x2
.Largmax_next:
    add     x2, x2, #1
    b       .Largmax_lp
.Largmax_done:
    mov     x0, x9
    ret
.Largmax_zero:
    mov     x0, #0
    ret

# ----------------------------------------------------------------------------
# uint64 sample_top_p(float *logits, float *probs, uint64 vocab,
#                     float temp, float topp, uint64 *rng)
# ----------------------------------------------------------------------------
sample_top_p:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     s1, [sp, #32]
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
    mov     x19, x3
    str     x30, [sp, #40]

    ldr     s9, f_one
    fdiv    s9, s9, s0
    dup     v2.4s, v9.s[0]
    mov     x9, #0
.Lsample_sc8:
    add     x10, x9, #8
    cmp     x10, x22
    b.hi    .Lsample_sctail
    add     x11, x20, x9, lsl #2
    add     x12, x21, x9, lsl #2
    ldr     q3, [x11]
    fmul    v3.4s, v3.4s, v2.4s
    str     q3, [x12]
    add     x9, x9, #8
    b       .Lsample_sc8
.Lsample_sctail:
    cmp     x9, x22
    b.hs    .Lsample_sm
    ldr     s3, [x20, x9, lsl #2]
    fmul    s3, s3, s9
    str     s3, [x21, x9, lsl #2]
    add     x9, x9, #1
    b       .Lsample_sctail
.Lsample_sm:
    mov     x0, x21
    mov     x1, x22
    bl      softmax_avx2

    ldr     x9, [x19]
    lsr     x10, x9, #12
    eor     x9, x9, x10
    lsl     x10, x9, #25
    eor     x9, x9, x10
    lsr     x10, x9, #27
    eor     x9, x9, x10
    str     x9, [x19]
    ldr     x10, =0x2545F4914F6CDD1D
    mul     x9, x9, x10
    lsr     x9, x9, #40
    scvtf   s0, x9
    ldr     s9, f_inv_2p24
    fmul    s0, s0, s9

    ldr     s4, [sp, #32]
    fmov    s5, #1.0
    fsub    s5, s5, s4
    ldr     s9, f_tiny
    fcmp    s5, s9
    b.ls    .Lsample_full_cdf

    ldr     s3, [x21]
    mov     x9, #1
.Lsample_maxp:
    cmp     x9, x22
    b.hs    .Lsample_maxp_done
    ldr     s10, [x21, x9, lsl #2]
    fmax    s3, s3, s10
    add     x9, x9, #1
    b       .Lsample_maxp
.Lsample_maxp_done:
    ldr     s9, f_min_p
    fmul    s3, s3, s9
    fmul    s3, s3, s5

    fmov    s6, wzr
    mov     x9, #0
.Lsample_sum:
    cmp     x9, x22
    b.hs    .Lsample_sum_done
    ldr     s7, [x21, x9, lsl #2]
    fcmp    s7, s3
    b.lo    .Lsample_sum_skip
    fadd    s6, s6, s7
.Lsample_sum_skip:
    add     x9, x9, #1
    b       .Lsample_sum
.Lsample_sum_done:
    fmul    s0, s0, s6

    fmov    s6, wzr
    mov     x9, #0
    mov     x13, #0
.Lsample_cdff:
    cmp     x9, x22
    b.hs    .Lsample_ret_last
    ldr     s7, [x21, x9, lsl #2]
    fcmp    s7, s3
    b.lo    .Lsample_cf_next
    mov     x13, x9
    fadd    s6, s6, s7
    fcmp    s6, s0
    b.ge    .Lsample_ret_rax
.Lsample_cf_next:
    add     x9, x9, #1
    b       .Lsample_cdff
.Lsample_ret_last:
    mov     x9, x13
    b       .Lsample_ret_rax

.Lsample_full_cdf:
    fmov    s6, wzr
    mov     x9, #0
.Lsample_cdf:
    cmp     x9, x22
    b.hs    .Lsample_ret_end
    ldr     s10, [x21, x9, lsl #2]
    fadd    s6, s6, s10
    fcmp    s6, s0
    b.ge    .Lsample_ret_rax
    add     x9, x9, #1
    b       .Lsample_cdf
.Lsample_ret_end:
    sub     x9, x22, #1
.Lsample_ret_rax:
    mov     x0, x9
    ldp     x21, x22, [sp, #16]
    ldr     x30, [sp, #40]
    ldp     x19, x20, [sp], #48
    ret

    .section .rodata
    .balign 16
i_iota8:     .word 0, 1, 2, 3, 4, 5, 6, 7
i_eight:     .word 8
f_one:       .float 1.0
f_exp_hi:    .float 88.3762626647949
f_exp_lo:    .float -87.3365447504000
f_log2e:     .float 1.4426950408889634
f_ln2_hi:    .float 0.693359375
f_ln2_lo:    .float -0.000212194440
f_exp_c2:    .float 0.5
f_exp_c3:    .float 0.1666666716337204
f_exp_c4:    .float 0.0416666679084301
f_exp_c5:    .float 0.008333333767950535
f_exp_c6:    .float 0.0013888889225199819
f_inv_2p24:  .float 5.960464477539063e-8
f_tiny:      .float 1.0e-5
f_min_p:     .float 1.0
i_127:       .word 127
i_abs_mask:  .word 0x7FFFFFFF
i_sign_mask: .word 0x80000000

    .balign 16
d_one:       .double 1.0
d_half:      .double 0.5
d_sqrt2:     .double 1.4142135623730951
d_ln2_full:  .double 0.69314718055994530942
d_log2e:     .double 1.44269504088896340736
d_ln2_hi:    .double 0.69314718055994530942
d_ln2_lo:    .double 0.0
d_inv_pio2:  .double 0.63661977236758134308
d_pio2_hi:   .quad 0x3FF921FB54400000
d_pio2_lo:   .quad 0x3DD0B4611A626331
d_sign_mask: .quad 0x8000000000000000
d_sin_s1:    .double -0.16666666666666666667
d_sin_s2:    .double 0.00833333333333333333
d_sin_s3:    .double -0.00019841269841269841
d_sin_s4:    .double 0.00000275573192239859
d_sin_s5:    .double -0.00000002505210838544
d_cos_c1:    .double -0.5
d_cos_c2:    .double 0.04166666666666666667
d_cos_c3:    .double -0.00138888888888888889
d_cos_c4:    .double 0.00002480158730158730
d_cos_c5:    .double -0.00000027557319223986
d_inv3:      .double 0.33333333333333333333
d_inv5:      .double 0.2
d_inv7:      .double 0.14285714285714285714
d_inv9:      .double 0.11111111111111111111
d_inv11:     .double 0.09090909090909090909
d_inv13:     .double 0.07692307692307692308
d_e3:        .double 0.16666666666666666667
d_e4:        .double 0.04166666666666666667
d_e5:        .double 0.00833333333333333333
d_e6:        .double 0.00138888888888888889
d_e7:        .double 0.00019841269841269841
d_e8:        .double 0.00002480158730158730
d_e9:        .double 0.00000275573192239859
d_e10:       .double 0.00000027557319223986
