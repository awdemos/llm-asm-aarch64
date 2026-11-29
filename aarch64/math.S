// ============================================================================
// math.S — Pure AArch64 NEON/FP math primitives (ZERO libm!)
// Port of shared/math.asm. Bit-exact with the x86-64 FAST_Q8=1 build:
//   - ymm ops emulated as lo/hi v.4s pairs where reduction order matters
//   - faddp x2 reproduces vhaddps x2 exactly
//   - fmadd/fmls preserve the exact fused multiply-add order of vfmadd/vfnmadd
//
// Functions:
//   fast_expf_avx2   : v0.4s -> v0.4s (4x float32 exp, ~2e-7 rel err, safe clamp)
//   fast_expf_scalar : s0 -> s0 (scalar float32 exp)
//   fast_sincos_f64  : d0 (f64) -> d0 (sin f64), d1 (cos f64) (~1e-13 err)
//   fast_sincosf     : s0 (f32) -> s0 (sin f32), s1 (cos f32) (~1e-7 err)
//   log_f64          : d0 (f64 > 0) -> d0 (ln f64, ~1e-12 err)
//   exp_f64          : d0 (f64) -> d0 (exp f64, ~1e-12 err)
//   init_rope_freqs  : (x0=double *out, x1=head_dim, s0=rope_theta)
//   compute_rope_cs  : (x0=cos_out, x1=sin_out, x2=inv_freq, x3=half_dim, x4=pos)
//   rope_apply_avx2  : (x0=vec, x1=cos_b, x2=sin_b, x3=n_heads, x4=head_dim)
//   rmsnorm_avx2     : (x0=out, x1=x, x2=w, x3=n, s0=eps)
//   softmax_avx2     : (x0=x, x1=n)
//   silu_mul_avx2    : (x0=gate_inout, x1=up, x2=n)
//   vec_add_avx2     : (x0=dst_inout, x1=src, x2=n)
//   argmax_f32       : (x0=x, x1=n) -> x0
//   sample_top_p     : (x0=logits, x1=probs, x2=vocab, s0=temp, s1=topp, x3=&rng) -> x0
//
// Clobber contract: fast_expf_avx2 / fast_sincos_f64 / log_f64 / exp_f64
// clobber only v0-v5 and x9-x15 (callers may keep state in v6+ and x19+).
// ============================================================================

.include "constants.inc"

.section .text

.global fast_expf_avx2
.global fast_expf_scalar
.global fast_sincos_f64
.global fast_sincosf
.global log_f64
.global exp_f64
.global init_rope_freqs
.global compute_rope_cs
.global rope_apply_avx2
.global rmsnorm_avx2
.global softmax_avx2
.global silu_mul_avx2
.global vec_add_avx2
.global argmax_f32
.global sample_top_p

// ----------------------------------------------------------------------------
// v0.4s = fast_expf_avx2(v0.4s)
// Clobbers ONLY v0..v5 (v6+ preserved for callers!).
// Safe for all finite x: x < -87.33654 -> 0.0f, x > 88.37626 clamped.
// Cody-Waite range reduction + degree-6 Taylor polynomial (~2e-7 rel error).
// ----------------------------------------------------------------------------
fast_expf_avx2:
    ldr     s4, f_exp_lo
    dup     v4.4s, v4.s[0]
    fcmge   v5.4s, v0.4s, v4.4s         // mask = (x >= exp_lo)
    fmax    v0.4s, v0.4s, v4.4s
    ldr     s4, f_exp_hi
    dup     v4.4s, v4.s[0]
    fmin    v0.4s, v0.4s, v4.4s

    ldr     s4, f_log2e
    dup     v4.4s, v4.s[0]
    fmul    v1.4s, v0.4s, v4.4s
    frintn  v1.4s, v1.4s                // k_f = round_nearest_even(x * log2e)
    fcvtzs  v2.4s, v1.4s                // k_i = (int32)k_f (integral, exact)

    // Cody-Waite range reduction: r = (x - k_f*ln2_hi) - k_f*ln2_lo
    ldr     s4, f_ln2_hi
    dup     v4.4s, v4.s[0]
    fmls    v0.4s, v1.4s, v4.4s         // v0 = v0 - v1*v4 (fused)
    ldr     s4, f_ln2_lo
    dup     v4.4s, v4.s[0]
    fmls    v0.4s, v1.4s, v4.4s

    // Horner degree-6: 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*(c5 + r*c6)))))
    ldr     s3, f_exp_c6
    dup     v3.4s, v3.s[0]
    ldr     s4, f_exp_c5
    dup     v4.4s, v4.s[0]
    fmla    v4.4s, v3.4s, v0.4s         // v4 = v4 + v3*v0 (fused)
    orr     v3.16b, v4.16b, v4.16b
    ldr     s4, f_exp_c4
    dup     v4.4s, v4.s[0]
    fmla    v4.4s, v3.4s, v0.4s
    orr     v3.16b, v4.16b, v4.16b
    ldr     s4, f_exp_c3
    dup     v4.4s, v4.s[0]
    fmla    v4.4s, v3.4s, v0.4s
    orr     v3.16b, v4.16b, v4.16b
    ldr     s4, f_exp_c2
    dup     v4.4s, v4.s[0]
    fmla    v4.4s, v3.4s, v0.4s
    orr     v3.16b, v4.16b, v4.16b
    ldr     s4, f_one
    dup     v4.4s, v4.s[0]
    fmla    v4.4s, v3.4s, v0.4s
    orr     v3.16b, v4.16b, v4.16b
    ldr     s4, f_one
    dup     v4.4s, v4.s[0]
    fmla    v4.4s, v3.4s, v0.4s
    orr     v3.16b, v4.16b, v4.16b

    // Reconstruct 2^k via IEEE-754 exponent shift: (k + 127) << 23
    ldr     s4, i_127
    dup     v4.4s, v4.s[0]
    add     v2.4s, v2.4s, v4.4s
    shl     v2.4s, v2.4s, #23
    fmul    v0.4s, v3.4s, v2.4s
    and     v0.16b, v0.16b, v5.16b      // flush underflowed lanes to 0.0
    ret

// ----------------------------------------------------------------------------
// s0 = fast_expf_scalar(s0)
// ----------------------------------------------------------------------------
fast_expf_scalar:
    dup     v0.4s, v0.s[0]
    b       fast_expf_avx2

// ----------------------------------------------------------------------------
// (d0=sin, d1=cos) = fast_sincos_f64(d0=angle_f64)
// Cody-Waite FP64 reduction by pi/2 + degree-11/10 Taylor polynomial.
// Accuracy: < 1e-13 across [-1e7, +1e7].
// Clobbers x9, v0..v5.
// ----------------------------------------------------------------------------
fast_sincos_f64:
    ldr     d1, d_inv_pio2
    fmul    d1, d0, d1
    frintn  d1, d1                      // q_d = round(x * 2/pi)
    fcvtzs  x9, d1                      // q = (int64)q_d (integral, exact)

    // r = (x - q_d * pio2_hi) - q_d * pio2_lo
    ldr     d2, d_pio2_hi
    fmsub   d0, d1, d2, d0              // d0 = d0 - d1*d2 (fused)
    ldr     d2, d_pio2_lo
    fmsub   d0, d1, d2, d0              // d0 = r in [-pi/4, +pi/4]

    fmul    d2, d0, d0                  // d2 = r^2

    // sin(r) = r * (1 + r2*(s1 + r2*(s2 + r2*(s3 + r2*(s4 + r2*s5)))))
    ldr     d3, d_sin_s5
    ldr     d5, d_sin_s4
    fmadd   d3, d3, d2, d5
    ldr     d5, d_sin_s3
    fmadd   d3, d3, d2, d5
    ldr     d5, d_sin_s2
    fmadd   d3, d3, d2, d5
    ldr     d5, d_sin_s1
    fmadd   d3, d3, d2, d5
    ldr     d5, d_one
    fmadd   d3, d3, d2, d5
    fmul    d3, d3, d0                  // d3 = sin(r)

    // cos(r) = 1 + r2*(c1 + r2*(c2 + r2*(c3 + r2*(c4 + r2*c5))))
    ldr     d4, d_cos_c5
    ldr     d5, d_cos_c4
    fmadd   d4, d4, d2, d5
    ldr     d5, d_cos_c3
    fmadd   d4, d4, d2, d5
    ldr     d5, d_cos_c2
    fmadd   d4, d4, d2, d5
    ldr     d5, d_cos_c1
    fmadd   d4, d4, d2, d5
    ldr     d5, d_one
    fmadd   d4, d4, d2, d5              // d4 = cos(r)

    // Quadrant selection based on q & 3
    and     x9, x9, #3
    cbz     x9, .Lfast_sincos_f64_q0
    cmp     x9, #1
    b.eq    .Lfast_sincos_f64_q1
    cmp     x9, #2
    b.eq    .Lfast_sincos_f64_q2
    // q == 3: sin = -cos_r, cos = sin_r
    fneg    d0, d4
    fmov    d1, d3
    ret
.Lfast_sincos_f64_q0:
    // q == 0: sin = sin_r, cos = cos_r
    fmov    d0, d3
    fmov    d1, d4
    ret
.Lfast_sincos_f64_q1:
    // q == 1: sin = cos_r, cos = -sin_r
    fmov    d0, d4
    fneg    d1, d3
    ret
.Lfast_sincos_f64_q2:
    // q == 2: sin = -sin_r, cos = -cos_r
    fneg    d0, d3
    fneg    d1, d4
    ret

// ----------------------------------------------------------------------------
// (s0=sin_f32, s1=cos_f32) = fast_sincosf(s0=angle_f32)
// ----------------------------------------------------------------------------
fast_sincosf:
    stp     x30, xzr, [sp, #-16]!
    fcvt    d0, s0
    bl      fast_sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    ldp     x30, xzr, [sp], #16
    ret

// ----------------------------------------------------------------------------
// d0 = log_f64(d0 = x > 0)
// Exact range reduction x = m * 2^e with m in [sqrt(2)/2, sqrt(2)],
// then ln(m) = 2*u*(1 + u^2/3 + u^4/5 + ... + u^12/13), u = (m-1)/(m+1).
// ----------------------------------------------------------------------------
log_f64:
    fmov    x9, d0
    lsr     x10, x9, #52
    and     x10, x10, #0x7FF
    sub     x10, x10, #1023             // x10 = exponent e

    // Replace exponent with 1023 -> m in [1.0, 2.0)
    movz    x11, #0xFFFF
    movk    x11, #0xFFFF, lsl #16
    movk    x11, #0xFFFF, lsl #32
    movk    x11, #0xF, lsl #48          // 0x000FFFFFFFFFFFFF
    and     x9, x9, x11
    movz    x11, #0x3FF0, lsl #48       // 0x3FF0000000000000
    orr     x9, x9, x11
    fmov    d0, x9                      // m

    // If m >= sqrt(2), m *= 0.5, e += 1
    ldr     d5, d_sqrt2
    fcmp    d0, d5
    b.mi    .Llog_f64_reduced
    ldr     d5, d_half
    fmul    d0, d0, d5
    add     x10, x10, #1
.Llog_f64_reduced:
    // u = (m - 1) / (m + 1)
    ldr     d1, d_one
    fsub    d2, d0, d1
    fadd    d3, d0, d1
    fdiv    d0, d2, d3                  // u
    fmul    d2, d0, d0                  // u^2

    // Horner: 1 + u^2*(1/3 + u^2*(1/5 + u^2*(1/7 + u^2*(1/9 + u^2*(1/11 + u^2/13)))))
    ldr     d3, d_inv13
    ldr     d5, d_inv11
    fmadd   d3, d3, d2, d5
    ldr     d5, d_inv9
    fmadd   d3, d3, d2, d5
    ldr     d5, d_inv7
    fmadd   d3, d3, d2, d5
    ldr     d5, d_inv5
    fmadd   d3, d3, d2, d5
    ldr     d5, d_inv3
    fmadd   d3, d3, d2, d5
    ldr     d5, d_one
    fmadd   d3, d3, d2, d5
    fmul    d3, d3, d0
    fadd    d3, d3, d3                  // 2 * u * poly = ln(m)

    scvtf   d4, x10                     // (double)e
    ldr     d5, d_ln2_full
    fmadd   d3, d4, d5, d3              // d3 += e * ln2
    fmov    d0, d3
    ret

// ----------------------------------------------------------------------------
// d0 = exp_f64(d0 = x)
// Range reduction + degree-10 Taylor polynomial in FP64 (~1e-13 rel err).
// ----------------------------------------------------------------------------
exp_f64:
    ldr     d1, d_log2e
    fmul    d1, d0, d1
    frintn  d1, d1                      // k_d
    fcvtzs  x9, d1                      // k (integral, exact)

    ldr     d2, d_ln2_hi
    fmsub   d0, d1, d2, d0
    ldr     d2, d_ln2_lo
    fmsub   d0, d1, d2, d0              // r in [-ln2/2, ln2/2]

    // Degree-10 Horner
    ldr     d3, d_e10
    ldr     d5, d_e9
    fmadd   d3, d3, d0, d5
    ldr     d5, d_e8
    fmadd   d3, d3, d0, d5
    ldr     d5, d_e7
    fmadd   d3, d3, d0, d5
    ldr     d5, d_e6
    fmadd   d3, d3, d0, d5
    ldr     d5, d_e5
    fmadd   d3, d3, d0, d5
    ldr     d5, d_e4
    fmadd   d3, d3, d0, d5
    ldr     d5, d_e3
    fmadd   d3, d3, d0, d5
    ldr     d5, d_half
    fmadd   d3, d3, d0, d5
    ldr     d5, d_one
    fmadd   d3, d3, d0, d5
    ldr     d5, d_one
    fmadd   d3, d3, d0, d5

    add     x9, x9, #1023
    lsl     x9, x9, #52
    fmov    d2, x9                      // 2^k
    fmul    d0, d3, d2
    ret

// ----------------------------------------------------------------------------
// void init_rope_freqs(x0=out, x1=head_dim, s0=rope_theta)
// out (head_dim/2 doubles), inv_freq[i] = exp_f64( -ln(rope_theta) * (2*i) / head_dim )
// ----------------------------------------------------------------------------
init_rope_freqs:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x30, [sp, #16]
    sub     sp, sp, #16                 // save step on stack

    mov     x20, x0                     // out
    mov     x21, x1                     // head_dim
    fcvt    d0, s0
    bl      log_f64                     // d0 = ln(rope_theta)
    scvtf   d1, x21                     // (double)head_dim
    fdiv    d0, d0, d1                  // ln(theta) / head_dim
    fneg    d0, d0                      // -ln(theta) / head_dim
    str     d0, [sp]                    // step

    lsr     x21, x21, #1                // half_dim = head_dim / 2
    mov     x19, xzr                    // i = 0
.Linit_rope_freqs_lp:
    cmp     x19, x21
    b.hs    .Linit_rope_freqs_done
    add     x9, x19, x19                // 2 * i
    scvtf   d0, x9
    ldr     d1, [sp]
    fmul    d0, d0, d1                  // -ln(theta) * (2*i) / head_dim
    bl      exp_f64
    str     d0, [x20, x19, lsl #3]
    add     x19, x19, #1
    b       .Linit_rope_freqs_lp
.Linit_rope_freqs_done:
    add     sp, sp, #16
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// void compute_rope_cs(x0=cos_out, x1=sin_out, x2=inv_freq, x3=half_dim, x4=pos)
// ----------------------------------------------------------------------------
compute_rope_cs:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    sub     sp, sp, #16

    mov     x20, x0                     // cos_out
    mov     x21, x1                     // sin_out
    mov     x22, x2                     // inv_freq
    mov     x23, x3                     // half_dim
    scvtf   d0, x4                      // (double)pos
    str     d0, [sp]

    mov     x19, xzr                    // i = 0
.Lcompute_rope_cs_lp:
    cmp     x19, x23
    b.hs    .Lcompute_rope_cs_done
    ldr     d0, [sp]
    ldr     d1, [x22, x19, lsl #3]
    fmul    d0, d0, d1                  // angle = pos * inv_freq[i]
    bl      fast_sincos_f64             // d0 = sin, d1 = cos
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x21, x19, lsl #2]      // sin_out[i]
    str     s1, [x20, x19, lsl #2]      // cos_out[i]
    add     x19, x19, #1
    b       .Lcompute_rope_cs_lp
.Lcompute_rope_cs_done:
    add     sp, sp, #16
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void rope_apply_avx2(x0=vec, x1=cos_b, x2=sin_b, x3=n_heads, x4=head_dim)
// vec [n_heads, head_dim], cos_b/sin_b [half], head_dim multiple of 8.
// Split-half (NeoX / Qwen3) RoPE:
//   out1 = x1 * cos - x2 * sin
//   out2 = x2 * cos + x1 * sin
// ----------------------------------------------------------------------------
rope_apply_avx2:
    lsr     x5, x4, #1                  // half_dim (elements)
    lsl     x5, x5, #2                  // half_bytes = half_dim * 4
    lsl     x6, x5, #1                  // head_bytes = head_dim * 4
.Lrope_apply_avx2_head_lp:
    cbz     x3, .Lrope_apply_avx2_done
    add     x7, x0, x5                  // x2_ptr = x1_ptr + half_bytes
    mov     x8, xzr                     // byte offset
.Lrope_apply_avx2_dim_lp:
    cmp     x8, x5
    b.hs    .Lrope_apply_avx2_next_head
    ldr     q0, [x0, x8]                // x1
    ldr     q1, [x7, x8]                // x2
    ldr     q2, [x1, x8]                // cos
    ldr     q3, [x2, x8]                // sin
    fmul    v4.4s, v0.4s, v2.4s         // x1 * cos
    fmls    v4.4s, v1.4s, v3.4s         // x1 * cos - x2 * sin (fused)
    fmul    v5.4s, v1.4s, v2.4s         // x2 * cos
    fmla    v5.4s, v0.4s, v3.4s         // x2 * cos + x1 * sin (fused)
    str     q4, [x0, x8]
    str     q5, [x7, x8]
    add     x8, x8, #16
    b       .Lrope_apply_avx2_dim_lp
.Lrope_apply_avx2_next_head:
    add     x0, x0, x6
    sub     x3, x3, #1
    b       .Lrope_apply_avx2_head_lp
.Lrope_apply_avx2_done:
    ret

// ----------------------------------------------------------------------------
// void rmsnorm_avx2(x0=out, x1=x, x2=w, x3=n, s0=eps)
// n multiple of 32. Supports in-place (out == x).
// ymm accumulators emulated as lo/hi v.4s pairs (v1/v16, v2/v17, v3/v18, v4/v19)
// to reproduce the exact x86 summation order.
// ----------------------------------------------------------------------------
rmsnorm_avx2:
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    lsl     x3, x3, #2                  // n_bytes = n * 4
    mov     x8, xzr
.Lrmsnorm_avx2_ss_lp:
    cmp     x8, x3
    b.hs    .Lrmsnorm_avx2_ss_red
    add     x10, x1, x8
    ldr     q5, [x10]
    ldr     q6, [x10, #16]
    ldr     q7, [x10, #32]
    ldr     q20, [x10, #48]
    ldr     q21, [x10, #64]
    ldr     q22, [x10, #80]
    ldr     q23, [x10, #96]
    ldr     q24, [x10, #112]
    fmla    v1.4s, v5.4s, v5.4s         // y1lo += x[0:4]^2
    fmla    v16.4s, v6.4s, v6.4s        // y1hi += x[4:8]^2
    fmla    v2.4s, v7.4s, v7.4s
    fmla    v17.4s, v20.4s, v20.4s
    fmla    v3.4s, v21.4s, v21.4s
    fmla    v18.4s, v22.4s, v22.4s
    fmla    v4.4s, v23.4s, v23.4s
    fmla    v19.4s, v24.4s, v24.4s
    add     x8, x8, #128
    b       .Lrmsnorm_avx2_ss_lp
.Lrmsnorm_avx2_ss_red:
    fadd    v1.4s, v1.4s, v2.4s         // ymm1 = ymm1 + ymm2 (lo)
    fadd    v16.4s, v16.4s, v17.4s      //                  (hi)
    fadd    v3.4s, v3.4s, v4.4s         // ymm3 = ymm3 + ymm4
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v1.4s, v1.4s, v3.4s         // ymm1 = ymm1 + ymm3
    fadd    v16.4s, v16.4s, v18.4s
    // Horizontal sum: xmm1 = lo + hi, then vhaddps x2 == faddp x2
    fadd    v1.4s, v1.4s, v16.4s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   v1.4s, v1.4s, v1.4s

    lsr     x9, x3, #2                  // n
    scvtf   s2, x9
    fdiv    s1, s1, s2                  // mean(x^2)
    fadd    s1, s1, s0                  // mean(x^2) + eps
    fsqrt   s1, s1                      // rms
    ldr     s2, f_one
    fdiv    s1, s2, s1                  // inv_rms = 1.0 / rms
    dup     v1.4s, v1.s[0]

    mov     x8, xzr
.Lrmsnorm_avx2_scale_lp:
    cmp     x8, x3
    b.hs    .Lrmsnorm_avx2_done
    add     x10, x1, x8
    ldr     q2, [x10]
    ldr     q3, [x10, #16]
    ldr     q4, [x10, #32]
    ldr     q5, [x10, #48]
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v3.4s, v3.4s, v1.4s
    fmul    v4.4s, v4.4s, v1.4s
    fmul    v5.4s, v5.4s, v1.4s
    add     x10, x2, x8
    ldr     q6, [x10]
    ldr     q7, [x10, #16]
    ldr     q20, [x10, #32]
    ldr     q21, [x10, #48]
    fmul    v2.4s, v2.4s, v6.4s
    fmul    v3.4s, v3.4s, v7.4s
    fmul    v4.4s, v4.4s, v20.4s
    fmul    v5.4s, v5.4s, v21.4s
    add     x10, x0, x8
    str     q2, [x10]
    str     q3, [x10, #16]
    str     q4, [x10, #32]
    str     q5, [x10, #48]
    add     x8, x8, #64
    b       .Lrmsnorm_avx2_scale_lp
.Lrmsnorm_avx2_done:
    ret

// ----------------------------------------------------------------------------
// void softmax_avx2(x0=x, x1=n)   (arbitrary n >= 1)
// ymm6 (max) -> v6, ymm7 (sum) -> v7 (lo) + v17 (hi), exact x86 order.
// ----------------------------------------------------------------------------
softmax_avx2:
    stp     x19, x20, [sp, #-32]!
    stp     x30, xzr, [sp, #16]
    mov     x19, x0                     // x
    mov     x20, x1                     // n

    // Pass 1: find max_val in s6
    ldr     s6, [x19]
    mov     x9, #1
.Lsoftmax_avx2_max_lp:
    cmp     x9, x20
    b.hs    .Lsoftmax_avx2_max_done
    ldr     s5, [x19, x9, lsl #2]
    fmax    s6, s6, s5
    add     x9, x9, #1
    b       .Lsoftmax_avx2_max_lp
.Lsoftmax_avx2_max_done:
    dup     v6.4s, v6.s[0]              // v6 = max_val (preserved across fast_expf_avx2)
    movi    v7.4s, #0                   // v7 = sum lo (preserved!)
    movi    v17.4s, #0                  // v17 = sum hi
    mov     x9, xzr                     // index i

    // Pass 2a: 8-wide exp(x - max) as two 4-wide calls
.Lsoftmax_avx2_exp8_lp:
    add     x10, x9, #8
    cmp     x10, x20
    b.hi    .Lsoftmax_avx2_exp_red
    add     x11, x19, x9, lsl #2
    ldr     q0, [x11]
    ldr     q1, [x11, #16]
    fsub    v0.4s, v0.4s, v6.4s
    fsub    v1.4s, v1.4s, v6.4s
    orr     v16.16b, v1.16b, v1.16b        // save second half across call
    bl      fast_expf_avx2              // clobbers v0..v5 only!
    str     q0, [x11]
    fadd    v7.4s, v7.4s, v0.4s
    orr     v0.16b, v16.16b, v16.16b
    bl      fast_expf_avx2
    str     q0, [x11, #16]
    fadd    v17.4s, v17.4s, v0.4s
    add     x9, x9, #8
    b       .Lsoftmax_avx2_exp8_lp

    // Horizontal sum of ymm7 -> s7: lo+hi, then vhaddps x2 == faddp x2
.Lsoftmax_avx2_exp_red:
    fadd    v7.4s, v7.4s, v17.4s
    faddp   v7.4s, v7.4s, v7.4s
    faddp   v7.4s, v7.4s, v7.4s

    // Pass 2b: scalar tail
.Lsoftmax_avx2_tail_lp:
    cmp     x9, x20
    b.hs    .Lsoftmax_avx2_norm
    ldr     s0, [x19, x9, lsl #2]
    fsub    s0, s0, s6
    bl      fast_expf_scalar
    str     s0, [x19, x9, lsl #2]
    fadd    s7, s7, s0
    add     x9, x9, #1
    b       .Lsoftmax_avx2_tail_lp

    // Pass 3: divide by sum
.Lsoftmax_avx2_norm:
    ldr     s0, f_one
    fdiv    s7, s0, s7                  // inv_sum
    dup     v7.4s, v7.s[0]
    mov     x9, xzr
.Lsoftmax_avx2_norm8_lp:
    add     x10, x9, #8
    cmp     x10, x20
    b.hi    .Lsoftmax_avx2_norm1_lp
    add     x11, x19, x9, lsl #2
    ldr     q0, [x11]
    ldr     q1, [x11, #16]
    fmul    v0.4s, v0.4s, v7.4s
    fmul    v1.4s, v1.4s, v7.4s
    str     q0, [x11]
    str     q1, [x11, #16]
    add     x9, x9, #8
    b       .Lsoftmax_avx2_norm8_lp
.Lsoftmax_avx2_norm1_lp:
    cmp     x9, x20
    b.hs    .Lsoftmax_avx2_done
    ldr     s0, [x19, x9, lsl #2]
    fmul    s0, s0, s7
    str     s0, [x19, x9, lsl #2]
    add     x9, x9, #1
    b       .Lsoftmax_avx2_norm1_lp
.Lsoftmax_avx2_done:
    ldp     x30, xzr, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ----------------------------------------------------------------------------
// void silu_mul_avx2(x0=gate_inout, x1=up, x2=n)   (n multiple of 8)
// Overflow-free branchless SiLU * up:
//   e = exp(-|x|) in [0, 1]
//   num = (x < 0) ? e : 1.0  (sign-bit test via cmlt == vblendvps mask)
//   out = (x * num / (1.0 + e)) * up
// ----------------------------------------------------------------------------
silu_mul_avx2:
    stp     x30, xzr, [sp, #-16]!
    lsl     x2, x2, #2                  // n_bytes

    ldr     s8, i_abs_mask
    dup     v8.4s, v8.s[0]              // 0x7FFFFFFF (preserved across fast_expf_avx2!)
    ldr     s9, i_sign_mask
    dup     v9.4s, v9.s[0]              // 0x80000000
    ldr     s10, f_one
    dup     v10.4s, v10.s[0]            // 1.0f

    mov     x8, xzr
.Lsilu_mul_avx2_lp:
    cmp     x8, x2
    b.hs    .Lsilu_mul_avx2_done
    ldr     q6, [x0, x8]                // x = gate
    ldr     q7, [x1, x8]                // up
    and     v0.16b, v6.16b, v8.16b      // |x|
    eor     v0.16b, v0.16b, v9.16b      // -|x| <= 0
    bl      fast_expf_avx2              // v0 = e = exp(-|x|) in [0, 1]
    cmlt    v1.4s, v6.4s, #0            // sign-bit mask of x (== vblendvps mask)
    bsl     v1.16b, v0.16b, v10.16b     // (x < 0) ? e : 1.0f
    fadd    v0.4s, v0.4s, v10.4s        // 1.0f + e
    fmul    v1.4s, v1.4s, v6.4s         // x * num
    fdiv    v1.4s, v1.4s, v0.4s         // silu(x)
    fmul    v1.4s, v1.4s, v7.4s         // silu(x) * up
    str     q1, [x0, x8]
    add     x8, x8, #16
    b       .Lsilu_mul_avx2_lp
.Lsilu_mul_avx2_done:
    ldp     x30, xzr, [sp], #16
    ret

// ----------------------------------------------------------------------------
// void vec_add_avx2(x0=dst, x1=src, x2=n)   (n multiple of 32)
// ----------------------------------------------------------------------------
vec_add_avx2:
    lsl     x2, x2, #2
    mov     x8, xzr
.Lvec_add_avx2_lp:
    cmp     x8, x2
    b.hs    .Lvec_add_avx2_done
    add     x10, x0, x8
    add     x11, x1, x8
    ldr     q0, [x10]
    ldr     q1, [x10, #16]
    ldr     q2, [x10, #32]
    ldr     q3, [x10, #48]
    ldr     q4, [x11]
    ldr     q5, [x11, #16]
    ldr     q6, [x11, #32]
    ldr     q7, [x11, #48]
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    str     q0, [x10]
    str     q1, [x10, #16]
    str     q2, [x10, #32]
    str     q3, [x10, #48]
    add     x8, x8, #64
    b       .Lvec_add_avx2_lp
.Lvec_add_avx2_done:
    ret

// ----------------------------------------------------------------------------
// uint64 argmax_f32(x0=x, x1=n) -> x0 = index of maximum float (first index on tie)
// 4-wide NEON scan; global result identical to the x86 8-wide scan
// (per-lane first-max + first-index tie-break == global first-index max).
// ----------------------------------------------------------------------------
argmax_f32:
    cmp     x1, #4
    b.lo    .Largmax_f32_scalar_init

    sub     sp, sp, #32                 // 16B vals + 16B idxs
    ldr     q0, [x0]                    // best_vals = x[0..3]
    ldr     q1, i_iota4                 // best_idxs = [0..3]
    ldr     s3, i_four
    dup     v3.4s, v3.s[0]              // step = [4..4]
    add     v2.4s, v1.4s, v3.4s         // cur_idxs = [4..7]
    mov     x9, #4
    and     x10, x1, #-4                // n4 = n & ~3
.Largmax_f32_v_lp:
    cmp     x9, x10
    b.hs    .Largmax_f32_v_red
    add     x13, x0, x9, lsl #2
    ldr     q4, [x13]
    fcmgt   v5.4s, v4.4s, v0.4s         // strict > preserves first index
    orr     v6.16b, v5.16b, v5.16b
    bsl     v6.16b, v4.16b, v0.16b
    orr     v0.16b, v6.16b, v6.16b      // best_vals
    bsl     v5.16b, v2.16b, v1.16b
    orr     v1.16b, v5.16b, v5.16b      // best_idxs
    add     v2.4s, v2.4s, v3.4s
    add     x9, x9, #4
    b       .Largmax_f32_v_lp

.Largmax_f32_v_red:
    str     q0, [sp]
    str     q1, [sp, #16]
    ldr     s0, [sp]                    // best_val
    ldr     w10, [sp, #16]              // best_idx (zero-extended)
    mov     x11, #1
.Largmax_f32_red4:
    cmp     x11, #4
    b.hs    .Largmax_f32_v_tail
    ldr     s1, [sp, x11, lsl #2]
    add     x12, sp, #16
    ldr     w12, [x12, x11, lsl #2]
    fcmp    s1, s0
    b.gt    .Largmax_f32_take4
    b.lt    .Largmax_f32_next4
    // Tie: keep smaller index
    cmp     x12, x10
    b.hs    .Largmax_f32_next4
.Largmax_f32_take4:
    fmov    s0, s1
    mov     x10, x12
.Largmax_f32_next4:
    add     x11, x11, #1
    b       .Largmax_f32_red4

.Largmax_f32_v_tail:
    add     sp, sp, #32
    b       .Largmax_f32_tail_lp                    // x9 = n4 = first unprocessed index

.Largmax_f32_scalar_init:
    mov     x10, xzr                    // best_idx = 0
    ldr     s0, [x0]                    // best_val = x[0]
    mov     x9, #1
.Largmax_f32_tail_lp:
    cmp     x9, x1
    b.hs    .Largmax_f32_done
    ldr     s1, [x0, x9, lsl #2]
    fcmp    s1, s0
    b.le    .Largmax_f32_next
    fmov    s0, s1
    mov     x10, x9
.Largmax_f32_next:
    add     x9, x9, #1
    b       .Largmax_f32_tail_lp
.Largmax_f32_done:
    mov     x0, x10
    ret

// ----------------------------------------------------------------------------
// uint64 sample_top_p(x0=logits, x1=probs, x2=vocab, s0=temp, s1=topp, x3=&rng)
// Scales logits by 1/temp into probs, runs softmax_avx2, applies temperature
// + optional top-p cutoff; returns sampled token ID.
// ----------------------------------------------------------------------------
sample_top_p:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    sub     sp, sp, #16

    mov     x19, x0                     // logits
    mov     x20, x1                     // probs
    mov     x21, x2                     // vocab
    mov     x22, x3                     // &rng_state
    str     s1, [sp]                    // save topp

    // Scale logits[i] / temp -> probs[i]
    ldr     s2, f_one
    fdiv    s2, s2, s0                  // inv_temp
    dup     v2.4s, v2.s[0]
    mov     x9, xzr
.Lsample_top_p_sc_lp:
    add     x10, x9, #8
    cmp     x10, x21
    b.hi    .Lsample_top_p_sc_tail
    add     x11, x19, x9, lsl #2
    ldr     q3, [x11]
    ldr     q4, [x11, #16]
    fmul    v3.4s, v3.4s, v2.4s
    fmul    v4.4s, v4.4s, v2.4s
    add     x11, x20, x9, lsl #2
    str     q3, [x11]
    str     q4, [x11, #16]
    add     x9, x9, #8
    b       .Lsample_top_p_sc_lp
.Lsample_top_p_sc_tail:
    cmp     x9, x21
    b.hs    .Lsample_top_p_do_sm
    ldr     s3, [x19, x9, lsl #2]
    fmul    s3, s3, s2
    str     s3, [x20, x9, lsl #2]
    add     x9, x9, #1
    b       .Lsample_top_p_sc_tail

.Lsample_top_p_do_sm:
    mov     x0, x20
    mov     x1, x21
    bl      softmax_avx2

    // xorshift64* -> uniform u in [0, 1)
    ldr     x9, [x22]
    lsr     x10, x9, #12
    eor     x9, x9, x10
    lsl     x10, x9, #25
    eor     x9, x9, x10
    lsr     x10, x9, #27
    eor     x9, x9, x10
    str     x9, [x22]
    movz    x10, #0xDD1D
    movk    x10, #0x4F6C, lsl #16
    movk    x10, #0xF491, lsl #32
    movk    x10, #0x2545, lsl #48
    mul     x9, x9, x10
    lsr     x9, x9, #40                 // top 24 bits -> [0, 2^24)
    scvtf   s0, w9
    ldr     s1, f_inv_2p24
    fmul    s0, s0, s1                  // u in [0, 1)

    // Top-p cutoff filter
    ldr     s4, [sp]                    // topp
    ldr     s5, f_one
    fsub    s5, s5, s4                  // 1 - topp
    ldr     s6, f_tiny
    fcmp    s5, s6
    b.le    .Lsample_top_p_full_cdf

    // Keep tokens with p >= max_p * (1 - topp); sum kept probs
    ldr     s3, [x20]
    mov     x9, #1
.Lsample_top_p_mp_lp:
    cmp     x9, x21
    b.hs    .Lsample_top_p_mp_done
    ldr     s7, [x20, x9, lsl #2]
    fmax    s3, s3, s7
    add     x9, x9, #1
    b       .Lsample_top_p_mp_lp
.Lsample_top_p_mp_done:
    ldr     s7, f_min_p
    fmul    s3, s3, s7
    fmul    s3, s3, s5
    fmov    s6, wzr                     // kept sum
    mov     x9, xzr
.Lsample_top_p_sum_lp:
    cmp     x9, x21
    b.hs    .Lsample_top_p_sum_done
    ldr     s7, [x20, x9, lsl #2]
    fcmp    s7, s3
    b.lt    .Lsample_top_p_sum_skip
    fadd    s6, s6, s7
.Lsample_top_p_sum_skip:
    add     x9, x9, #1
    b       .Lsample_top_p_sum_lp
.Lsample_top_p_sum_done:
    fmul    s0, s0, s6                  // target = u * kept_sum
    fmov    s6, wzr
    mov     x9, xzr
    mov     x10, xzr                    // last valid index
.Lsample_top_p_cdf_filt:
    cmp     x9, x21
    b.hs    .Lsample_top_p_ret_last
    ldr     s7, [x20, x9, lsl #2]
    fcmp    s7, s3
    b.lt    .Lsample_top_p_cf_next
    mov     x10, x9
    fadd    s6, s6, s7
    fcmp    s6, s0
    b.ge    .Lsample_top_p_ret_rax
.Lsample_top_p_cf_next:
    add     x9, x9, #1
    b       .Lsample_top_p_cdf_filt
.Lsample_top_p_ret_last:
    mov     x9, x10
    b       .Lsample_top_p_ret_rax

.Lsample_top_p_full_cdf:
    fmov    s6, wzr
    mov     x9, xzr
.Lsample_top_p_cdf_lp:
    cmp     x9, x21
    b.hs    .Lsample_top_p_ret_end
    ldr     s7, [x20, x9, lsl #2]
    fadd    s6, s6, s7
    fcmp    s6, s0
    b.ge    .Lsample_top_p_ret_rax
    add     x9, x9, #1
    b       .Lsample_top_p_cdf_lp
.Lsample_top_p_ret_end:
    sub     x9, x21, #1
.Lsample_top_p_ret_rax:
    mov     x0, x9
    add     sp, sp, #16
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
.section .rodata
.balign 16
i_iota4:     .word 0, 1, 2, 3
.balign 4
// Float32 constants (exact IEEE-754 bit patterns from shared/math.asm)
f_one:       .word 0x3F800000
f_exp_hi:    .word 0x42B0C0A5
f_exp_lo:    .word 0xC2AEAC50
f_log2e:     .word 0x3FB8AA3B
f_ln2_hi:    .word 0x3F318000
f_ln2_lo:    .word 0xB95E8083
f_exp_c2:    .word 0x3F000000
f_exp_c3:    .word 0x3E2AAAAB
f_exp_c4:    .word 0x3D2AAAAB
f_exp_c5:    .word 0x3C088889
f_exp_c6:    .word 0x3AB60B61
f_inv_2p24:  .word 0x33800000
f_tiny:      .word 0x3727C5AC
f_min_p:     .word 0x3F800000
i_127:       .word 0x0000007F
i_abs_mask:  .word 0x7FFFFFFF
i_sign_mask: .word 0x80000000
i_four:      .word 0x00000004

.balign 8
// Float64 constants (exact IEEE-754 bit patterns from shared/math.asm)
d_one:       .xword 0x3FF0000000000000
d_half:      .xword 0x3FE0000000000000
d_sqrt2:     .xword 0x3FF6A09E667F3BCD
d_ln2_full:  .xword 0x3FE62E42FEFA39EF
d_log2e:     .xword 0x3FF71547652B82FE
d_ln2_hi:    .xword 0x3FE62E42FEFA39EF
d_ln2_lo:    .xword 0x0000000000000000
d_inv_pio2:  .xword 0x3FE45F306DC9C883
d_pio2_hi:   .xword 0x3FF921FB54400000
d_pio2_lo:   .xword 0x3DD0B4611A626331

// sin(r) odd Taylor coefficients: -1/3!, 1/5!, -1/7!, 1/9!, -1/11!
d_sin_s1:    .xword 0xBFC5555555555555
d_sin_s2:    .xword 0x3F81111111111111
d_sin_s3:    .xword 0xBF2A01A01A01A01A
d_sin_s4:    .xword 0x3EC71DE3A556C736
d_sin_s5:    .xword 0xBE5AE64567F542DC

// cos(r) even Taylor coefficients: -1/2!, 1/4!, -1/6!, 1/8!, -1/10!
d_cos_c1:    .xword 0xBFE0000000000000
d_cos_c2:    .xword 0x3FA5555555555555
d_cos_c3:    .xword 0xBF56C16C16C16C17
d_cos_c4:    .xword 0x3EFA01A01A01A01A
d_cos_c5:    .xword 0xBE927E4FB7789F71

// log_f64 series coefficients: 1/3, 1/5, 1/7, 1/9, 1/11, 1/13
d_inv3:      .xword 0x3FD5555555555555
d_inv5:      .xword 0x3FC999999999999A
d_inv7:      .xword 0x3FC2492492492492
d_inv9:      .xword 0x3FBC71C71C71C71C
d_inv11:     .xword 0x3FB745D1745D1746
d_inv13:     .xword 0x3FB3B13B13B13B14

// exp_f64 Taylor coefficients: 1/3! .. 1/10!
d_e3:        .xword 0x3FC5555555555555
d_e4:        .xword 0x3FA5555555555555
d_e5:        .xword 0x3F81111111111111
d_e6:        .xword 0x3F56C16C16C16C17
d_e7:        .xword 0x3F2A01A01A01A01A
d_e8:        .xword 0x3EFA01A01A01A01A
d_e9:        .xword 0x3EC71DE3A556C736
d_e10:       .xword 0x3E927E4FB7789F71
