// ============================================================================
// kernels.S — NEON Forward/Backward Neural Kernels, PRNG & AdamW (AArch64)
// Port of 03-minigpt-train/kernels.asm. Bit-exact with x86-64: sequential-FMA
// accumulation, faddp==vhaddps reductions, FCVTPS2PD==fcvtl FP64 widening.
// ============================================================================

.include "train_constants.inc"

.extern fast_expf_avx2
.extern fast_expf_scalar
.extern fast_sincos_f64
.extern log_f64
.extern softmax_avx2
.extern tp_run
.extern tp_get_threads

.section .text

.global zero_f32_avx2
.global vec_add_f32_avx2
.global vec_add3_f32_avx2
.global tp_rmsnorm_fwd
.global tp_rmsnorm_bwd
.global tp_rope_batch
.global tp_mha_fwd
.global tp_mha_bwd
.global tp_swiglu_fwd
.global tp_swiglu_bwd
.global tp_cross_entropy_fwd_bwd
.global tp_grad_norm
.global tp_vec_scale
.global tp_adamw_range
.global rng_next_u64
.global init_normal_f32
.global init_ones_f32
.global compute_lr

// ============================================================================
// 1. SIMPLE VECTOR HELPERS
// ============================================================================

// void zero_f32_avx2(x0=dst, x1=n)
zero_f32_avx2:
    movi    v0.4s, #0
    mov     x8, xzr
.Lz32:
    add     x9, x8, #32
    cmp     x9, x1
    b.hi    .Lz8
    add     x10, x0, x8, lsl #2
    str     q0, [x10]
    str     q0, [x10, #16]
    str     q0, [x10, #32]
    str     q0, [x10, #48]
    str     q0, [x10, #64]
    str     q0, [x10, #80]
    str     q0, [x10, #96]
    str     q0, [x10, #112]
    add     x8, x8, #32
    b       .Lz32
.Lz8:
    add     x9, x8, #8
    cmp     x9, x1
    b.hi    .Lz1
    add     x10, x0, x8, lsl #2
    str     q0, [x10]
    str     q0, [x10, #16]
    add     x8, x8, #8
    b       .Lz8
.Lz1:
    cmp     x8, x1
    b.hs    .Lzd
    str     wzr, [x0, x8, lsl #2]
    add     x8, x8, #1
    b       .Lz1
.Lzd:
    ret

// void vec_add_f32_avx2(x0=dst, x1=src, x2=n)   dst[i] += src[i]
vec_add_f32_avx2:
    mov     x8, xzr
.Lva8:
    add     x9, x8, #8
    cmp     x9, x2
    b.hi    .Lva1
    add     x10, x0, x8, lsl #2
    add     x11, x1, x8, lsl #2
    ldr     q0, [x10]
    ldr     q1, [x10, #16]
    ldr     q2, [x11]
    ldr     q3, [x11, #16]
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v1.4s, v1.4s, v3.4s
    str     q0, [x10]
    str     q1, [x10, #16]
    add     x8, x8, #8
    b       .Lva8
.Lva1:
    cmp     x8, x2
    b.hs    .Lvad
    ldr     s0, [x0, x8, lsl #2]
    ldr     s1, [x1, x8, lsl #2]
    fadd    s0, s0, s1
    str     s0, [x0, x8, lsl #2]
    add     x8, x8, #1
    b       .Lva1
.Lvad:
    ret

// void vec_add3_f32_avx2(x0=dst, x1=a, x2=b, x3=n)   dst[i] = a[i] + b[i]
vec_add3_f32_avx2:
    mov     x8, xzr
.Lv38:
    add     x9, x8, #8
    cmp     x9, x3
    b.hi    .Lv31
    add     x10, x0, x8, lsl #2
    add     x11, x1, x8, lsl #2
    add     x12, x2, x8, lsl #2
    ldr     q0, [x11]
    ldr     q1, [x11, #16]
    ldr     q2, [x12]
    ldr     q3, [x12, #16]
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v1.4s, v1.4s, v3.4s
    str     q0, [x10]
    str     q1, [x10, #16]
    add     x8, x8, #8
    b       .Lv38
.Lv31:
    cmp     x8, x3
    b.hs    .Lv3d
    ldr     s0, [x1, x8, lsl #2]
    ldr     s1, [x2, x8, lsl #2]
    fadd    s0, s0, s1
    str     s0, [x0, x8, lsl #2]
    add     x8, x8, #1
    b       .Lv31
.Lv3d:
    ret

// float dot_8w(x0=a, x1=b, x2=n) -> s0   (n multiple of 8)
dot_8w:
    movi    v0.4s, #0
    movi    v1.4s, #0
    mov     x8, xzr
    lsl     x2, x2, #2
.Ld8:
    cmp     x8, x2
    b.hs    .Ld8r
    add     x9, x0, x8
    add     x11, x1, x8
    ldr     q5, [x9]
    ldr     q2, [x9, #16]
    ldr     q3, [x11]
    ldr     q4, [x11, #16]
    fmla    v0.4s, v5.4s, v3.4s
    fmla    v1.4s, v2.4s, v4.4s
    add     x8, x8, #32
    b       .Ld8
.Ld8r:
    fadd    v0.4s, v0.4s, v1.4s     // vextractf128 + vaddps
    faddp   v0.4s, v0.4s, v0.4s     // vhaddps x2
    faddp   v0.4s, v0.4s, v0.4s
    ret

// void saxpy_8w(x0=dst, x1=src, x2=n, s0=alpha)   (n multiple of 8)
saxpy_8w:
    dup     v0.4s, v0.s[0]
    mov     x8, xzr
    lsl     x2, x2, #2
.Lsx8:
    cmp     x8, x2
    b.hs    .Lsx8d
    add     x9, x0, x8
    add     x11, x1, x8
    ldr     q1, [x9]
    ldr     q2, [x9, #16]
    ldr     q3, [x11]
    ldr     q4, [x11, #16]
    fmla    v1.4s, v0.4s, v3.4s
    fmla    v2.4s, v0.4s, v4.4s
    str     q1, [x9]
    str     q2, [x9, #16]
    add     x8, x8, #32
    b       .Lsx8
.Lsx8d:
    ret

// ============================================================================
// 2. RMSNORM FORWARD & BACKWARD
// ============================================================================

// void tp_rmsnorm_fwd(x0=out, x1=inv_rms, x2=x, x3=w, x4=N, x5=D, s0=eps)
tp_rmsnorm_fwd:
    sub     sp, sp, #80
    stp     x0, x1, [sp]
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    str     s0, [sp, #48]
    str     x30, [sp, #56]
    adr     x0, rmsnorm_fwd_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #56]
    add     sp, sp, #80
    ret

rmsnorm_fwd_worker:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    mov     x19, x2                     // job
    ldp     x20, x21, [x19, #32]        // N, D
    mul     x12, x20, x0
    udiv    x12, x12, x1                // n0
    add     x13, x0, #1
    mul     x13, x13, x20
    udiv    x13, x13, x1                // n1
    ldp     x8, x9, [x19]               // out, inv_rms
    ldp     x14, x15, [x19, #16]        // x, w
    lsl     x22, x21, #2                // D_bytes
    scvtf   s6, x21                     // (float)D
    ldr     s7, kf_one
    fdiv    s6, s7, s6                  // inv_D
    ldr     s5, [x19, #48]              // eps
.Lrf_tok:
    cmp     x12, x13
    b.hs    .Lrf_done
    mul     x10, x12, x22
    add     x16, x14, x10               // x_row
    add     x17, x8, x10                // out_row
    // sum x^2
    movi    v0.4s, #0
    movi    v1.4s, #0
    mov     x11, xzr
.Lrf_ss:
    cmp     x11, x22
    b.hs    .Lrf_ssr
    add     x10, x16, x11
    ldr     q2, [x10]
    ldr     q3, [x10, #16]
    fmla    v0.4s, v2.4s, v2.4s
    fmla    v1.4s, v3.4s, v3.4s
    add     x11, x11, #32
    b       .Lrf_ss
.Lrf_ssr:
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    fmul    s0, s0, s6                  // mean(x^2)
    fadd    s0, s0, s5                  // + eps
    fsqrt   s0, s0                      // rms
    fdiv    s0, s7, s0                  // inv_rms
    str     s0, [x9, x12, lsl #2]
    dup     v2.4s, v0.s[0]
    mov     x11, xzr
.Lrf_sc:
    cmp     x11, x22
    b.hs    .Lrf_next
    add     x10, x16, x11
    add     x18, x15, x11
    ldr     q0, [x10]
    ldr     q1, [x10, #16]
    ldr     q3, [x18]
    ldr     q4, [x18, #16]
    fmul    v0.4s, v0.4s, v2.4s
    fmul    v1.4s, v1.4s, v2.4s
    fmul    v0.4s, v0.4s, v3.4s
    fmul    v1.4s, v1.4s, v4.4s
    add     x10, x17, x11
    str     q0, [x10]
    str     q1, [x10, #16]
    add     x11, x11, #32
    b       .Lrf_sc
.Lrf_next:
    add     x12, x12, #1
    b       .Lrf_tok
.Lrf_done:
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// void tp_rmsnorm_bwd(x0=dx, x1=dw, x2=dy, x3=x, x4=inv_rms, x5=w, [sp]=N, [sp+8]=D)
tp_rmsnorm_bwd:
    ldr     x10, [sp, #0]               // N
    ldr     x11, [sp, #8]               // D
    sub     sp, sp, #80
    stp     x0, x1, [sp]
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x10, x11, [sp, #48]
    str     x30, [sp, #64]
    adr     x0, rmsnorm_bwd_dx_worker
    mov     x1, sp
    bl      tp_run
    adr     x0, rmsnorm_bwd_dw_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #64]
    add     sp, sp, #80
    ret

rmsnorm_bwd_dx_worker:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    mov     x19, x2                     // job
    ldp     x20, x21, [x19, #48]        // N, D
    mul     x12, x20, x0
    udiv    x12, x12, x1
    add     x13, x0, #1
    mul     x13, x13, x20
    udiv    x13, x13, x1                // n1
    lsl     x22, x21, #2                // D_bytes
    scvtf   s6, x21
    ldr     s7, kf_one
    fdiv    s6, s7, s6                  // inv_D
    ldp     x8, x9, [x19]               // dx, dw(skip)
    ldr     x9, [x19, #16]              // dy
    ldp     x14, x15, [x19, #24]        // x, inv_rms
    ldr     x23, [x19, #40]             // w
.Lrdx_tok:
    cmp     x12, x13
    b.hs    .Lrdx_done
    mul     x10, x12, x22
    add     x16, x14, x10               // x_row
    add     x17, x9, x10                // dy_row
    add     x18, x8, x10                // dx_row
    // dot = sum (dy*w*x)
    movi    v0.4s, #0
    movi    v1.4s, #0
    mov     x11, xzr
.Lrdx_dot:
    cmp     x11, x22
    b.hs    .Lrdx_dotr
    add     x10, x17, x11
    ldr     q2, [x10]
    ldr     q3, [x10, #16]
    add     x10, x23, x11
    ldr     q4, [x10]
    ldr     q5, [x10, #16]
    fmul    v2.4s, v2.4s, v4.4s         // dy*w
    fmul    v3.4s, v3.4s, v5.4s
    add     x10, x16, x11
    ldr     q4, [x10]
    ldr     q5, [x10, #16]
    fmla    v0.4s, v2.4s, v4.4s
    fmla    v1.4s, v3.4s, v5.4s
    add     x11, x11, #32
    b       .Lrdx_dot
.Lrdx_dotr:
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s         // dot
    ldr     x10, [x19, #32]             // inv_rms ptr
    ldr     s2, [x10, x12, lsl #2]      // r
    fmul    s3, s2, s2                  // r^2
    fmul    s0, s0, s3                  // dot * r^2
    fmul    s0, s0, s6                  // c = dot*r^2/D
    dup     v2.4s, v2.s[0]              // r
    dup     v3.4s, v0.s[0]              // c
    mov     x11, xzr
.Lrdx_dx:
    cmp     x11, x22
    b.hs    .Lrdx_next
    add     x10, x17, x11
    ldr     q0, [x10]
    ldr     q1, [x10, #16]
    add     x10, x23, x11
    ldr     q4, [x10]
    ldr     q5, [x10, #16]
    fmul    v0.4s, v0.4s, v4.4s         // dy*w
    fmul    v1.4s, v1.4s, v5.4s
    add     x10, x16, x11
    ldr     q4, [x10]
    ldr     q5, [x10, #16]
    fmls    v0.4s, v3.4s, v4.4s         // dy*w - c*x
    fmls    v1.4s, v3.4s, v5.4s
    fmul    v0.4s, v0.4s, v2.4s         // * r
    fmul    v1.4s, v1.4s, v2.4s
    add     x10, x18, x11
    str     q0, [x10]
    str     q1, [x10, #16]
    add     x11, x11, #32
    b       .Lrdx_dx
.Lrdx_next:
    add     x12, x12, #1
    b       .Lrdx_tok
.Lrdx_done:
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

rmsnorm_bwd_dw_worker:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    mov     x19, x2                     // job
    ldp     x20, x21, [x19, #48]        // N, D
    lsr     x11, x21, #3                // n_blocks = D/8
    mul     x12, x11, x0
    udiv     x12, x12, x1
    add     x13, x0, #1
    mul     x13, x13, x11
    udiv    x13, x13, x1                // b1
    lsl     x22, x21, #2                // D_bytes
    ldr     x8, [x19, #8]               // dw
    ldr     x9, [x19, #16]              // dy
    ldr     x14, [x19, #24]             // x
    ldr     x15, [x19, #32]             // inv_rms
.Lrdw_blk:
    cmp     x12, x13
    b.hs    .Lrdw_done
    lsl     x10, x12, #5                // byte_off = blk*32
    add     x16, x8, x10
    ldr     q0, [x16]                   // dw accum (existing)
    ldr     q1, [x16, #16]
    add     x17, x9, x10                // dy_ptr
    add     x18, x14, x10               // x_ptr
    mov     x11, xzr                    // n
.Lrdw_n:
    cmp     x11, x20
    b.hs    .Lrdw_store
    ldr     s2, [x15, x11, lsl #2]      // inv_rms[n]
    dup     v2.4s, v2.s[0]
    ldr     q3, [x17]
    ldr     q4, [x17, #16]
    ldr     q5, [x18]
    ldr     q6, [x18, #16]
    fmul    v3.4s, v3.4s, v5.4s         // dy*x
    fmul    v4.4s, v4.4s, v6.4s
    fmla    v0.4s, v3.4s, v2.4s         // += dy*x*inv_rms
    fmla    v1.4s, v4.4s, v2.4s
    add     x17, x17, x22
    add     x18, x18, x22
    add     x11, x11, #1
    b       .Lrdw_n
.Lrdw_store:
    str     q0, [x16]
    str     q1, [x16, #16]
    add     x12, x12, #1
    b       .Lrdw_blk
.Lrdw_done:
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// 3. SPLIT-HALF RoPE FORWARD & BACKWARD (batched [B, T, H, hd])
// ============================================================================

// void tp_rope_batch(x0=x, x1=cos, x2=sin, x3=B, x4=T, x5=H, [sp]=hd, [sp+8]=is_bwd)
tp_rope_batch:
    ldr     x10, [sp, #0]               // hd
    ldr     x11, [sp, #8]               // is_bwd
    sub     sp, sp, #80
    stp     x0, x1, [sp]
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x10, x11, [sp, #48]
    str     x30, [sp, #64]
    adr     x0, rope_batch_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #64]
    add     sp, sp, #80
    ret

rope_batch_worker:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    mov     x19, x2                     // job
    ldr     x20, [x19, #24]             // B
    ldr     x10, [x19, #32]             // T
    mul     x20, x20, x10               // BT
    mul     x12, x20, x0
    udiv    x12, x12, x1
    add     x13, x0, #1
    mul     x13, x13, x20
    udiv    x13, x13, x1                // n1
    ldr     x8, [x19, #48]              // hd
    lsr     x9, x8, #1
    lsl     x9, x9, #2                  // half_bytes
    lsl     x10, x9, #1                 // head_bytes
    ldr     x11, [x19, #40]             // H
    mul     x14, x11, x10               // tok_bytes = H*hd*4 = D*4
    ldr     x15, [x19, #56]             // is_bwd
.Lrb_tok:
    cmp     x12, x13
    b.hs    .Lrb_done
    // t = n % T
    ldr     x10, [x19, #32]             // T
    udiv    x16, x12, x10
    msub    x16, x16, x10, x12          // t
    mul     x16, x16, x9                // t * half_bytes
    ldr     x17, [x19, #8]
    add     x17, x17, x16               // cos_t
    ldr     x18, [x19, #16]
    add     x18, x18, x16               // sin_t
    ldr     x16, [x19, #0]
    mul     x10, x12, x14
    add     x16, x16, x10               // x_tok
    ldr     x10, [x19, #48]             // hd
    lsl     x10, x10, #2                // head_bytes (recompute)
    mov     x20, x11                    // H heads
.Lrb_head:
    cbz     x20, .Lrb_next
    add     x21, x16, x9                // x2_ptr
    mov     x22, xzr                    // byte off
    cbnz    x15, .Lrb_bwd
.Lrb_fwd:
    cmp     x22, x9
    b.hs    .Lrb_hnext
    add     x23, x16, x22
    ldr     q0, [x23]                   // x1
    add     x23, x21, x22
    ldr     q1, [x23]                   // x2
    add     x23, x17, x22
    ldr     q2, [x23]                   // cos
    add     x23, x18, x22
    ldr     q3, [x23]                   // sin
    fmul    v4.4s, v0.4s, v2.4s         // x1*cos
    fmls    v4.4s, v1.4s, v3.4s         // x1*cos - x2*sin
    fmul    v5.4s, v1.4s, v2.4s         // x2*cos
    fmla    v5.4s, v0.4s, v3.4s         // x2*cos + x1*sin
    add     x23, x16, x22
    str     q4, [x23]
    add     x23, x21, x22
    str     q5, [x23]
    add     x22, x22, #16
    b       .Lrb_fwd
.Lrb_bwd:
    cmp     x22, x9
    b.hs    .Lrb_hnext
    add     x23, x16, x22
    ldr     q0, [x23]                   // dy1
    add     x23, x21, x22
    ldr     q1, [x23]                   // dy2
    add     x23, x17, x22
    ldr     q2, [x23]                   // cos
    add     x23, x18, x22
    ldr     q3, [x23]                   // sin
    fmul    v4.4s, v0.4s, v2.4s         // dy1*cos
    fmla    v4.4s, v1.4s, v3.4s         // dy1*cos + dy2*sin
    fmul    v5.4s, v1.4s, v2.4s         // dy2*cos
    fmls    v5.4s, v0.4s, v3.4s         // dy2*cos - dy1*sin
    add     x23, x16, x22
    str     q4, [x23]
    add     x23, x21, x22
    str     q5, [x23]
    add     x22, x22, #16
    b       .Lrb_bwd
.Lrb_hnext:
    add     x16, x16, x10
    subs    x20, x20, #1
    b       .Lrb_head
.Lrb_next:
    add     x12, x12, #1
    b       .Lrb_tok
.Lrb_done:
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// 4. CAUSAL MULTI-HEAD SELF-ATTENTION FORWARD & BACKWARD
// ============================================================================

// void tp_mha_fwd(x0=Q, x1=K, x2=V, x3=P, x4=out, x5=B,
//                 [sp]=T, [sp+8]=H, [sp+16]=hd, s0=scale)
tp_mha_fwd:
    ldr     x10, [sp, #0]               // T
    ldr     x11, [sp, #8]               // H
    ldr     x12, [sp, #16]              // hd
    sub     sp, sp, #96
    stp     x0, x1, [sp]
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x10, x11, [sp, #48]
    str     x12, [sp, #64]
    str     s0, [sp, #72]
    str     x30, [sp, #80]
    adr     x0, mha_fwd_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #80]
    add     sp, sp, #96
    ret

mha_fwd_worker:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    sub     sp, sp, #96
    str     x30, [sp, #88]              // save x30 (calls dot/softmax/saxpy)
    // locals: [sp+0]=job [sp+8]=bh_cur [sp+16]=bh_end [sp+24]=D_bytes [sp+32]=T_bytes
    //         [sp+40]=q_bh [sp+48]=k_bh [sp+56]=v_bh [sp+64]=out_bh [sp+72]=p_bh [sp+80]=i
    str     x2, [sp, #0]
    mov     x19, x2
    ldr     x9, [x19, #40]              // B
    ldr     x10, [x19, #56]             // H
    mul     x9, x9, x10                 // total_bh
    mul     x12, x9, x0
    udiv    x12, x12, x1
    str     x12, [sp, #8]
    add     x13, x0, #1
    mul     x13, x13, x9
    udiv    x13, x13, x1
    str     x13, [sp, #16]
    ldr     x10, [x19, #56]             // H
    ldr     x11, [x19, #64]             // hd
    mul     x10, x10, x11
    lsl     x10, x10, #2
    str     x10, [sp, #24]              // D_bytes
    ldr     x10, [x19, #48]             // T
    lsl     x10, x10, #2
    str     x10, [sp, #32]              // T_bytes
.Lmf_bh:
    ldr     x9, [sp, #8]
    ldr     x10, [sp, #16]
    cmp     x9, x10
    b.hs    .Lmf_done
    ldr     x19, [sp, #0]
    // b = bh / H, h = bh % H
    ldr     x10, [x19, #56]             // H
    udiv    x11, x9, x10
    msub    x12, x11, x10, x9           // h
    // base_off = b*T*D_bytes + h*hd*4
    ldr     x13, [x19, #48]             // T
    mul     x11, x11, x13
    ldr     x13, [sp, #24]
    mul     x11, x11, x13
    ldr     x13, [x19, #64]             // hd
    mul     x12, x12, x13
    lsl     x12, x12, #2
    add     x11, x11, x12
    ldr     x13, [x19, #0]
    add     x13, x13, x11
    str     x13, [sp, #40]              // q_bh
    ldr     x13, [x19, #8]
    add     x13, x13, x11
    str     x13, [sp, #48]              // k_bh
    ldr     x13, [x19, #16]
    add     x13, x13, x11
    str     x13, [sp, #56]              // v_bh
    ldr     x13, [x19, #32]
    add     x13, x13, x11
    str     x13, [sp, #64]              // out_bh
    // p_bh = P + bh * T * T_bytes
    ldr     x13, [x19, #48]             // T
    mul     x13, x9, x13
    ldr     x14, [sp, #32]
    mul     x13, x13, x14
    ldr     x14, [x19, #24]
    add     x13, x13, x14
    str     x13, [sp, #72]              // p_bh
    str     xzr, [sp, #80]              // i = 0
.Lmf_i:
    ldr     x20, [sp, #80]              // i
    ldr     x19, [sp, #0]
    ldr     x10, [x19, #48]             // T
    cmp     x20, x10
    b.hs    .Lmf_bhnext
    // q_i = q_bh + i*D_bytes, out_i = out_bh + i*D_bytes
    ldr     x11, [sp, #24]
    mul     x11, x20, x11
    ldr     x21, [sp, #40]
    add     x21, x21, x11               // q_i
    ldr     x22, [sp, #64]
    add     x22, x22, x11               // out_i
    // p_row = p_bh + i*T_bytes
    ldr     x11, [sp, #32]
    mul     x11, x20, x11
    ldr     x23, [sp, #72]
    add     x23, x23, x11               // p_row
    // scores[0..i]: p_row[j] = dot(q_i, k_j)*scale
    ldr     x24, [sp, #48]              // k_j
    mov     x25, xzr                    // j
.Lmf_jsc:
    cmp     x25, x20
    b.hi    .Lmf_sm
    mov     x0, x21
    mov     x1, x24
    ldr     x2, [x19, #64]              // hd
    bl      dot_8w
    ldr     s1, [x19, #72]              // scale
    fmul    s0, s0, s1
    str     s0, [x23, x25, lsl #2]
    ldr     x11, [sp, #24]
    add     x24, x24, x11
    add     x25, x25, #1
    b       .Lmf_jsc
.Lmf_sm:
    mov     x0, x23
    add     x1, x20, #1
    bl      softmax_avx2
    // zero out_i
    ldr     x19, [sp, #0]
    ldr     x11, [x19, #64]             // hd
    lsl     x11, x11, #2
    movi    v0.4s, #0
    mov     x12, xzr
.Lmf_zo:
    cmp     x12, x11
    b.hs    .Lmf_va
    str     q0, [x22, x12]
    add     x12, x12, #16
    b       .Lmf_zo
.Lmf_va:
    ldr     x24, [sp, #56]              // v_j
    mov     x25, xzr                    // j
.Lmf_jv:
    cmp     x25, x20
    b.hi    .Lmf_inext
    ldr     s0, [x23, x25, lsl #2]      // p_row[j]
    mov     x0, x22
    mov     x1, x24
    ldr     x2, [x19, #64]
    bl      saxpy_8w
    ldr     x11, [sp, #24]
    add     x24, x24, x11
    add     x25, x25, #1
    b       .Lmf_jv
.Lmf_inext:
    ldr     x11, [sp, #80]
    add     x11, x11, #1
    str     x11, [sp, #80]
    b       .Lmf_i
.Lmf_bhnext:
    ldr     x11, [sp, #8]
    add     x11, x11, #1
    str     x11, [sp, #8]
    b       .Lmf_bh
.Lmf_done:
    ldr     x30, [sp, #88]
    add     sp, sp, #96
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// void tp_mha_bwd(x0=d_out, x1=Q, x2=K, x3=V, x4=P, x5=dQ,
//                 [sp]=dK, [sp+8]=dV, [sp+16]=B, [sp+24]=T, [sp+32]=H, [sp+40]=hd, s0=scale)
tp_mha_bwd:
    // stack args at entry: [sp+0]=dK [sp+8]=dV [sp+16]=B [sp+24]=T [sp+32]=H [sp+40]=hd
    ldr     x10, [sp, #0]               // dK
    ldr     x11, [sp, #8]               // dV
    ldr     x12, [sp, #16]              // B
    ldr     x13, [sp, #24]              // T
    ldr     x14, [sp, #32]              // H
    ldr     x15, [sp, #40]              // hd
    sub     sp, sp, #112
    stp     x0, x1, [sp]                // d_out, Q
    stp     x2, x3, [sp, #16]           // K, V
    stp     x4, x5, [sp, #32]           // P, dQ
    stp     x10, x11, [sp, #48]         // dK, dV
    stp     x12, x13, [sp, #64]         // B, T
    stp     x14, x15, [sp, #80]         // H, hd
    str     s0, [sp, #96]               // scale
    str     x30, [sp, #104]
    adr     x0, mha_bwd_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #104]
    add     sp, sp, #112
    ret

mha_bwd_worker:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    // dynamic dP buffer (T*4 aligned 32) + locals via rbp frame
    mov     x19, sp                     // save sp (callee-saved anchor)
    mov     x20, x2                     // job
    sub     sp, sp, #128                // locals
    str     x30, [x19, #-128]           // save x30 (calls dot/saxpy)
    ldr     x9, [x20, #72]              // T
    lsl     x9, x9, #2
    add     x9, x9, #31
    and     x9, x9, #-32
    sub     sp, sp, x9
    mov     x9, sp
    and     x9, x9, #-32
    mov     sp, x9                      // dP buffer at [sp]
    // locals relative to x21 (= sp after fixed alloc, before dP)
    // We'll use x21 as frame base for locals
    mov     x21, sp                     // NOTE: x21 points at dP; locals above
    // Recompute: put locals at x19-128 region. Use x19 as anchor.
    // locals at [x19 - 128 + off]
    // Simpler: use dedicated regs + stack slots via x19
    // [x19-8]=job [x19-16]=bh_cur [x19-24]=bh_end [x19-32]=D_bytes [x19-40]=T_bytes
    // [x19-48]=do_bh [x19-56]=q_bh [x19-64]=k_bh [x19-72]=v_bh [x19-80]=p_bh
    // [x19-88]=dq_bh [x19-96]=dk_bh [x19-104]=dv_bh [x19-112]=i [x19-120]=dP_ptr
    str     x20, [x19, #-8]
    mov     x9, sp
    str     x9, [x19, #-120]            // dP ptr
    ldr     x9, [x20, #64]              // B
    ldr     x10, [x20, #80]             // H
    mul     x9, x9, x10                 // total_bh
    mul     x12, x9, x0
    udiv    x12, x12, x1
    str     x12, [x19, #-16]
    add     x13, x0, #1
    mul     x13, x13, x9
    udiv    x13, x13, x1
    str     x13, [x19, #-24]
    ldr     x10, [x20, #80]             // H
    ldr     x11, [x20, #88]             // hd
    mul     x10, x10, x11
    lsl     x10, x10, #2
    str     x10, [x19, #-32]            // D_bytes
    ldr     x10, [x20, #72]             // T
    lsl     x10, x10, #2
    str     x10, [x19, #-40]            // T_bytes
.Lmb_bh:
    ldr     x9, [x19, #-16]
    ldr     x10, [x19, #-24]
    cmp     x9, x10
    b.hs    .Lmb_done
    ldr     x20, [x19, #-8]
    ldr     x10, [x20, #80]             // H
    udiv    x11, x9, x10
    msub    x12, x11, x10, x9           // h
    ldr     x13, [x20, #72]             // T
    mul     x11, x11, x13
    ldr     x13, [x19, #-32]
    mul     x11, x11, x13
    ldr     x13, [x20, #88]             // hd
    mul     x12, x12, x13
    lsl     x12, x12, #2
    add     x11, x11, x12
    ldr     x13, [x20, #0]
    add     x13, x13, x11
    str     x13, [x19, #-48]            // do_bh
    ldr     x13, [x20, #8]
    add     x13, x13, x11
    str     x13, [x19, #-56]            // q_bh
    ldr     x13, [x20, #16]
    add     x13, x13, x11
    str     x13, [x19, #-64]            // k_bh
    ldr     x13, [x20, #24]
    add     x13, x13, x11
    str     x13, [x19, #-72]            // v_bh
    ldr     x13, [x20, #40]
    add     x13, x13, x11
    str     x13, [x19, #-88]            // dq_bh
    ldr     x13, [x20, #48]
    add     x13, x13, x11
    str     x13, [x19, #-96]            // dk_bh
    ldr     x13, [x20, #56]
    add     x13, x13, x11
    str     x13, [x19, #-104]           // dv_bh
    // p_bh = P + bh * T * T_bytes
    ldr     x13, [x20, #72]
    mul     x13, x9, x13
    ldr     x14, [x19, #-40]
    mul     x13, x13, x14
    ldr     x14, [x20, #32]
    add     x13, x13, x14
    str     x13, [x19, #-80]            // p_bh
    // zero dK_bh, dV_bh for all j
    ldr     x16, [x19, #-96]            // dk_j
    ldr     x17, [x19, #-104]           // dv_j
    ldr     x10, [x20, #72]             // T
    ldr     x11, [x20, #88]             // hd
    lsl     x11, x11, #2                // hd_bytes
    movi    v0.4s, #0
.Lmb_zkv:
    cbz     x10, .Lmb_starti
    mov     x12, xzr
.Lmb_zkv_d:
    cmp     x12, x11
    b.hs    .Lmb_zkv_n
    str     q0, [x16, x12]
    str     q0, [x17, x12]
    add     x12, x12, #16
    b       .Lmb_zkv_d
.Lmb_zkv_n:
    ldr     x13, [x19, #-32]
    add     x16, x16, x13
    add     x17, x17, x13
    subs    x10, x10, #1
    b       .Lmb_zkv
.Lmb_starti:
    str     xzr, [x19, #-112]           // i = 0
.Lmb_i:
    ldr     x20, [x19, #-112]           // i
    ldr     x10, [x19, #-8]
    ldr     x11, [x10, #72]             // T
    cmp     x20, x11
    b.hs    .Lmb_bhnext
    // do_i, p_row, dP
    ldr     x11, [x19, #-32]
    mul     x11, x20, x11
    ldr     x21, [x19, #-48]
    add     x21, x21, x11               // do_i
    ldr     x11, [x19, #-40]
    mul     x11, x20, x11
    ldr     x23, [x19, #-80]
    add     x23, x23, x11               // p_row
    ldr     x22, [x19, #-120]           // dP
    // Pass 1: dP[j] = dot(do_i, v_j); dV_j += p_row[j]*do_i
    ldr     x24, [x19, #-72]            // v_j
    ldr     x25, [x19, #-104]           // dv_j
    mov     x26, xzr                    // j
.Lmb_p1:
    cmp     x26, x20
    b.hi    .Lmb_p2
    mov     x0, x21
    mov     x1, x24
    ldr     x2, [x10, #88]              // hd
    bl      dot_8w
    str     s0, [x22, x26, lsl #2]      // dP[j]
    ldr     s0, [x23, x26, lsl #2]      // p_row[j]
    mov     x0, x25
    mov     x1, x21
    ldr     x2, [x10, #88]
    bl      saxpy_8w
    ldr     x11, [x19, #-32]
    add     x24, x24, x11
    add     x25, x25, x11
    add     x26, x26, #1
    b       .Lmb_p1
.Lmb_p2:
    // dot_p_dp = sum P[j]*dP[j]
    fmov    s2, wzr
    mov     x26, xzr
.Lmb_p2d:
    cmp     x26, x20
    b.hi    .Lmb_p2ds
    ldr     s0, [x23, x26, lsl #2]
    ldr     s1, [x22, x26, lsl #2]
    fmadd   s2, s0, s1, s2
    add     x26, x26, #1
    b       .Lmb_p2d
.Lmb_p2ds:
    ldr     s3, [x10, #96]              // scale
    mov     x26, xzr
.Lmb_p2dsl:
    cmp     x26, x20
    b.hi    .Lmb_p3
    ldr     s0, [x22, x26, lsl #2]      // dP[j]
    fsub    s0, s0, s2                  // - dot_p_dp
    ldr     s1, [x23, x26, lsl #2]      // P[j]
    fmul    s0, s0, s1
    fmul    s0, s0, s3                  // * scale
    str     s0, [x22, x26, lsl #2]      // dS[j]
    add     x26, x26, #1
    b       .Lmb_p2dsl
.Lmb_p3:
    // dq_i = sum dS[j]*K_j ; dK_j += dS[j]*q_i
    ldr     x11, [x19, #-32]
    mul     x11, x20, x11
    ldr     x21, [x19, #-88]
    add     x21, x21, x11               // dq_i
    ldr     x23, [x19, #-56]
    add     x23, x23, x11               // q_i
    // zero dq_i
    ldr     x10, [x19, #-8]
    ldr     x11, [x10, #88]             // hd
    lsl     x11, x11, #2
    movi    v0.4s, #0
    mov     x12, xzr
.Lmb_zdq:
    cmp     x12, x11
    b.hs    .Lmb_p3s
    str     q0, [x21, x12]
    add     x12, x12, #16
    b       .Lmb_zdq
.Lmb_p3s:
    ldr     x24, [x19, #-64]            // k_j
    ldr     x25, [x19, #-96]            // dk_j
    mov     x26, xzr                    // j
.Lmb_p3l:
    cmp     x26, x20
    b.hi    .Lmb_inext
    ldr     s0, [x22, x26, lsl #2]      // dS[j]
    mov     x0, x21
    mov     x1, x24
    ldr     x2, [x10, #88]
    bl      saxpy_8w
    ldr     s0, [x22, x26, lsl #2]
    mov     x0, x25
    mov     x1, x23
    ldr     x2, [x10, #88]
    bl      saxpy_8w
    ldr     x11, [x19, #-32]
    add     x24, x24, x11
    add     x25, x25, x11
    add     x26, x26, #1
    b       .Lmb_p3l
.Lmb_inext:
    ldr     x11, [x19, #-112]
    add     x11, x11, #1
    str     x11, [x19, #-112]
    b       .Lmb_i
.Lmb_bhnext:
    ldr     x11, [x19, #-16]
    add     x11, x11, #1
    str     x11, [x19, #-16]
    b       .Lmb_bh
.Lmb_done:
    mov     sp, x19
    ldr     x30, [x19, #-128]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// ============================================================================
// 5. SwiGLU FORWARD & BACKWARD
// ============================================================================

// void tp_swiglu_fwd(x0=act, x1=gate, x2=up, x3=n)   (n multiple of 8)
tp_swiglu_fwd:
    sub     sp, sp, #48
    stp     x0, x1, [sp]
    stp     x2, x3, [sp, #16]
    str     x30, [sp, #32]
    adr     x0, swiglu_fwd_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #32]
    add     sp, sp, #48
    ret

swiglu_fwd_worker:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    ldp     x8, x9, [x2]                // act, gate
    ldr     x10, [x2, #16]              // up
    ldr     x11, [x2, #24]              // n
    lsr     x11, x11, #3                // n_blocks
    mul     x12, x11, x0
    udiv    x12, x12, x1
    lsl     x12, x12, #5                // off0
    add     x13, x0, #1
    mul     x13, x13, x11
    udiv    x13, x13, x1
    lsl     x13, x13, #5                // off1
    ldr     s8, ki_abs_mask
    dup     v8.4s, v8.s[0]
    ldr     s9, ki_sign_mask
    dup     v9.4s, v9.s[0]
    ldr     s10, kf_one
    dup     v10.4s, v10.s[0]
.Lsf_lp:
    cmp     x12, x13
    b.hs    .Lsf_done
    add     x14, x9, x12
    ldr     q6, [x14]                   // g
    add     x14, x10, x12
    ldr     q7, [x14]                   // u
    and     v0.16b, v6.16b, v8.16b      // |g|
    eor     v0.16b, v0.16b, v9.16b      // -|g|
    orr     v16.16b, v6.16b, v6.16b     // save g
    orr     v17.16b, v7.16b, v7.16b     // save u
    bl      fast_expf_avx2              // e = exp(-|g|)
    orr     v6.16b, v16.16b, v16.16b
    orr     v7.16b, v17.16b, v17.16b
    cmlt    v1.4s, v6.4s, #0            // sign mask
    bsl     v1.16b, v0.16b, v10.16b     // (g<0)?e:1.0
    fadd    v0.4s, v0.4s, v10.4s        // 1+e
    fmul    v1.4s, v1.4s, v6.4s         // g*num
    fdiv    v1.4s, v1.4s, v0.4s         // silu(g)
    fmul    v1.4s, v1.4s, v7.4s         // *u
    add     x14, x8, x12
    str     q1, [x14]
    add     x12, x12, #16
    b       .Lsf_lp
.Lsf_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// void tp_swiglu_bwd(x0=d_gate, x1=d_up, x2=d_act, x3=gate, x4=up, x5=n)
tp_swiglu_bwd:
    sub     sp, sp, #64
    stp     x0, x1, [sp]
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    str     x30, [sp, #48]
    adr     x0, swiglu_bwd_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #48]
    add     sp, sp, #64
    ret

swiglu_bwd_worker:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    ldp     x8, x9, [x2]                // d_gate, d_up
    ldr     x10, [x2, #16]              // d_act
    ldp     x14, x15, [x2, #24]         // gate, up
    ldr     x11, [x2, #40]              // n
    lsr     x11, x11, #3
    mul     x12, x11, x0
    udiv    x12, x12, x1
    lsl     x12, x12, #5
    add     x13, x0, #1
    mul     x13, x13, x11
    udiv    x13, x13, x1
    lsl     x13, x13, #5
    ldr     s8, ki_abs_mask
    dup     v8.4s, v8.s[0]
    ldr     s9, ki_sign_mask
    dup     v9.4s, v9.s[0]
    ldr     s10, kf_one
    dup     v10.4s, v10.s[0]
.Lsb_lp:
    cmp     x12, x13
    b.hs    .Lsb_done
    add     x16, x14, x12
    ldr     q6, [x16]                   // g
    add     x16, x15, x12
    ldr     q7, [x16]                   // u
    add     x16, x10, x12
    ldr     q11, [x16]                  // d_act
    and     v0.16b, v6.16b, v8.16b
    eor     v0.16b, v0.16b, v9.16b
    orr     v16.16b, v6.16b, v6.16b
    orr     v17.16b, v7.16b, v7.16b
    orr     v18.16b, v11.16b, v11.16b
    bl      fast_expf_avx2              // e
    orr     v6.16b, v16.16b, v16.16b
    orr     v7.16b, v17.16b, v17.16b
    orr     v11.16b, v18.16b, v18.16b
    fadd    v1.4s, v0.4s, v10.4s        // 1+e
    fdiv    v1.4s, v10.4s, v1.4s        // inv = 1/(1+e)
    cmlt    v2.4s, v6.4s, #0
    bsl     v2.16b, v0.16b, v10.16b     // (g<0)?e:1.0
    fmul    v2.4s, v2.4s, v1.4s         // sig
    // oms = 1 - sig = ((g<0)?1.0:e)*inv
    cmlt    v3.4s, v6.4s, #0
    bsl     v3.16b, v10.16b, v0.16b     // (g<0)?1.0:e
    fmul    v3.4s, v3.4s, v1.4s         // 1-sig
    // d_up = d_act * g * sig
    fmul    v4.4s, v6.4s, v2.4s         // silu(g) = g*sig
    fmul    v4.4s, v4.4s, v11.4s        // d_act*silu(g)
    add     x16, x9, x12
    str     q4, [x16]
    // d_gate = d_act * u * sig * (1 + g*(1-sig))
    orr     v4.16b, v10.16b, v10.16b    // 1.0
    fmla    v4.4s, v6.4s, v3.4s         // t = 1.0 + g*oms  (== vfmadd213ps)
    fmul    v3.4s, v2.4s, v4.4s         // d_silu = sig * t
    fmul    v3.4s, v3.4s, v7.4s         // u * d_silu
    fmul    v3.4s, v3.4s, v11.4s        // d_act * u * d_silu
    add     x16, x8, x12
    str     q3, [x16]
    add     x12, x12, #16
    b       .Lsb_lp
.Lsb_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// 6. CROSS-ENTROPY LOSS FORWARD + BACKWARD
// ============================================================================

// float tp_cross_entropy_fwd_bwd(x0=logits, x1=losses, x2=targets, x3=N, x4=V,
//                                x5=write_dlogits) -> s0 (mean loss f32)
tp_cross_entropy_fwd_bwd:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    sub     sp, sp, #64
    stp     x0, x1, [sp]
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    mov     x19, x1                     // losses_out
    mov     x20, x3                     // N
    adr     x0, ce_worker
    mov     x1, sp
    bl      tp_run
    // deterministic sequential FP64 mean over losses[0..N-1]
    fmov    d0, xzr
    mov     x9, xzr
.Lce_mean:
    cmp     x9, x20
    b.hs    .Lce_meand
    ldr     s1, [x19, x9, lsl #2]
    fcvt    d1, s1
    fadd    d0, d0, d1
    add     x9, x9, #1
    b       .Lce_mean
.Lce_meand:
    scvtf   d1, x20
    fdiv    d0, d0, d1
    fcvt    s0, d0
    add     sp, sp, #64
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

ce_worker:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    sub     sp, sp, #48
    // locals: [sp+0]=job [sp+8]=V_bytes [sp+16]=inv_N(f32) [sp+24]=target_logit(f32)
    //         [sp+28]=target_id(u32) [sp+32]=max(f32) [sp+36]=sum_exp(f32)
    str     x2, [sp, #0]
    mov     x19, x2
    ldp     x20, x21, [x19, #24]        // N, V
    mul     x12, x20, x0
    udiv    x12, x12, x1
    add     x13, x0, #1
    mul     x13, x13, x20
    udiv    x13, x13, x1                // n1
    lsl     x11, x21, #2
    str     x11, [sp, #8]               // V_bytes
    scvtf   s0, x20
    ldr     s1, kf_one
    fdiv    s1, s1, s0
    str     s1, [sp, #16]               // inv_N
.Lcew_tok:
    cmp     x12, x13
    b.hs    .Lcew_done
    ldr     x19, [sp, #0]
    ldr     x21, [x19, #32]             // V
    ldr     x11, [sp, #8]
    mul     x11, x12, x11
    ldr     x22, [x19, #0]
    add     x22, x22, x11               // row = &logits[n,0]
    // save target_id and target_logit
    ldr     x10, [x19, #16]
    ldr     w10, [x10, x12, lsl #2]     // target_id
    str     w10, [sp, #28]
    ldr     s0, [x22, w10, uxtw #2]
    str     s0, [sp, #24]               // target_logit
    // max logit
    ldr     s6, [x22]
    mov     x11, #1
.Lcew_max:
    cmp     x11, x21
    b.hs    .Lcew_maxd
    ldr     s0, [x22, x11, lsl #2]
    fmax    s6, s6, s0
    add     x11, x11, #1
    b       .Lcew_max
.Lcew_maxd:
    dup     v6.4s, v6.s[0]              // max (preserved across exp)
    movi    v7.4s, #0                   // sum_exp lo
    movi    v17.4s, #0                  // sum_exp hi
    mov     x11, xzr
.Lcew_e8:
    add     x10, x11, #8
    cmp     x10, x21
    b.hi    .Lcew_ered
    add     x23, x22, x11, lsl #2
    ldr     q0, [x23]
    ldr     q1, [x23, #16]
    fsub    v0.4s, v0.4s, v6.4s
    fsub    v1.4s, v1.4s, v6.4s
    orr     v16.16b, v1.16b, v1.16b
    bl      fast_expf_avx2
    str     q0, [x23]
    fadd    v7.4s, v7.4s, v0.4s
    orr     v0.16b, v16.16b, v16.16b
    bl      fast_expf_avx2
    str     q0, [x23, #16]
    fadd    v17.4s, v17.4s, v0.4s
    add     x11, x11, #8
    b       .Lcew_e8
.Lcew_ered:
    fadd    v7.4s, v7.4s, v17.4s
    faddp   v7.4s, v7.4s, v7.4s
    faddp   v7.4s, v7.4s, v7.4s
.Lcew_e1:
    cmp     x11, x21
    b.hs    .Lcew_edone
    ldr     s0, [x22, x11, lsl #2]
    fsub    s0, s0, s6
    bl      fast_expf_scalar
    str     s0, [x22, x11, lsl #2]
    fadd    s7, s7, s0
    add     x11, x11, #1
    b       .Lcew_e1
.Lcew_edone:
    // loss_n = max + log(sum_exp) - target_logit  (FP64)
    fcvt    d0, s7
    str     s6, [sp, #32]               // save max
    str     s7, [sp, #36]               // save sum_exp
    bl      log_f64
    ldr     s1, [sp, #32]
    fcvt    d1, s1
    fadd    d0, d0, d1                  // + max
    ldr     s1, [sp, #24]
    fcvt    d1, s1
    fsub    d0, d0, d1                  // - target_logit
    fcvt    s0, d0
    ldr     x19, [sp, #0]
    ldr     x10, [x19, #8]
    str     s0, [x10, x12, lsl #2]      // losses_out[n]
    // write d_logits = (p - y)/N if requested
    ldr     x10, [x19, #40]
    cbz     x10, .Lcew_next
    ldr     s1, [sp, #16]               // inv_N
    ldr     s0, [sp, #36]               // sum_exp
    fdiv    s0, s1, s0                  // scale = inv_N / sum_exp
    dup     v2.4s, v0.s[0]
    mov     x11, xzr
.Lcew_s8:
    add     x10, x11, #8
    cmp     x10, x21
    b.hi    .Lcew_s1
    add     x23, x22, x11, lsl #2
    ldr     q0, [x23]
    ldr     q1, [x23, #16]
    fmul    v0.4s, v0.4s, v2.4s
    fmul    v1.4s, v1.4s, v2.4s
    str     q0, [x23]
    str     q1, [x23, #16]
    add     x11, x11, #8
    b       .Lcew_s8
.Lcew_s1:
    cmp     x11, x21
    b.hs    .Lcew_subt
    ldr     s0, [x22, x11, lsl #2]
    fmul    s0, s0, s2
    str     s0, [x22, x11, lsl #2]
    add     x11, x11, #1
    b       .Lcew_s1
.Lcew_subt:
    ldr     w10, [sp, #28]              // target_id
    ldr     s0, [x22, w10, uxtw #2]
    ldr     s1, [sp, #16]               // inv_N
    fsub    s0, s0, s1
    str     s0, [x22, w10, uxtw #2]
.Lcew_next:
    add     x12, x12, #1
    b       .Lcew_tok
.Lcew_done:
    add     sp, sp, #48
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

// ============================================================================
// 7. GRAD L2 NORM, VEC SCALE, ADAMW
// ============================================================================

// float tp_grad_norm(x0=grads, x1=n_params) -> s0
tp_grad_norm:
    sub     sp, sp, #32
    stp     x0, x1, [sp]
    str     x30, [sp, #16]
    adr     x0, grad_norm_worker
    mov     x1, sp
    bl      tp_run
    bl      tp_get_threads
    mov     x9, x0                      // n_threads
    adr     x10, gn_partials
    fmov    d0, xzr
    mov     x11, xzr
.Lgn_red:
    cmp     x11, x9
    b.hs    .Lgn_sqrt
    add     x12, x10, x11, lsl #6
    ldr     d1, [x12]
    fadd    d0, d0, d1
    add     x11, x11, #1
    b       .Lgn_red
.Lgn_sqrt:
    fsqrt   d0, d0
    fcvt    s0, d0
    ldr     x30, [sp, #16]
    add     sp, sp, #32
    ret

grad_norm_worker:
    stp     x19, x20, [sp, #-16]!
    ldp     x8, x9, [x2]                // grads, n_params
    mul     x10, x9, x0
    udiv    x10, x10, x1                // i0
    add     x11, x0, #1
    mul     x11, x11, x9
    udiv    x11, x11, x1                // i1
    // 4x f64 accumulators: v0=[l0,l1] v1=[l2,l3] v2=[l4,l5] v3=[l6,l7]
    movi    v0.2d, #0
    movi    v1.2d, #0
    movi    v2.2d, #0
    movi    v3.2d, #0
.Lgnw_8:
    add     x12, x10, #8
    cmp     x12, x11
    b.hi    .Lgnw_red
    add     x13, x8, x10, lsl #2
    ldr     q4, [x13]                   // g[i..i+3]
    ldr     q5, [x13, #16]              // g[i+4..i+7]
    fcvtl   v6.2d, v4.2s                // [g0,g1] f64
    fcvtl2  v7.2d, v4.4s                // [g2,g3]
    fcvtl   v16.2d, v5.2s               // [g4,g5]
    fcvtl2  v17.2d, v5.4s               // [g6,g7]
    fmla    v0.2d, v6.2d, v6.2d
    fmla    v1.2d, v7.2d, v7.2d
    fmla    v2.2d, v16.2d, v16.2d
    fmla    v3.2d, v17.2d, v17.2d
    add     x10, x10, #8
    b       .Lgnw_8
.Lgnw_red:
    fadd    v0.2d, v0.2d, v2.2d         // ymm0 += ymm1 (lanes 0,1)
    fadd    v1.2d, v1.2d, v3.2d         // lanes 2,3
    fadd    v0.2d, v0.2d, v1.2d         // extract hi128 + vaddpd
    faddp   d0, v0.2d                   // vhaddpd
.Lgnw_1:
    cmp     x10, x11
    b.hs    .Lgnw_store
    ldr     s1, [x8, x10, lsl #2]
    fcvt    d1, s1
    fmadd   d0, d1, d1, d0
    add     x10, x10, #1
    b       .Lgnw_1
.Lgnw_store:
    adr     x9, gn_partials
    add     x9, x9, x0, lsl #6
    str     d0, [x9]
    ldp     x19, x20, [sp], #16
    ret

// void tp_vec_scale(x0=x, x1=n, s0=scale)
tp_vec_scale:
    sub     sp, sp, #32
    stp     x0, x1, [sp]
    str     s0, [sp, #16]
    str     x30, [sp, #24]
    adr     x0, vec_scale_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #24]
    add     sp, sp, #32
    ret

vec_scale_worker:
    ldr     x8, [x2, #0]
    ldr     x9, [x2, #8]
    ldr     s2, [x2, #16]
    dup     v2.4s, v2.s[0]
    mul     x10, x9, x0
    udiv    x10, x10, x1
    add     x11, x0, #1
    mul     x11, x11, x9
    udiv    x11, x11, x1
.Lvsw_8:
    add     x12, x10, #8
    cmp     x12, x11
    b.hi    .Lvsw_1
    add     x13, x8, x10, lsl #2
    ldr     q0, [x13]
    ldr     q1, [x13, #16]
    fmul    v0.4s, v0.4s, v2.4s
    fmul    v1.4s, v1.4s, v2.4s
    str     q0, [x13]
    str     q1, [x13, #16]
    add     x10, x10, #8
    b       .Lvsw_8
.Lvsw_1:
    cmp     x10, x11
    b.hs    .Lvsw_d
    ldr     s0, [x8, x10, lsl #2]
    fmul    s0, s0, s2
    str     s0, [x8, x10, lsl #2]
    add     x10, x10, #1
    b       .Lvsw_1
.Lvsw_d:
    ret

// void tp_adamw_range(x0=p, x1=g, x2=m, x3=v, x4=n, s0=lr, s1=wd, s2=inv_bc1, s3=inv_bc2)
tp_adamw_range:
    sub     sp, sp, #80
    stp     x0, x1, [sp]
    stp     x2, x3, [sp, #16]
    str     x4, [sp, #32]
    // decay_mult = 1 - lr*wd ; step_size = lr * inv_bc1
    fmul    s4, s0, s1                  // lr*wd
    ldr     s5, kf_one
    fsub    s5, s5, s4                  // decay_mult
    fmul    s6, s0, s2                  // step_size
    str     s5, [sp, #40]
    str     s6, [sp, #44]
    str     s3, [sp, #48]               // inv_bc2
    str     x30, [sp, #56]
    adr     x0, adamw_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #56]
    add     sp, sp, #80
    ret

adamw_worker:
    stp     x19, x20, [sp, #-16]!
    ldp     x8, x9, [x2]                // p, g
    ldp     x10, x11, [x2, #16]         // m, v
    ldr     x19, [x2, #32]              // n
    ldr     s8, [x2, #40]               // decay_mult
    dup     v8.4s, v8.s[0]
    ldr     s9, [x2, #44]               // step_size
    dup     v9.4s, v9.s[0]
    ldr     s10, [x2, #48]              // inv_bc2
    dup     v10.4s, v10.s[0]
    ldr     s11, kf_beta1
    dup     v11.4s, v11.s[0]
    ldr     s12, kf_1mb1
    dup     v12.4s, v12.s[0]
    ldr     s13, kf_beta2
    dup     v13.4s, v13.s[0]
    ldr     s14, kf_1mb2
    dup     v14.4s, v14.s[0]
    ldr     s15, kf_adam_eps
    dup     v15.4s, v15.s[0]
    mul     x12, x19, x0
    udiv    x12, x12, x1
    add     x13, x0, #1
    mul     x13, x13, x19
    udiv    x13, x13, x1                // i1
.Law_8:
    add     x14, x12, #4
    cmp     x14, x13
    b.hi    .Law_1
    add     x14, x8, x12, lsl #2
    ldr     q0, [x14]                   // p
    add     x15, x9, x12, lsl #2
    ldr     q1, [x15]                   // g
    add     x16, x10, x12, lsl #2
    ldr     q2, [x16]                   // m
    add     x17, x11, x12, lsl #2
    ldr     q3, [x17]                   // v
    // p *= decay_mult
    fmul    v0.4s, v0.4s, v8.4s
    // m = beta1*m + (1-beta1)*g
    fmul    v2.4s, v2.4s, v11.4s
    fmla    v2.4s, v12.4s, v1.4s
    str     q2, [x16]
    // v = beta2*v + (1-beta2)*g^2
    fmul    v4.4s, v1.4s, v1.4s
    fmul    v3.4s, v3.4s, v13.4s
    fmla    v3.4s, v14.4s, v4.4s
    str     q3, [x17]
    // denom = sqrt(v*inv_bc2) + eps
    fmul    v5.4s, v3.4s, v10.4s
    fsqrt   v5.4s, v5.4s
    fadd    v5.4s, v5.4s, v15.4s
    // p -= step_size * (m/denom)
    fdiv    v6.4s, v2.4s, v5.4s
    fmls    v0.4s, v9.4s, v6.4s
    str     q0, [x14]
    add     x12, x12, #4
    b       .Law_8
.Law_1:
    cmp     x12, x13
    b.hs    .Law_d
    ldr     s0, [x8, x12, lsl #2]
    ldr     s1, [x9, x12, lsl #2]
    ldr     s2, [x10, x12, lsl #2]
    ldr     s3, [x11, x12, lsl #2]
    fmul    s0, s0, s8
    fmul    s2, s2, s11
    fmadd   s2, s12, s1, s2
    str     s2, [x10, x12, lsl #2]
    fmul    s4, s1, s1
    fmul    s3, s3, s13
    fmadd   s3, s14, s4, s3
    str     s3, [x11, x12, lsl #2]
    fmul    s5, s3, s10
    fsqrt   s5, s5
    fadd    s5, s5, s15
    fdiv    s6, s2, s5
    fmsub   s0, s9, s6, s0              // p = p - step*m/denom  (fmsub: d=a-n*m -> wait)
    str     s0, [x8, x12, lsl #2]
    add     x12, x12, #1
    b       .Law_1
.Law_d:
    ldp     x19, x20, [sp], #16
    ret

// ============================================================================
// 8. PRNG, BOX-MULLER INIT, COSINE LR
// ============================================================================

// uint64 rng_next_u64(x0=&state) -> x0
rng_next_u64:
    ldr     x9, [x0]
    lsr     x10, x9, #12
    eor     x9, x9, x10
    lsl     x10, x9, #25
    eor     x9, x9, x10
    lsr     x10, x9, #27
    eor     x9, x9, x10
    str     x9, [x0]
    movz    x10, #0xDD1D
    movk    x10, #0x4F6C, lsl #16
    movk    x10, #0xF491, lsl #32
    movk    x10, #0x2545, lsl #48
    mul     x0, x9, x10
    ret

// void init_normal_f32(x0=dst, x1=n, s0=std, x2=&rng)
init_normal_f32:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    sub     sp, sp, #16
    mov     x19, x0                     // dst
    mov     x20, x1                     // n
    mov     x21, x2                     // rng
    fcvt    d0, s0
    str     d0, [sp]                    // std (f64)
    mov     x22, xzr                    // i
.Lin_lp:
    cmp     x22, x20
    b.hs    .Lin_done
    // u1 = ((rng>>11)+1) * 2^-53
    mov     x0, x21
    bl      rng_next_u64
    lsr     x0, x0, #11
    add     x0, x0, #1
    ucvtf   d0, x0
    ldr     d1, kd_inv_2p53
    fmul    d0, d0, d1
    bl      log_f64
    ldr     d1, kd_neg2
    fmul    d0, d0, d1
    fsqrt   d0, d0                      // r
    ldr     d1, [sp]
    fmul    d0, d0, d1                  // r*std
    str     d0, [sp, #8]
    // u2 = (rng>>11) * 2^-53
    mov     x0, x21
    bl      rng_next_u64
    lsr     x0, x0, #11
    ucvtf   d0, x0
    ldr     d1, kd_inv_2p53
    fmul    d0, d0, d1
    ldr     d1, kd_2pi
    fmul    d0, d0, d1                  // angle
    bl      fast_sincos_f64             // d0=sin, d1=cos
    ldr     d2, [sp, #8]                // r*std
    fmul    d1, d1, d2                  // z0 = r*std*cos
    fcvt    s1, d1
    str     s1, [x19, x22, lsl #2]
    add     x22, x22, #1
    cmp     x22, x20
    b.hs    .Lin_done
    fmul    d0, d0, d2                  // z1 = r*std*sin
    fcvt    s0, d0
    str     s0, [x19, x22, lsl #2]
    add     x22, x22, #1
    b       .Lin_lp
.Lin_done:
    add     sp, sp, #16
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// void init_ones_f32(x0=dst, x1=n)
init_ones_f32:
    ldr     s0, kf_one
    dup     v0.4s, v0.s[0]
    mov     x8, xzr
.Lio8:
    add     x9, x8, #8
    cmp     x9, x1
    b.hi    .Lio1
    add     x10, x0, x8, lsl #2
    str     q0, [x10]
    str     q0, [x10, #16]
    add     x8, x8, #8
    b       .Lio8
.Lio1:
    cmp     x8, x1
    b.hs    .Liod
    str     s0, [x0, x8, lsl #2]
    add     x8, x8, #1
    b       .Lio1
.Liod:
    ret

// float compute_lr(x0=step, x1=total, x2=warmup, s0=max_lr) -> s0
compute_lr:
    sub     sp, sp, #32
    str     x30, [sp, #16]              // save x30 (calls fast_sincos_f64)
    fcvt    d0, s0
    str     d0, [sp]                    // max_lr (f64)
    // warmup
    cbz     x2, .Lcl_cos
    cmp     x0, x2
    b.hs    .Lcl_cos
    add     x9, x0, #1
    scvtf   d1, x9
    scvtf   d2, x2
    fdiv    d1, d1, d2
    fmul    d0, d0, d1
    fcvt    s0, d0
    ldr     x30, [sp, #16]
    add     sp, sp, #32
    ret
.Lcl_cos:
    cmp     x1, x2
    b.ls    .Lcl_max
    cmp     x1, #1
    b.ls    .Lcl_max
    sub     x9, x0, x2                  // step - warmup
    sub     x10, x1, x2                 // decay_steps
    scvtf   d0, x9
    scvtf   d1, x10
    fdiv    d0, d0, d1
    ldr     d1, kd_one
    fmin    d0, d0, d1                  // min(1.0, progress)
    ldr     d1, kd_pi
    fmul    d0, d0, d1                  // pi*progress
    bl      fast_sincos_f64             // d1 = cos
    ldr     d0, kd_one
    fadd    d1, d1, d0                  // 1 + cos
    ldr     d0, kd_half
    fmul    d1, d1, d0                  // coeff = 0.5*(1+cos)
    ldr     d0, kd_0p9
    fmul    d1, d1, d0
    ldr     d0, kd_0p1
    fadd    d1, d1, d0                  // 0.1 + 0.9*coeff
    ldr     d0, [sp]
    fmul    d0, d1, d0
    fcvt    s0, d0
    ldr     x30, [sp, #16]
    add     sp, sp, #32
    ret
.Lcl_max:
    ldr     d0, [sp]
    fcvt    s0, d0
    ldr     x30, [sp, #16]
    add     sp, sp, #32
    ret

// ============================================================================
.section .rodata
.balign 16
kf_one:       .word 0x3F800000
kf_beta1:     .word 0x3F666666      // 0.9
kf_1mb1:      .word 0x3DCCCCCD      // 0.1
kf_beta2:     .word 0x3F7FBE77      // 0.999
kf_1mb2:      .word 0x3A83126F      // 0.001
kf_adam_eps:  .word 0x322BCC77      // 1e-8
ki_abs_mask:  .word 0x7FFFFFFF
ki_sign_mask: .word 0x80000000
.balign 8
kd_one:       .xword 0x3FF0000000000000
kd_half:      .xword 0x3FE0000000000000
kd_0p1:       .xword 0x3FB999999999999A
kd_0p9:       .xword 0x3FECCCCCCCCCCCCD
kd_neg2:      .xword 0xC000000000000000
kd_pi:        .xword 0x400921FB54442D18
kd_2pi:       .xword 0x401921FB54442D18
kd_inv_2p53:  .xword 0x3CA0000000000000

.section .bss
.balign 64
gn_partials:  .skip MAX_THREADS * 64
