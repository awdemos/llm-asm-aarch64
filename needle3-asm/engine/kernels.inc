// needle3-asm — shared NEON fp32 kernels (included by engine harnesses)
//
// Register conventions (AAPCS-ish, but FP regs are all caller-saved here):
//   - all kernels preserve x19-x28 unless stated otherwise
//   - vexp4:  in/out v0; clobbers v1-v3 ONLY (x9 preserved)
//   - softmax_row: preserves v4/v5 (saves them); calls vexp4
//   - ssigmoid (in needle.S): clobbers v0-v3
//   - attn_core: clobbers v0-v17 (acc in v0-v15)

// attention() param block
    .equ PB_X,    0
    .equ PB_WQ,   8
    .equ PB_WK,   16
    .equ PB_WV,   24
    .equ PB_WG,   32
    .equ PB_WO,   40
    .equ PB_QN,   48
    .equ PB_KN,   56
    .equ PB_QT,   64
    .equ PB_KT,   72
    .equ PB_VT,   80
    .equ PB_COS,  88
    .equ PB_SIN,  96
    .equ PB_T,    104
    .equ PB_OUT,  112
    .equ PB_WS,   120

// hadamard_mlp() param block
    .equ MPB_X,      0
    .equ MPB_CONDV,  8
    .equ MPB_CONDU, 16
    .equ MPB_D1,     24
    .equ MPB_D2,     32
    .equ MPB_D3,     40
    .equ MPB_D4,     48
    .equ MPB_B2,     56
    .equ MPB_W1A,    64
    .equ MPB_W1B,    72
    .equ MPB_W2A,    80
    .equ MPB_W2B,    88
    .equ MPB_W3A,    96
    .equ MPB_W3B,    104
    .equ MPB_P1,     112
    .equ MPB_P2,     120
    .equ MPB_T,      128
    .equ MPB_OUT,    136
    .equ MPB_WS,     144
    .section .text

    .equ EPS_BITS,   0x358637bd        // 1e-6 fp32
    .equ INV_SQRT48, 0x3e13cd3a        // 1/sqrt(48) fp32

// ----------------------------------------------------------------------------
// matmul(x0=A[T,K], x1=B[K,N], x2=C[T,N], x3=T, x4=K, x5=N)   N % 4 == 0
// C[t,n] = sum_k A[t,k] * B[k,n]
// ----------------------------------------------------------------------------
matmul:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    mov     x19, x0                    // A
    mov     x20, x1                    // B
    mov     x21, x2                    // C
    mov     x22, x3                    // T
    mov     x23, x4                    // K
    mov     x24, x5                    // N
.Lmm_t:
    cbz     x22, .Lmm_done
    mov     x9, xzr                    // n0
.Lmm_n:
    cmp     x9, x24
    b.ge    .Lmm_tnext
    movi    v0.4s, #0
    mov     x10, xzr                   // k
.Lmm_k:
    cmp     x10, x23
    b.ge    .Lmm_store
    ldr     s1, [x19, x10, lsl #2]     // A[t,k]
    dup     v1.4s, v1.s[0]
    mul     x11, x10, x24
    add     x11, x11, x9
    add     x11, x20, x11, lsl #2
    ldr     q2, [x11]                  // B[k, n0..n0+3]
    fmla    v0.4s, v1.4s, v2.4s
    add     x10, x10, #1
    b       .Lmm_k
.Lmm_store:
    add     x11, x21, x9, lsl #2
    str     q0, [x11]
    add     x9, x9, #4
    b       .Lmm_n
.Lmm_tnext:
    lsl     x10, x23, #2
    add     x19, x19, x10              // A += K
    lsl     x10, x24, #2
    add     x21, x21, x10              // C += N
    sub     x22, x22, #1
    b       .Lmm_t
.Lmm_done:
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// conv3(x0=in[T,C], x1=taps[3,C], x2=out[T,C], x3=T, x4=C)   C % 4 == 0
// out[t,c] = taps[0,c]*in[t,c] + taps[1,c]*in[t-1,c] + taps[2,c]*in[t-2,c]
// ----------------------------------------------------------------------------
conv3:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                    // in (row t)
    mov     x20, x1                    // taps
    mov     x21, x2                    // out
    mov     x22, x3                    // T
    mov     x23, x4                    // C
    mov     x9, xzr                    // t
.Lc3_t:
    cmp     x9, x22
    b.ge    .Lc3_done
    mov     x10, xzr                   // c
.Lc3_c:
    cmp     x10, x23
    b.ge    .Lc3_tnext
    // v = taps[0,c] * in[t,c]
    add     x13, x20, x10, lsl #2
    ldr     q0, [x13]                  // taps[0,c..]
    add     x13, x19, x10, lsl #2
    ldr     q1, [x13]                  // in[t,c..]
    fmul    v0.4s, v0.4s, v1.4s
    // + taps[1,c] * in[t-1,c]  (t>=1)
    cbz     x9, .Lc3_tap2
    lsl     x11, x23, #2
    sub     x11, x19, x11              // in[t-1]
    add     x12, x20, x23, lsl #2      // taps[1]
    add     x13, x12, x10, lsl #2
    ldr     q2, [x13]
    add     x13, x11, x10, lsl #2
    ldr     q3, [x13]
    fmla    v0.4s, v2.4s, v3.4s
    // + taps[2,c] * in[t-2,c]  (t>=2)
    cmp     x9, #2
    b.lt    .Lc3_store
    lsl     x11, x23, #2
    sub     x11, x19, x11
    sub     x11, x11, x23, lsl #2      // in[t-2]
    add     x12, x20, x23, lsl #3      // taps[2]
    add     x13, x12, x10, lsl #2
    ldr     q2, [x13]
    add     x13, x11, x10, lsl #2
    ldr     q3, [x13]
    fmla    v0.4s, v2.4s, v3.4s
    b       .Lc3_store
.Lc3_tap2:
    // t == 0: only tap 0
.Lc3_store:
    add     x13, x21, x10, lsl #2
    str     q0, [x13]
    add     x10, x10, #4
    b       .Lc3_c
.Lc3_tnext:
    lsl     x11, x23, #2
    add     x19, x19, x11
    add     x21, x21, x11
    add     x9, x9, #1
    b       .Lc3_t
.Lc3_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// headnorm(x0=in[T,H,HD], x1=scale[HD], x2=out, x3=T, x4=H, x5=HD)
// per (t,h): rms over HD; out = (1+scale)*x/rms   HD % 4 == 0
// ----------------------------------------------------------------------------
headnorm:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    mov     x19, x0                    // in
    mov     x20, x1                    // scale
    mov     x21, x2                    // out
    mov     x22, x3                    // T
    mov     x23, x4                    // H
    mov     x24, x5                    // HD
    movz    w9, #(EPS_BITS & 0xFFFF)
    movk    w9, #((EPS_BITS >> 16) & 0xFFFF), lsl #16
    fmov    s3, w9                     // eps
    fmov    s4, #1.0
    mul     x25, x23, x24              // floats per t (H*HD)
    mov     x9, xzr                    // t index counter via x22 countdown
.Lhn_t:
    cbz     x22, .Lhn_done
    mov     x10, xzr                   // h
.Lhn_h:
    cmp     x10, x23
    b.ge    .Lhn_tnext
    // ptr = in + (t*H + h)*HD ; recompute from running pointers:
    // x19/x21 point at row t; add h*HD
    lsl     x11, x24, #2
    mul     x11, x10, x11              // h*HD*4
    add     x12, x19, x11              // src
    add     x13, x21, x11              // dst
    // sum of squares
    movi    v0.4s, #0
    mov     x14, x12
    mov     x15, x24
.Lhn_ss:
    cmp     x15, #4
    b.lt    .Lhn_red
    ldr     q1, [x14], #16
    fmla    v0.4s, v1.4s, v1.4s
    sub     x15, x15, #4
    b       .Lhn_ss
.Lhn_red:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.2s, v0.2s, v0.2s        // s0 = ss
    ucvtf   s1, x24
    fdiv    s0, s0, s1
    fadd    s0, s0, s3
    fsqrt   s0, s0
    fdiv    s2, s4, s0                 // 1/rms
    dup     v2.4s, v2.s[0]
    dup     v4.4s, v4.s[0]             // 1.0 (s4 preserved? dup overwrites v4!)
    // out = (1+scale)*x*inv
    mov     x14, x12
    mov     x15, x20
    mov     x16, x13
    mov     x17, x24
.Lhn_nm:
    cmp     x17, #4
    b.lt    .Lhn_hnext
    ldr     q1, [x14], #16
    ldr     q5, [x15], #16
    fadd    v5.4s, v5.4s, v4.4s
    fmul    v1.4s, v1.4s, v5.4s
    fmul    v1.4s, v1.4s, v2.4s
    str     q1, [x16], #16
    sub     x17, x17, #4
    b       .Lhn_nm
.Lhn_hnext:
    fmov    s4, #1.0                   // restore (v4 was dup'd)
    add     x10, x10, #1
    b       .Lhn_h
.Lhn_tnext:
    lsl     x11, x25, #2
    add     x19, x19, x11
    add     x21, x21, x11
    sub     x22, x22, #1
    b       .Lhn_t
.Lhn_done:
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// rope(x0=io[T,H,48], x1=cos[T,24], x2=sin[T,24], x3=T, x4=H)
// split-half RoPE on head_dim 48 (half=24), in place
// ----------------------------------------------------------------------------
rope:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                    // io (row t)
    mov     x20, x1                    // cos (row t)
    mov     x21, x2                    // sin (row t)
    mov     x22, x3                    // T
    mov     x23, x4                    // H
.Lrp_t:
    cbz     x22, .Lrp_done
    mov     x9, xzr                    // h
.Lrp_h:
    cmp     x9, x23
    b.ge    .Lrp_tnext
    lsl     x10, x9, #7                // h*128 bytes (48*4 = 192? no: 48*4=192)
    // fix: 48 floats = 192 bytes
    movz    x10, #192
    mul     x10, x9, x10
    add     x11, x19, x10              // p = io[t,h]
    mov     x12, x20                   // cos row
    mov     x13, x21                   // sin row
    mov     x14, xzr                   // i (0..24 step 4)
.Lrp_i:
    cmp     x14, #24
    b.ge    .Lrp_hnext
    add     x16, x11, x14, lsl #2
    ldr     q0, [x16]                  // x1 = p[i..i+3]
    add     x15, x14, #24
    add     x17, x11, x15, lsl #2
    ldr     q1, [x17]                  // x2 = p[i+24..]
    add     x15, x12, x14, lsl #2
    ldr     q2, [x15]                  // cos
    add     x15, x13, x14, lsl #2
    ldr     q3, [x15]                  // sin
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s        // o1 = x1*c - x2*s
    fmul    v5.4s, v1.4s, v2.4s
    fmla    v5.4s, v0.4s, v3.4s        // o2 = x2*c + x1*s
    str     q4, [x16]
    add     x15, x14, #24
    add     x15, x11, x15, lsl #2
    str     q5, [x15]
    add     x14, x14, #4
    b       .Lrp_i
.Lrp_hnext:
    add     x9, x9, #1
    b       .Lrp_h
.Lrp_tnext:
    movz    x10, #192                  // row stride = H*48*4
    mul     x10, x23, x10
    add     x19, x19, x10
    add     x20, x20, #96              // cos row += 24*4
    add     x21, x21, #96
    sub     x22, x22, #1
    b       .Lrp_t
.Lrp_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// attn_core(x0=q[T,576], x1=k[T,96], x2=v[T,128], x3=out[T,768],
//           x4=T, x5=srow[T], x6=wrow[T])
// 12 q heads, 2 kv heads (kvh = h/6), qk_hd=48, v_hd=64, causal, scale 1/sqrt(48)
// ----------------------------------------------------------------------------
attn_core:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    mov     x19, x0                    // q
    mov     x20, x1                    // k
    mov     x21, x2                    // v
    mov     x22, x3                    // out
    mov     x23, x4                    // T
    mov     x24, x5                    // srow
    mov     x25, x6                    // wrow
    mov     x26, xzr                   // h
.Lac_h:
    cmp     x26, #12
    b.ge    .Lac_done
    mov     x27, xzr                   // t
.Lac_t:
    cmp     x27, x23
    b.ge    .Lac_hnext
    // ---- scores: srow[s] = dot48(q[t,h], k[s,kvh]) * scale, s = 0..t
    mov     x28, xzr                   // s
.Lac_s:
    cmp     x28, x27
    b.gt    .Lac_softmax
    // q row ptr = q + t*2304 + h*192
    movz    x9, #2304
    mul     x9, x27, x9
    add     x9, x19, x9
    movz    x10, #192
    mul     x10, x26, x10
    add     x9, x9, x10                // qt_row
    // k row ptr = k + s*384 + kvh*192
    movz    x10, #384
    mul     x10, x28, x10
    add     x10, x20, x10
    cmp     x26, #6
    b.lt    .Lac_kv0
    add     x10, x10, #192             // kvh=1
.Lac_kv0:
    // dot48
    movi    v0.4s, #0
    mov     x11, #12
.Lac_dot:
    ldr     q1, [x9], #16
    ldr     q2, [x10], #16
    fmla    v0.4s, v1.4s, v2.4s
    subs    x11, x11, #1
    b.ne    .Lac_dot
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.2s, v0.2s, v0.2s
    movz    w9, #(INV_SQRT48 & 0xFFFF)
    movk    w9, #((INV_SQRT48 >> 16) & 0xFFFF), lsl #16
    fmov    s1, w9
    fmul    s0, s0, s1
    str     s0, [x24, x28, lsl #2]
    add     x28, x28, #1
    b       .Lac_s
.Lac_softmax:
    // softmax_row(srow, wrow, t+1)
    mov     x0, x24
    mov     x1, x25
    add     x2, x27, #1
    bl      softmax_row
    // ---- out[t,h,:64] = sum_s wrow[s] * v[s,kvh,:64]
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
    movi    v8.4s, #0
    movi    v9.4s, #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0
    mov     x28, xzr                   // s
.Lac_ws:
    cmp     x28, x27
    b.gt    .Lac_store
    ldr     s16, [x25, x28, lsl #2]
    dup     v16.4s, v16.s[0]
    // v row ptr = v + s*512 + kvh*256
    movz    x9, #512
    mul     x9, x28, x9
    add     x9, x21, x9
    cmp     x26, #6
    b.lt    .Lac_v0
    add     x9, x9, #256
.Lac_v0:
    ldr     q17, [x9, #0]
    fmla    v0.4s, v16.4s, v17.4s
    ldr     q17, [x9, #16]
    fmla    v1.4s, v16.4s, v17.4s
    ldr     q17, [x9, #32]
    fmla    v2.4s, v16.4s, v17.4s
    ldr     q17, [x9, #48]
    fmla    v3.4s, v16.4s, v17.4s
    ldr     q17, [x9, #64]
    fmla    v4.4s, v16.4s, v17.4s
    ldr     q17, [x9, #80]
    fmla    v5.4s, v16.4s, v17.4s
    ldr     q17, [x9, #96]
    fmla    v6.4s, v16.4s, v17.4s
    ldr     q17, [x9, #112]
    fmla    v7.4s, v16.4s, v17.4s
    ldr     q17, [x9, #128]
    fmla    v8.4s, v16.4s, v17.4s
    ldr     q17, [x9, #144]
    fmla    v9.4s, v16.4s, v17.4s
    ldr     q17, [x9, #160]
    fmla    v10.4s, v16.4s, v17.4s
    ldr     q17, [x9, #176]
    fmla    v11.4s, v16.4s, v17.4s
    ldr     q17, [x9, #192]
    fmla    v12.4s, v16.4s, v17.4s
    ldr     q17, [x9, #208]
    fmla    v13.4s, v16.4s, v17.4s
    ldr     q17, [x9, #224]
    fmla    v14.4s, v16.4s, v17.4s
    ldr     q17, [x9, #240]
    fmla    v15.4s, v16.4s, v17.4s
    add     x28, x28, #1
    b       .Lac_ws
.Lac_store:
    // out row ptr = out + t*3072 + h*256
    movz    x9, #3072
    mul     x9, x27, x9
    add     x9, x22, x9
    movz    x10, #256
    mul     x10, x26, x10
    add     x9, x9, x10
    str     q0, [x9, #0]
    str     q1, [x9, #16]
    str     q2, [x9, #32]
    str     q3, [x9, #48]
    str     q4, [x9, #64]
    str     q5, [x9, #80]
    str     q6, [x9, #96]
    str     q7, [x9, #112]
    str     q8, [x9, #128]
    str     q9, [x9, #144]
    str     q10, [x9, #160]
    str     q11, [x9, #176]
    str     q12, [x9, #192]
    str     q13, [x9, #208]
    str     q14, [x9, #224]
    str     q15, [x9, #240]
    add     x27, x27, #1
    b       .Lac_t
.Lac_hnext:
    add     x26, x26, #1
    b       .Lac_h
.Lac_done:
    ldr     x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

// ----------------------------------------------------------------------------
// softmax_row(x0=srow, x1=wrow, x2=n): wrow = softmax(srow[0..n))
// ----------------------------------------------------------------------------
softmax_row:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    sub     sp, sp, #32
    stp     q4, q5, [sp]               // preserve v4/v5 for callers
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2                    // n
    // max
    ldr     s1, [x19]
    mov     x12, #1
.Lsm_max:
    cmp     x12, x21
    b.ge    .Lsm_exp
    ldr     s2, [x19, x12, lsl #2]
    fmax    s1, s1, s2
    add     x12, x12, #1
    b       .Lsm_max
.Lsm_exp:
    dup     v4.4s, v1.s[0]             // max
    movi    v5.4s, #0                  // vsum
    fmov    s6, wzr                    // tail sum = 0.0
    mov     x12, xzr                    // i
.Lsm_v:
    add     x10, x12, #4
    cmp     x10, x21
    b.gt    .Lsm_tail
    add     x11, x19, x12, lsl #2
    ldr     q0, [x11]
    fsub    v0.4s, v0.4s, v4.4s
    bl      vexp4
    add     x11, x20, x12, lsl #2
    str     q0, [x11]
    fadd    v5.4s, v5.4s, v0.4s
    add     x12, x12, #4
    b       .Lsm_v
.Lsm_tail:
    cmp     x12, x21
    b.ge    .Lsm_norm
    ldr     s0, [x19, x12, lsl #2]
    fsub    s0, s0, s4                 // s4 = lane0 of max vector (s1 was clobbered)
    dup     v0.4s, v0.s[0]
    bl      vexp4
    str     s0, [x20, x12, lsl #2]
    fadd    s6, s6, s0
    add     x12, x12, #1
    b       .Lsm_tail
.Lsm_norm:
    faddp   v5.4s, v5.4s, v5.4s
    faddp   v5.2s, v5.2s, v5.2s        // s5 = vector sum
    fadd    s5, s5, s6                 // total
    fmov    s7, #1.0
    fdiv    s5, s7, s5                 // 1/sum
    dup     v5.4s, v5.s[0]
    mov     x12, xzr
.Lsm_nv:
    add     x10, x12, #4
    cmp     x10, x21
    b.gt    .Lsm_ntail
    add     x11, x20, x12, lsl #2
    ldr     q0, [x11]
    fmul    v0.4s, v0.4s, v5.4s
    str     q0, [x11]
    add     x12, x12, #4
    b       .Lsm_nv
.Lsm_ntail:
    cmp     x12, x21
    b.ge    .Lsm_done
    ldr     s0, [x20, x12, lsl #2]
    fmul    s0, s0, s5
    str     s0, [x20, x12, lsl #2]
    add     x12, x12, #1
    b       .Lsm_ntail
.Lsm_done:
    ldp     q4, q5, [sp]
    add     sp, sp, #32
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// vexp4: v0.4s = exp(v0.4s).  clobbers v1, v2, v3 only (x9 preserved).
// exp(x) = 2^n * p(f), n = rint(x*log2e), f = x - n*ln2 (Cody-Waite),
// p = degree-5 poly for e^f.
// ----------------------------------------------------------------------------
vexp4:
    str     x9, [sp, #-16]!            // preserve x9 (used for constant loads)
    // clamp to [-87.33, 88.72]
    movz    w9, #0xa8f6
    movk    w9, #0xc2ae, lsl #16
    fmov    s1, w9
    dup     v1.4s, v1.s[0]
    fmax    v0.4s, v0.4s, v1.4s
    movz    w9, #0x70a4
    movk    w9, #0x42b1, lsl #16
    fmov    s1, w9
    dup     v1.4s, v1.s[0]
    fmin    v0.4s, v0.4s, v1.4s
    // n = rint(x * log2e)
    movz    w9, #0xaa3b
    movk    w9, #0x3fb8, lsl #16
    fmov    s1, w9
    dup     v1.4s, v1.s[0]
    fmul    v1.4s, v0.4s, v1.4s
    frintn  v2.4s, v1.4s               // n (float)
    // f = x - n*ln2_hi - n*ln2_lo
    movz    w9, #0x8000
    movk    w9, #0x3f31, lsl #16
    fmov    s3, w9
    dup     v3.4s, v3.s[0]
    fmls    v0.4s, v2.4s, v3.4s
    movz    w9, #0x8083
    movk    w9, #0xb95e, lsl #16
    fmov    s3, w9
    dup     v3.4s, v3.s[0]
    fmls    v0.4s, v2.4s, v3.4s        // f
    // p = ((((c5*f + c4)*f + c3)*f + c2)*f + 1)*f + 1
    movz    w9, #0x8889
    movk    w9, #0x3c08, lsl #16
    fmov    s1, w9
    dup     v1.4s, v1.s[0]             // p = c5
    movz    w9, #0xaaab
    movk    w9, #0x3d2a, lsl #16
    fmov    s3, w9
    dup     v3.4s, v3.s[0]             // c4
    fmul    v1.4s, v1.4s, v0.4s
    fadd    v1.4s, v1.4s, v3.4s
    movz    w9, #0xaaab
    movk    w9, #0x3e2a, lsl #16
    fmov    s3, w9
    dup     v3.4s, v3.s[0]             // c3
    fmul    v1.4s, v1.4s, v0.4s
    fadd    v1.4s, v1.4s, v3.4s
    movz    w9, #0x0000
    movk    w9, #0x3f00, lsl #16
    fmov    s3, w9
    dup     v3.4s, v3.s[0]             // c2 = 0.5
    fmul    v1.4s, v1.4s, v0.4s
    fadd    v1.4s, v1.4s, v3.4s
    fmov    s3, #1.0
    dup     v3.4s, v3.s[0]
    fmul    v1.4s, v1.4s, v0.4s
    fadd    v1.4s, v1.4s, v3.4s
    fmul    v1.4s, v1.4s, v0.4s
    fadd    v1.4s, v1.4s, v3.4s        // p
    // scale = 2^n
    fcvtzs  v2.4s, v2.4s
    movi    v3.4s, #127
    add     v2.4s, v2.4s, v3.4s
    shl     v2.4s, v2.4s, #23
    fmul    v0.4s, v1.4s, v2.4s
    ldr     x9, [sp], #16
    ret

// ----------------------------------------------------------------------------
// sigmoid_gate(x0=g, x1=att, x2=out, x3=nfloats): out = att * sigmoid(g)
// nfloats % 4 == 0
// ----------------------------------------------------------------------------
sigmoid_gate:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    fmov    s7, #1.0
.Lsg:
    cbz     x3, .Lsg_done
    ldr     q0, [x19], #16             // g
    fneg    v0.4s, v0.4s
    bl      vexp4                      // exp(-g)
    fmov    s3, #1.0
    dup     v3.4s, v3.s[0]
    fadd    v0.4s, v0.4s, v3.4s        // 1 + exp(-g)
    dup     v3.4s, v7.s[0]
    fdiv    v0.4s, v3.4s, v0.4s        // sigmoid
    ldr     q1, [x20], #16
    fmul    v0.4s, v0.4s, v1.4s
    str     q0, [x21], #16
    sub     x3, x3, #4
    b       .Lsg
.Lsg_done:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ----------------------------------------------------------------------------
// fcopy(x0=dst, x1=src, x2=nfloats)
// ----------------------------------------------------------------------------
fcopy:
    cbz     x2, .Lfc_done
.Lfc:
    ldr     s0, [x1], #4
    str     s0, [x0], #4
    sub     x2, x2, #1
    cbnz    x2, .Lfc
.Lfc_done:
    ret


// ----------------------------------------------------------------------------
// attention(x0 = param block)
// ----------------------------------------------------------------------------
attention:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    mov     x19, x0                    // pb
    ldr     x20, [x19, #PB_T]          // T
    ldr     x21, [x19, #PB_WS]         // ws
    // buffer layout in ws (bytes):
    //   q: T*576*4 | k: T*96*4 | v: T*128*4 | g: T*768*4 | o: T*768*4 |
    //   scratch: T*576*4 | srow: T*4 | wrow: T*4
    mov     x22, x21                   // q
    movz    x9, #576
    mul     x9, x20, x9
    lsl     x9, x9, #2
    add     x23, x22, x9               // k
    movz    x9, #96
    mul     x9, x20, x9
    lsl     x9, x9, #2
    add     x24, x23, x9               // v
    movz    x9, #128
    mul     x9, x20, x9
    lsl     x9, x9, #2
    add     x25, x24, x9               // g
    movz    x9, #768
    mul     x9, x20, x9
    lsl     x9, x9, #2
    add     x26, x25, x9               // o
    add     x27, x26, x9               // scratch
    movz    x9, #576
    mul     x9, x20, x9
    lsl     x9, x9, #2
    add     x28, x27, x9               // srow

    // 1) q = x @ wq
    ldr     x0, [x19, #PB_X]
    ldr     x1, [x19, #PB_WQ]
    mov     x2, x22
    mov     x3, x20
    movz    x4, #768
    movz    x5, #576
    bl      matmul
    // 2) k = x @ wk
    ldr     x0, [x19, #PB_X]
    ldr     x1, [x19, #PB_WK]
    mov     x2, x23
    mov     x3, x20
    movz    x4, #768
    movz    x5, #96
    bl      matmul
    // 3) v = x @ wv
    ldr     x0, [x19, #PB_X]
    ldr     x1, [x19, #PB_WV]
    mov     x2, x24
    mov     x3, x20
    movz    x4, #768
    movz    x5, #128
    bl      matmul
    // 4) g = x @ wg
    ldr     x0, [x19, #PB_X]
    ldr     x1, [x19, #PB_WG]
    mov     x2, x25
    mov     x3, x20
    movz    x4, #768
    movz    x5, #768
    bl      matmul

    // 5) q: conv3 -> headnorm -> rope
    mov     x0, x22
    ldr     x1, [x19, #PB_QT]
    mov     x2, x27
    mov     x3, x20
    movz    x4, #576
    bl      conv3
    mov     x0, x27
    ldr     x1, [x19, #PB_QN]
    mov     x2, x22
    mov     x3, x20
    movz    x4, #12
    movz    x5, #48
    bl      headnorm
    mov     x0, x22
    ldr     x1, [x19, #PB_COS]
    ldr     x2, [x19, #PB_SIN]
    mov     x3, x20
    movz    x4, #12
    bl      rope

    // 6) k: conv3 -> headnorm -> rope
    mov     x0, x23
    ldr     x1, [x19, #PB_KT]
    mov     x2, x27
    mov     x3, x20
    movz    x4, #96
    bl      conv3
    mov     x0, x27
    ldr     x1, [x19, #PB_KN]
    mov     x2, x23
    mov     x3, x20
    movz    x4, #2
    movz    x5, #48
    bl      headnorm
    mov     x0, x23
    ldr     x1, [x19, #PB_COS]
    ldr     x2, [x19, #PB_SIN]
    mov     x3, x20
    movz    x4, #2
    bl      rope

    // 7) v: conv3 -> copy back
    mov     x0, x24
    ldr     x1, [x19, #PB_VT]
    mov     x2, x27
    mov     x3, x20
    movz    x4, #128
    bl      conv3
    mov     x0, x24
    mov     x1, x27
    movz    x2, #128
    mul     x2, x20, x2
    bl      fcopy

    // 8) attention core -> o
    mov     x0, x22
    mov     x1, x23
    mov     x2, x24
    mov     x3, x26
    mov     x4, x20
    mov     x5, x28                    // srow
    add     x6, x28, x20, lsl #2       // wrow
    bl      attn_core

    // 9) o = o * sigmoid(g)
    mov     x0, x25
    mov     x1, x26
    mov     x2, x26
    movz    x3, #768
    mul     x3, x20, x3
    bl      sigmoid_gate

    // 10) out = o @ wo
    mov     x0, x26
    ldr     x1, [x19, #PB_WO]
    ldr     x2, [x19, #PB_OUT]
    mov     x3, x20
    movz    x4, #768
    movz    x5, #768
    bl      matmul

    ldr     x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret


// ----------------------------------------------------------------------------
// hadamard_mlp(x0 = param block)
// ----------------------------------------------------------------------------
hadamard_mlp:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    mov     x19, x0                    // pb
    ldr     x20, [x19, #MPB_T]          // T
    ldr     x21, [x19, #MPB_WS]         // ws
    // ws layout: cond [T,1024] | c [T,8] | z [T,1024] | z2 [T,1024]
    mov     x22, x21                   // cond
    movz    x9, #1024
    mul     x9, x20, x9
    lsl     x9, x9, #2
    add     x23, x22, x9               // c
    lsl     x9, x20, #5                // T*8*4
    add     x24, x23, x9               // z
    movz    x9, #1024
    mul     x9, x20, x9
    lsl     x9, x9, #2
    add     x25, x24, x9               // z2

    // 1) c = x @ cond_v  [T,8]
    ldr     x0, [x19, #MPB_X]
    ldr     x1, [x19, #MPB_CONDV]
    mov     x2, x23
    mov     x3, x20
    movz    x4, #768
    movz    x5, #8
    bl      matmul
    // 2) softmax per row (n=8), in place
    mov     x26, xzr
.Lhm_sm:
    cmp     x26, x20
    b.ge    .Lhm_sm_done
    lsl     x9, x26, #5                // t*8*4
    add     x0, x23, x9
    mov     x1, x0
    movz    x2, #8
    bl      softmax_row
    add     x26, x26, #1
    b       .Lhm_sm
.Lhm_sm_done:
    // 3) cond = c @ cond_u  [T,1024]
    mov     x0, x23
    ldr     x1, [x19, #MPB_CONDU]
    mov     x2, x22
    mov     x3, x20
    movz    x4, #8
    movz    x5, #1024
    bl      matmul
    // 4) cond += 1
    mov     x0, x22
    movz    x1, #1024
    mul     x1, x20, x1
    bl      add1_inplace
    // 5) z = pad(x)  [T,1024]
    ldr     x0, [x19, #MPB_X]
    mov     x1, x24
    mov     x2, x20
    bl      pad_rows
    // 6) z *= d1 (per column)
    mov     x0, x24
    ldr     x1, [x19, #MPB_D1]
    mov     x2, x20
    movz    x3, #1024
    bl      rowscale
    // 7) z2 = kron(z, w1a, w1b); z = z2[:, p1]
    mov     x0, x24
    ldr     x1, [x19, #MPB_W1A]
    ldr     x2, [x19, #MPB_W1B]
    mov     x3, x25
    mov     x4, x20
    bl      kron32
    mov     x0, x25
    ldr     x1, [x19, #MPB_P1]
    mov     x2, x24
    mov     x3, x20
    movz    x4, #1024
    bl      permute
    // 8) z = silu(d2*cond*z + b2)
    mov     x0, x24
    mov     x1, x22
    ldr     x2, [x19, #MPB_D2]
    ldr     x3, [x19, #MPB_B2]
    mov     x4, x20
    movz    x5, #1024
    bl      cond_b2
    mov     x0, x24
    movz    x1, #1024
    mul     x1, x20, x1
    bl      silu_inplace
    // 9) z2 = kron(z, w2a, w2b); z = z2[:, p2]
    mov     x0, x24
    ldr     x1, [x19, #MPB_W2A]
    ldr     x2, [x19, #MPB_W2B]
    mov     x3, x25
    mov     x4, x20
    bl      kron32
    mov     x0, x25
    ldr     x1, [x19, #MPB_P2]
    mov     x2, x24
    mov     x3, x20
    movz    x4, #1024
    bl      permute
    // 10) z *= d3; z2 = kron(z, w3a, w3b)
    mov     x0, x24
    ldr     x1, [x19, #MPB_D3]
    mov     x2, x20
    movz    x3, #1024
    bl      rowscale
    mov     x0, x24
    ldr     x1, [x19, #MPB_W3A]
    ldr     x2, [x19, #MPB_W3B]
    mov     x3, x25
    mov     x4, x20
    bl      kron32
    // 11) out[t,c] = d4[c] * z2[t,c], c < 768
    mov     x0, x25
    ldr     x1, [x19, #MPB_D4]
    ldr     x2, [x19, #MPB_OUT]
    mov     x3, x20
    bl      d4_truncate

    ldr     x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

// ----------------------------------------------------------------------------
// kron32(x0=in[T,1024], x1=a[32,32], x2=b[32,32], x3=out[T,1024], x4=T)
// per row: Z[32,32] -> a @ Z @ b^T
// ----------------------------------------------------------------------------
kron32:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    mov     x19, x0                    // in row (Z)
    mov     x20, x1                    // a
    mov     x21, x2                    // b
    mov     x22, x3                    // out row
    mov     x23, x4                    // T
    sub     sp, sp, #4096              // tmp[32,32]
.Lk_t:
    cbz     x23, .Lk_done
    // tmp[k,j] = sum_i a[i,k] * Z[i,j]        (tmp = a^T @ Z)
    mov     x9, xzr                    // k
.Lk_k:
    cmp     x9, #32
    b.ge    .Lk_out
    mov     x10, xzr                   // j (step 4)
.Lk_j:
    cmp     x10, #32
    b.ge    .Lk_knext
    movi    v0.4s, #0
    mov     x11, xzr                   // i
.Lk_i:
    cmp     x11, #32
    b.ge    .Lk_jstore
    lsl     x12, x11, #5
    add     x12, x12, x9               // i*32 + k
    ldr     s1, [x20, x12, lsl #2]     // a[i,k]
    dup     v1.4s, v1.s[0]
    lsl     x12, x11, #5
    add     x12, x12, x10              // i*32 + j
    add     x12, x19, x12, lsl #2
    ldr     q2, [x12]                  // Z[i, j..j+3]
    fmla    v0.4s, v1.4s, v2.4s
    add     x11, x11, #1
    b       .Lk_i
.Lk_jstore:
    lsl     x12, x9, #5
    add     x12, x12, x10
    add     x12, sp, x12, lsl #2
    str     q0, [x12]
    add     x10, x10, #4
    b       .Lk_j
.Lk_knext:
    add     x9, x9, #1
    b       .Lk_k
.Lk_out:
    // out[k,l] = sum_j tmp[k,j] * b[j,l]      (out = tmp @ b)
    mov     x9, xzr                    // k
.Lk_ok:
    cmp     x9, #32
    b.ge    .Lk_tnext
    mov     x10, xzr                   // l (step 4)
.Lk_ol:
    cmp     x10, #32
    b.ge    .Lk_oknext
    movi    v0.4s, #0
    mov     x11, xzr                   // j
.Lk_oj:
    cmp     x11, #32
    b.ge    .Lk_ostore
    lsl     x12, x9, #5
    add     x12, x12, x11              // k*32 + j
    add     x12, sp, x12, lsl #2
    ldr     s1, [x12]                  // tmp[k,j]
    dup     v1.4s, v1.s[0]
    lsl     x12, x11, #5
    add     x12, x12, x10              // j*32 + l
    add     x12, x21, x12, lsl #2
    ldr     q2, [x12]                  // b[j, l..l+3]
    fmla    v0.4s, v1.4s, v2.4s
    add     x11, x11, #1
    b       .Lk_oj
.Lk_ostore:
    lsl     x12, x9, #5
    add     x12, x12, x10
    add     x12, x22, x12, lsl #2
    str     q0, [x12]
    add     x10, x10, #4
    b       .Lk_ol
.Lk_oknext:
    add     x9, x9, #1
    b       .Lk_ok
.Lk_tnext:
    add     x19, x19, #4096            // in += 1024 floats
    add     x22, x22, #4096
    sub     x23, x23, #1
    b       .Lk_t
.Lk_done:
    add     sp, sp, #4096
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// rowscale(x0=buf[T,rowlen], x1=scale[rowlen], x2=T, x3=rowlen): buf[t,c]*=scale[c]
// ----------------------------------------------------------------------------
rowscale:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2                    // T
    mov     x9, xzr                    // t
.Lrs_t:
    cmp     x9, x21
    b.ge    .Lrs_done
    mov     x10, xzr                   // c
.Lrs_c:
    cmp     x10, x3
    b.ge    .Lrs_tnext
    add     x11, x19, x10, lsl #2
    ldr     q0, [x11]
    add     x11, x20, x10, lsl #2
    ldr     q1, [x11]
    fmul    v0.4s, v0.4s, v1.4s
    add     x11, x19, x10, lsl #2
    str     q0, [x11]
    add     x10, x10, #4
    b       .Lrs_c
.Lrs_tnext:
    lsl     x11, x3, #2
    add     x19, x19, x11
    add     x9, x9, #1
    b       .Lrs_t
.Lrs_done:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ----------------------------------------------------------------------------
// cond_b2(x0=z, x1=cond, x2=d2, x3=b2, x4=T, x5=rowlen)
// z = d2*cond*z + b2   (d2/b2 broadcast per column)
// ----------------------------------------------------------------------------
cond_b2:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                    // z row
    mov     x20, x1                    // cond row
    mov     x21, x2                    // d2
    mov     x22, x3                    // b2
    mov     x23, x4                    // T
    mov     x9, xzr                    // t
.Lcb_t:
    cmp     x9, x23
    b.ge    .Lcb_done
    mov     x10, xzr                   // c
.Lcb_c:
    cmp     x10, x5
    b.ge    .Lcb_tnext
    add     x11, x21, x10, lsl #2
    ldr     q0, [x11]                  // d2[c]
    add     x11, x20, x10, lsl #2
    ldr     q1, [x11]                  // cond[t,c]
    add     x11, x19, x10, lsl #2
    ldr     q2, [x11]                  // z[t,c]
    fmul    v0.4s, v0.4s, v1.4s
    fmul    v0.4s, v0.4s, v2.4s
    add     x11, x22, x10, lsl #2
    ldr     q1, [x11]                  // b2[c]
    fadd    v0.4s, v0.4s, v1.4s
    add     x11, x19, x10, lsl #2
    str     q0, [x11]
    add     x10, x10, #4
    b       .Lcb_c
.Lcb_tnext:
    lsl     x11, x5, #2
    add     x19, x19, x11
    add     x20, x20, x11
    add     x9, x9, #1
    b       .Lcb_t
.Lcb_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// silu_inplace(x0=buf, x1=nfloats): buf = buf * sigmoid(buf)   n % 4 == 0
// ----------------------------------------------------------------------------
silu_inplace:
    stp     x19, x30, [sp, #-16]!
    mov     x19, x0
.Lsi:
    cbz     x1, .Lsi_done
    ldr     q4, [x19]
    fneg    v0.4s, v4.4s
    bl      vexp4                      // exp(-x), clobbers v1-v3
    fmov    s3, #1.0
    dup     v3.4s, v3.s[0]
    fadd    v0.4s, v0.4s, v3.4s
    fdiv    v4.4s, v4.4s, v0.4s
    str     q4, [x19], #16
    sub     x1, x1, #4
    b       .Lsi
.Lsi_done:
    ldp     x19, x30, [sp], #16
    ret

// ----------------------------------------------------------------------------
// add1_inplace(x0=buf, x1=nfloats)
// ----------------------------------------------------------------------------
add1_inplace:
    fmov    s1, #1.0
    dup     v1.4s, v1.s[0]
.La1:
    cbz     x1, .La1_done
    ldr     q0, [x0]
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    sub     x1, x1, #4
    b       .La1
.La1_done:
    ret

// ----------------------------------------------------------------------------
// pad_rows(x0=x[T,768], x1=out[T,1024], x2=T): copy 768, zero 256
// ----------------------------------------------------------------------------
pad_rows:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
.Lpr_t:
    cbz     x21, .Lpr_done
    mov     x9, #192                   // 768 floats = 192 q-words
    mov     x10, x19
    mov     x11, x20
.Lpr_cp:
    ldr     q0, [x10], #16
    str     q0, [x11], #16
    subs    x9, x9, #1
    b.ne    .Lpr_cp
    movi    v0.4s, #0
    mov     x9, #64                    // 256 floats
.Lpr_z:
    str     q0, [x11], #16
    subs    x9, x9, #1
    b.ne    .Lpr_z
    add     x19, x19, #3072            // 768*4
    add     x20, x20, #4096            // 1024*4
    sub     x21, x21, #1
    b       .Lpr_t
.Lpr_done:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ----------------------------------------------------------------------------
// permute(x0=in[T,rowlen], x1=perm[rowlen] (f32 indices), x2=out, x3=T, x4=rowlen)
// out[t,c] = in[t, perm[c]]
// ----------------------------------------------------------------------------
permute:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                    // in row
    mov     x20, x1                    // perm
    mov     x21, x2                    // out row
    mov     x22, x3                    // T
    mov     x23, x4                    // rowlen
    mov     x9, xzr                    // t
.Lpm_t:
    cmp     x9, x22
    b.ge    .Lpm_done
    mov     x10, xzr                   // c
.Lpm_c:
    cmp     x10, x23
    b.ge    .Lpm_tnext
    ldr     s0, [x20, x10, lsl #2]
    fcvtzs  x11, s0                    // index
    ldr     s1, [x19, x11, lsl #2]
    str     s1, [x21, x10, lsl #2]
    add     x10, x10, #1
    b       .Lpm_c
.Lpm_tnext:
    lsl     x11, x23, #2
    add     x19, x19, x11
    add     x21, x21, x11
    add     x9, x9, #1
    b       .Lpm_t
.Lpm_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// d4_truncate(x0=z2[T,1024], x1=d4[1024], x2=out[T,768], x3=T)
// ----------------------------------------------------------------------------
d4_truncate:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x9, xzr
.Ldt_t:
    cmp     x9, x3
    b.ge    .Ldt_done
    mov     x10, xzr
.Ldt_c:
    cmp     x10, #768
    b.ge    .Ldt_tnext
    add     x11, x19, x10, lsl #2
    ldr     q0, [x11]
    add     x11, x20, x10, lsl #2
    ldr     q1, [x11]
    fmul    v0.4s, v0.4s, v1.4s
    add     x11, x21, x10, lsl #2
    str     q0, [x11]
    add     x10, x10, #4
    b       .Ldt_c
.Ldt_tnext:
    add     x19, x19, #4096            // z2 row += 1024*4
    add     x21, x21, #3072            // out row += 768*4
    add     x9, x9, #1
    b       .Ldt_t
.Ldt_done:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

