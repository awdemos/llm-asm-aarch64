// needle3-asm — N4: Hadamard/Kronecker MLP kernel (NEON, fp32) + test harness.
//
// Implements HadamardMLP.__call__ (d_model=768, n=1024, 32x32 blocks):
//   cond = 1 + softmax(x @ cond_v) @ cond_u
//   z = pad(x); z = kron(d1*z, w1a, w1b)[p1]
//   z = kron(silu(d2*cond*z + b2), w2a, w2b)[p2]
//   z = kron(d3*z, w3a, w3b); out = (d4*z)[:, :768]
// kron_apply(z,a,b): z as [32,32] -> a @ z @ b^T per row.
//
// Usage (from needle3-asm/):  ./build/test_mlp <T> <out.f32>
// Verifies against data/mlp0_out.f32 via compare.py.

    .include "engine/sys.inc"
    .include "engine/kernels.inc"

    .equ PB_X,      0
    .equ PB_CONDV,  8
    .equ PB_CONDU, 16
    .equ PB_D1,     24
    .equ PB_D2,     32
    .equ PB_D3,     40
    .equ PB_D4,     48
    .equ PB_B2,     56
    .equ PB_W1A,    64
    .equ PB_W1B,    72
    .equ PB_W2A,    80
    .equ PB_W2B,    88
    .equ PB_W3A,    96
    .equ PB_W3B,    104
    .equ PB_P1,     112
    .equ PB_P2,     120
    .equ PB_T,      128
    .equ PB_OUT,    136
    .equ PB_WS,     144

    .section .text
    .global _start
_start:
    ldr     x19, [sp]
    cmp     x19, #3
    b.lt    .Lusage
    ldr     x0, [sp, #16]              // argv[1] = T
    bl      atoi
    mov     x20, x0
    ldr     x21, [sp, #24]             // argv[2] = out path

    sub     sp, sp, #176

    adrp    x0, path_x
    add     x0, x0, :lo12:path_x
    movz    x1, #768
    mul     x1, x20, x1
    lsl     x1, x1, #2
    bl      map_file
    str     x0, [sp, #PB_X]

    adrp    x0, path_condv             // 768*8*4 = 24576
    add     x0, x0, :lo12:path_condv
    movz    x1, #24576
    bl      map_file
    str     x0, [sp, #PB_CONDV]

    adrp    x0, path_condu             // 8*1024*4 = 32768
    add     x0, x0, :lo12:path_condu
    movz    x1, #32768
    bl      map_file
    str     x0, [sp, #PB_CONDU]

    // d1..d4, b2, w1a..w3b, perm1, perm2: all 4096 bytes
    adrp    x0, path_d1
    add     x0, x0, :lo12:path_d1
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_D1]
    adrp    x0, path_d2
    add     x0, x0, :lo12:path_d2
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_D2]
    adrp    x0, path_d3
    add     x0, x0, :lo12:path_d3
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_D3]
    adrp    x0, path_d4
    add     x0, x0, :lo12:path_d4
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_D4]
    adrp    x0, path_b2
    add     x0, x0, :lo12:path_b2
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_B2]
    adrp    x0, path_w1a
    add     x0, x0, :lo12:path_w1a
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_W1A]
    adrp    x0, path_w1b
    add     x0, x0, :lo12:path_w1b
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_W1B]
    adrp    x0, path_w2a
    add     x0, x0, :lo12:path_w2a
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_W2A]
    adrp    x0, path_w2b
    add     x0, x0, :lo12:path_w2b
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_W2B]
    adrp    x0, path_w3a
    add     x0, x0, :lo12:path_w3a
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_W3A]
    adrp    x0, path_w3b
    add     x0, x0, :lo12:path_w3b
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_W3B]
    adrp    x0, path_p1
    add     x0, x0, :lo12:path_p1
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_P1]
    adrp    x0, path_p2
    add     x0, x0, :lo12:path_p2
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #PB_P2]

    str     x20, [sp, #PB_T]

    movz    x0, #768                   // out (T*768*4)
    mul     x0, x20, x0
    lsl     x0, x0, #2
    bl      alloc
    str     x0, [sp, #PB_OUT]

    movz    x0, #0x0000                // ws 32 MB
    movk    x0, #512, lsl #16
    bl      alloc
    str     x0, [sp, #PB_WS]

    mov     x0, sp
    bl      hadamard_mlp

    mov     x0, x21
    ldr     x1, [sp, #PB_OUT]
    movz    x2, #768
    mul     x2, x20, x2
    lsl     x2, x2, #2
    bl      write_file

    mov     x0, xzr
    movz    x8, #SYS_exit
    svc     #0

.Lusage:
    mov     x0, #1
    movz    x8, #SYS_exit
    svc     #0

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
    ldr     x20, [x19, #PB_T]          // T
    ldr     x21, [x19, #PB_WS]         // ws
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
    ldr     x0, [x19, #PB_X]
    ldr     x1, [x19, #PB_CONDV]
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
    ldr     x1, [x19, #PB_CONDU]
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
    ldr     x0, [x19, #PB_X]
    mov     x1, x24
    mov     x2, x20
    bl      pad_rows
    // 6) z *= d1 (per column)
    mov     x0, x24
    ldr     x1, [x19, #PB_D1]
    mov     x2, x20
    movz    x3, #1024
    bl      rowscale
    // 7) z2 = kron(z, w1a, w1b); z = z2[:, p1]
    mov     x0, x24
    ldr     x1, [x19, #PB_W1A]
    ldr     x2, [x19, #PB_W1B]
    mov     x3, x25
    mov     x4, x20
    bl      kron32
    mov     x0, x25
    ldr     x1, [x19, #PB_P1]
    mov     x2, x24
    mov     x3, x20
    movz    x4, #1024
    bl      permute
    // 8) z = silu(d2*cond*z + b2)
    mov     x0, x24
    mov     x1, x22
    ldr     x2, [x19, #PB_D2]
    ldr     x3, [x19, #PB_B2]
    mov     x4, x20
    movz    x5, #1024
    bl      cond_b2
    mov     x0, x24
    movz    x1, #1024
    mul     x1, x20, x1
    bl      silu_inplace
    // 9) z2 = kron(z, w2a, w2b); z = z2[:, p2]
    mov     x0, x24
    ldr     x1, [x19, #PB_W2A]
    ldr     x2, [x19, #PB_W2B]
    mov     x3, x25
    mov     x4, x20
    bl      kron32
    mov     x0, x25
    ldr     x1, [x19, #PB_P2]
    mov     x2, x24
    mov     x3, x20
    movz    x4, #1024
    bl      permute
    // 10) z *= d3; z2 = kron(z, w3a, w3b)
    mov     x0, x24
    ldr     x1, [x19, #PB_D3]
    mov     x2, x20
    movz    x3, #1024
    bl      rowscale
    mov     x0, x24
    ldr     x1, [x19, #PB_W3A]
    ldr     x2, [x19, #PB_W3B]
    mov     x3, x25
    mov     x4, x20
    bl      kron32
    // 11) out[t,c] = d4[c] * z2[t,c], c < 768
    mov     x0, x25
    ldr     x1, [x19, #PB_D4]
    ldr     x2, [x19, #PB_OUT]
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

// ----------------------------------------------------------------------------
    .section .rodata
path_x:     .asciz "data/mlp_x.f32"
path_condv: .asciz "data/cond_v.f32"
path_condu: .asciz "data/cond_u.f32"
path_d1:    .asciz "data/d1.f32"
path_d2:    .asciz "data/d2.f32"
path_d3:    .asciz "data/d3.f32"
path_d4:    .asciz "data/d4.f32"
path_b2:    .asciz "data/b2.f32"
path_w1a:   .asciz "data/w1a.f32"
path_w1b:   .asciz "data/w1b.f32"
path_w2a:   .asciz "data/w2a.f32"
path_w2b:   .asciz "data/w2b.f32"
path_w3a:   .asciz "data/w3a.f32"
path_w3b:   .asciz "data/w3b.f32"
path_p1:    .asciz "data/perm1.f32"
path_p2:    .asciz "data/perm2.f32"
