// needle3-asm — ZCRMSNorm kernel (NEON) + self-contained test harness.
//
// ZCRMSNorm: out[i] = (1 + scale[i]) * x[i] / rms,  rms = sqrt(mean(x^2)+eps)
// Verifies against reference/data/zcrms0_out.f32.
//
// Usage: ./test_zcrms <embed_out.f32> <scale.f32> <out.f32> <n_rows> <row_len>
// Build: make test_zcrms  (see Makefile)

    .equ SYS_openat, 56
    .equ SYS_read,   63
    .equ SYS_write,  64
    .equ SYS_close,  57
    .equ SYS_mmap,   222
    .equ SYS_exit,   93
    .equ AT_FDCWD,   -100
    .equ EPS_BITS,   0x358637bd        // 1e-6 as fp32

    .section .text
    .global _start
_start:
    // stack: [sp]=argc, argv[i] at [sp + 8*(i+1)]
    ldr     x19, [sp]
    cmp     x19, #6
    b.lt    .Lusage
    ldr     x0, [sp, #40]              // argv[4] n_rows
    bl      atoi
    mov     x20, x0                    // n_rows
    ldr     x0, [sp, #48]              // argv[5] row_len
    bl      atoi
    mov     x21, x0                    // row_len

    ldr     x0, [sp, #16]              // argv[1] embed_out path
    mul     x1, x20, x21
    lsl     x1, x1, #2
    bl      map_file
    mov     x22, x0                    // x ptr

    ldr     x0, [sp, #24]              // argv[2] scale path
    lsl     x1, x21, #2
    bl      map_file
    mov     x23, x0                    // scale ptr

    mul     x1, x20, x21               // out bytes
    lsl     x1, x1, #2
    mov     x0, xzr
    movz    x2, #3                     // PROT_READ|WRITE
    movz    x3, #0x22                  // MAP_PRIVATE|ANON
    movn    x4, #0                     // fd=-1
    mov     x5, xzr
    movz    x8, #SYS_mmap
    svc     #0
    mov     x24, x0                    // out ptr

    mov     x0, x22
    mov     x1, x23
    mov     x2, x24
    mov     x3, x20
    mov     x4, x21
    bl      zcrms_norm

    // write out: openat(AT_FDCWD, argv[3], O_WRONLY|O_CREAT|O_TRUNC, 0644)
    mov     x0, #-100
    ldr     x1, [sp, #32]              // argv[3] out path
    movz    x2, #0x241
    movz    x3, #0x1a4
    movz    x8, #SYS_openat
    svc     #0
    mov     x25, x0
    mov     x0, x25
    mov     x1, x24
    mul     x2, x20, x21
    lsl     x2, x2, #2
    movz    x8, #SYS_write
    svc     #0
    mov     x0, x25
    movz    x8, #SYS_close
    svc     #0
    mov     x0, xzr
    movz    x8, #SYS_exit
    svc     #0

.Lusage:
    mov     x0, #1
    movz    x8, #SYS_exit
    svc     #0

// ----------------------------------------------------------------------------
// zcrms_norm(x0=x, x1=scale, x2=out, x3=n_rows, x4=row_len)
// fp32. rms = sqrt(mean(x^2)+1e-6); out = (1+scale)*x/rms.
// ----------------------------------------------------------------------------
    .global zcrms_norm
zcrms_norm:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                    // x
    mov     x20, x1                    // scale
    mov     x21, x2                    // out
    mov     x22, x3                    // n_rows
    mov     x23, x4                    // row_len
    movz    w9, #(EPS_BITS & 0xFFFF)
    movk    w9, #((EPS_BITS >> 16) & 0xFFFF), lsl #16
    fmov    s3, w9                     // eps = 1e-6
    fmov    s4, #1.0                   // 1.0
.Lrow:
    cbz     x22, .Ldone
    // 1) sum of squares over the row (NEON, 4 floats/iter)
    movi    v0.4s, #0
    mov     x9, x19
    mov     x10, x23
.Lss:
    cmp     x10, #4
    b.lt    .Lss_tail
    ldr     q1, [x9], #16
    fmla    v0.4s, v1.4s, v1.4s
    sub     x10, x10, #4
    b       .Lss
.Lss_tail:
    cbz     x10, .Lss_red
    ldr     s1, [x9], #4
    fmla    v0.4s, v1.4s, v1.4s        // scalar into lane0
    sub     x10, x10, #1
    b       .Lss_tail
.Lss_red:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.2s, v0.2s, v0.2s        // s0 = sum of squares
    ucvtf   s1, x23
    fdiv    s0, s0, s1                 // mean
    fadd    s0, s0, s3                 // + eps
    fsqrt   s0, s0                     // rms
    fdiv    s2, s4, s0                 // 1/rms
    dup     v2.4s, v2.s[0]             // broadcast 1/rms
    dup     v4.4s, v4.s[0]             // broadcast 1.0
    // 2) out[i] = (1+scale[i]) * x[i] * (1/rms)
    mov     x9, x19
    mov     x11, x20
    mov     x12, x21
    mov     x10, x23
.Lnm:
    cmp     x10, #4
    b.lt    .Lnm_tail
    ldr     q1, [x9], #16              // x
    ldr     q5, [x11], #16             // scale
    fadd    v5.4s, v5.4s, v4.4s        // 1+scale
    fmul    v1.4s, v1.4s, v5.4s
    fmul    v1.4s, v1.4s, v2.4s        // * 1/rms
    str     q1, [x12], #16
    sub     x10, x10, #4
    b       .Lnm
.Lnm_tail:
    cbz     x10, .Lrow_next
    ldr     s1, [x9], #4
    ldr     s5, [x11], #4
    fadd    s5, s5, s4
    fmul    s1, s1, s5
    fmul    s1, s1, s2
    str     s1, [x12], #4
    sub     x10, x10, #1
    b       .Lnm_tail
.Lrow_next:
    lsl     x9, x23, #2                // row_len*4
    add     x19, x19, x9
    add     x21, x21, x9
    fmov    s4, #1.0                   // restore scalar 1.0 (was dup'd)
    sub     x22, x22, #1
    b       .Lrow
.Ldone:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// atoi(x0=str) -> x0
atoi:
    mov     x1, xzr
.La:
    ldrb    w2, [x0], #1
    sub     w2, w2, #'0'
    cmp     w2, #9
    b.hi    .Lad
    movz    x3, #10
    mul     x1, x1, x3
    add     x1, x1, x2
    b       .La
.Lad:
    mov     x0, x1
    ret

// map_file(x0=path, x1=bytes) -> x0 = ptr (open O_RDONLY + mmap)
map_file:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x1                    // bytes
    mov     x1, x0                     // path
    mov     x0, #-100                  // AT_FDCWD
    mov     x2, xzr                    // O_RDONLY
    mov     x3, xzr
    movz    x8, #SYS_openat
    svc     #0
    mov     x20, x0                    // fd
    mov     x0, xzr
    mov     x1, x19                    // length
    movz    x2, #1                     // PROT_READ
    movz    x3, #2                     // MAP_PRIVATE
    mov     x4, x20                    // fd
    mov     x5, xzr                    // offset
    movz    x8, #SYS_mmap
    svc     #0
    mov     x19, x0
    mov     x0, x20
    movz    x8, #SYS_close
    svc     #0
    mov     x0, x19
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret
