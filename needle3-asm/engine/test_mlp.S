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
    str     x0, [sp, #MPB_X]

    adrp    x0, path_condv             // 768*8*4 = 24576
    add     x0, x0, :lo12:path_condv
    movz    x1, #24576
    bl      map_file
    str     x0, [sp, #MPB_CONDV]

    adrp    x0, path_condu             // 8*1024*4 = 32768
    add     x0, x0, :lo12:path_condu
    movz    x1, #32768
    bl      map_file
    str     x0, [sp, #MPB_CONDU]

    // d1..d4, b2, w1a..w3b, perm1, perm2: all 4096 bytes
    adrp    x0, path_d1
    add     x0, x0, :lo12:path_d1
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_D1]
    adrp    x0, path_d2
    add     x0, x0, :lo12:path_d2
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_D2]
    adrp    x0, path_d3
    add     x0, x0, :lo12:path_d3
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_D3]
    adrp    x0, path_d4
    add     x0, x0, :lo12:path_d4
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_D4]
    adrp    x0, path_b2
    add     x0, x0, :lo12:path_b2
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_B2]
    adrp    x0, path_w1a
    add     x0, x0, :lo12:path_w1a
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_W1A]
    adrp    x0, path_w1b
    add     x0, x0, :lo12:path_w1b
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_W1B]
    adrp    x0, path_w2a
    add     x0, x0, :lo12:path_w2a
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_W2A]
    adrp    x0, path_w2b
    add     x0, x0, :lo12:path_w2b
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_W2B]
    adrp    x0, path_w3a
    add     x0, x0, :lo12:path_w3a
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_W3A]
    adrp    x0, path_w3b
    add     x0, x0, :lo12:path_w3b
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_W3B]
    adrp    x0, path_p1
    add     x0, x0, :lo12:path_p1
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_P1]
    adrp    x0, path_p2
    add     x0, x0, :lo12:path_p2
    movz    x1, #4096
    bl      map_file
    str     x0, [sp, #MPB_P2]

    str     x20, [sp, #MPB_T]

    movz    x0, #768                   // out (T*768*4)
    mul     x0, x20, x0
    lsl     x0, x0, #2
    bl      alloc
    str     x0, [sp, #MPB_OUT]

    movz    x0, #0x0000                // ws 32 MB
    movk    x0, #512, lsl #16
    bl      alloc
    str     x0, [sp, #MPB_WS]

    mov     x0, sp
    bl      hadamard_mlp

    mov     x0, x21
    ldr     x1, [sp, #MPB_OUT]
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
