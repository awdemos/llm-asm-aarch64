// needle3-asm — N3b: GQA attention kernel (NEON, fp32) + test harness.
//
// Implements layer-0 MultiHeadAttention (flash=False path) from
// needle/model/architecture.py:
//   q/k/v proj -> 3-tap causal conv -> per-head ZCRMSNorm (q,k) -> RoPE
//   -> GQA attention (12 q heads, 2 kv heads, scale 1/sqrt(48), causal)
//   -> sigmoid gate -> out_proj
//
// Usage (from needle3-asm/):  ./build/test_attn <T> <out.f32>
// Reads weights + golden input from data/*.f32 (see export_n3b.py).
// Verifies against data/attn0_out.f32 via compare.py.

    .include "engine/sys.inc"
    .include "engine/kernels.inc"

    // param block offsets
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

    .section .text
    .global _start
_start:
    ldr     x19, [sp]                  // argc
    cmp     x19, #3
    b.lt    .Lusage
    ldr     x0, [sp, #16]              // argv[1] = T
    bl      atoi
    mov     x20, x0                    // T
    ldr     x21, [sp, #24]             // argv[2] = out path

    sub     sp, sp, #160               // param block (16 x 8) + pad

    // x = data/attn_x.f32  (T*768*4)
    adrp    x0, path_x
    add     x0, x0, :lo12:path_x
    movz    x1, #768
    mul     x1, x20, x1
    lsl     x1, x1, #2
    bl      map_file
    str     x0, [sp, #PB_X]

    // wq (768*576*4)
    adrp    x0, path_wq
    add     x0, x0, :lo12:path_wq
    movz    x1, #0x0000
    movk    x1, #27, lsl #16           // 1769472
    bl      map_file
    str     x0, [sp, #PB_WQ]

    // wk (768*96*4 = 294912)
    adrp    x0, path_wk
    add     x0, x0, :lo12:path_wk
    movz    x1, #0x8000
    movk    x1, #4, lsl #16
    bl      map_file
    str     x0, [sp, #PB_WK]

    // wv (768*128*4 = 393216)
    adrp    x0, path_wv
    add     x0, x0, :lo12:path_wv
    movz    x1, #0x0000
    movk    x1, #6, lsl #16
    bl      map_file
    str     x0, [sp, #PB_WV]

    // wg (768*768*4 = 2359296)
    adrp    x0, path_wg
    add     x0, x0, :lo12:path_wg
    movz    x1, #0x0000
    movk    x1, #36, lsl #16
    bl      map_file
    str     x0, [sp, #PB_WG]

    // wo (same size)
    adrp    x0, path_wo
    add     x0, x0, :lo12:path_wo
    movz    x1, #0x0000
    movk    x1, #36, lsl #16
    bl      map_file
    str     x0, [sp, #PB_WO]

    // qn (192)
    adrp    x0, path_qn
    add     x0, x0, :lo12:path_qn
    movz    x1, #192
    bl      map_file
    str     x0, [sp, #PB_QN]

    // kn (192)
    adrp    x0, path_kn
    add     x0, x0, :lo12:path_kn
    movz    x1, #192
    bl      map_file
    str     x0, [sp, #PB_KN]

    // qt (3*576*4 = 6912)
    adrp    x0, path_qt
    add     x0, x0, :lo12:path_qt
    movz    x1, #6912
    bl      map_file
    str     x0, [sp, #PB_QT]

    // kt (3*96*4 = 1152)
    adrp    x0, path_kt
    add     x0, x0, :lo12:path_kt
    movz    x1, #1152
    bl      map_file
    str     x0, [sp, #PB_KT]

    // vt (3*128*4 = 1536)
    adrp    x0, path_vt
    add     x0, x0, :lo12:path_vt
    movz    x1, #1536
    bl      map_file
    str     x0, [sp, #PB_VT]

    // rope_cos (T*24*4)
    adrp    x0, path_cos
    add     x0, x0, :lo12:path_cos
    movz    x1, #24
    mul     x1, x20, x1
    lsl     x1, x1, #2
    bl      map_file
    str     x0, [sp, #PB_COS]

    // rope_sin (T*24*4)
    adrp    x0, path_sin
    add     x0, x0, :lo12:path_sin
    movz    x1, #24
    mul     x1, x20, x1
    lsl     x1, x1, #2
    bl      map_file
    str     x0, [sp, #PB_SIN]

    str     x20, [sp, #PB_T]

    // out buffer (T*768*4)
    movz    x0, #768
    mul     x0, x20, x0
    lsl     x0, x0, #2
    bl      alloc
    str     x0, [sp, #PB_OUT]

    // workspace: T*(576+96+128+768+768+576) + 2T floats; 40MB covers T<=3000
    movz    x0, #0x0000
    movk    x0, #640, lsl #16          // 40 MB
    bl      alloc
    str     x0, [sp, #PB_WS]

    mov     x0, sp
    bl      attention

    // write out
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
    .section .rodata
path_x:   .asciz "data/attn_x.f32"
path_wq:  .asciz "data/wq.f32"
path_wk:  .asciz "data/wk.f32"
path_wv:  .asciz "data/wv.f32"
path_wg:  .asciz "data/wg.f32"
path_wo:  .asciz "data/wo.f32"
path_qn:  .asciz "data/qn.f32"
path_kn:  .asciz "data/kn.f32"
path_qt:  .asciz "data/qt.f32"
path_kt:  .asciz "data/kt.f32"
path_vt:  .asciz "data/vt.f32"
path_cos: .asciz "data/rope_cos.f32"
path_sin: .asciz "data/rope_sin.f32"
