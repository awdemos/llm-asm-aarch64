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
