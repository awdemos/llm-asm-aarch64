// ============================================================================
// test_threads.S - Deterministic thread-pool smoke test
// Four Q8 rows of 32 weights q=1 with scale 1.0 (w=1.0), times x=1.0
// quantized to q=127/scale=1/127, must yield exactly 32.0f per row.
// ============================================================================
    .include "constants.inc"

    .text
    .global _start

    .extern matmul_set_fp16
    .extern tp_init
    .extern tp_matmul_q8_0
    .extern tp_shutdown
    .extern sys_write_all
    .extern sys_exit_group

_start:
    mov     x0, #1
    bl      matmul_set_fp16

    // Build W: 4 rows of 32 bytes 0x01 followed by FP16 1.0 (0x3C00).
    adrp    x19, w_buf
    add     x19, x19, :lo12:w_buf
    mov     x20, #0
.Lw_row:
    cmp     x20, #4
    b.ge    .Lw_done
    mov     x22, #34
    mul     x21, x20, x22
    add     x21, x19, x21
    mov     x22, #32
.Lw_q:
    mov     w23, #1
    strb    w23, [x21], #1
    sub     x22, x22, #1
    cbnz    x22, .Lw_q
    mov     w23, #0x3C00
    strh    w23, [x21]
    add     x20, x20, #1
    b       .Lw_row
.Lw_done:

    // Build x: 32 floats of 1.0f.
    adrp    x19, x_buf
    add     x19, x19, :lo12:x_buf
    mov     x20, #32
    ldr     w21, =0x3F800000
.Lx_fill:
    str     w21, [x19], #4
    sub     x20, x20, #1
    cbnz    x20, .Lx_fill

    mov     x0, #4
    bl      tp_init

    adrp    x0, w_buf
    add     x0, x0, :lo12:w_buf
    adrp    x1, x_buf
    add     x1, x1, :lo12:x_buf
    adrp    x2, out_buf
    add     x2, x2, :lo12:out_buf
    mov     x3, #4
    mov     x4, #32
    bl      tp_matmul_q8_0

    bl      tp_shutdown

    mov     x0, #1
    adrp    x1, out_buf
    add     x1, x1, :lo12:out_buf
    mov     x2, #16
    bl      sys_write_all

    mov     x0, #0
    bl      sys_exit_group

    .bss
    .balign 64
w_buf:      .skip 34 * 4
x_buf:      .skip 32 * 4
    .balign 16
out_buf:    .skip 4 * 4
