// test_threads.S — deterministic thread-pool matmul smoke test
// 4 rows x 32 cols of Q8_0 (w=127, fp16 scale=1.0), x = 32 x 1.0f.
// Per-row result: 32 * 127 * 127 * 1.0 * (1/127) = 4064.0f
.include "constants.inc"

.extern matmul_set_fp16
.extern tp_init
.extern tp_shutdown
.extern tp_matmul_q8_0
.extern sys_write_all
.extern sys_exit_group

.section .bss
.balign 64
W:      .skip 4 * 34        // 4 rows: 32 x 0x7F + fp16 1.0 (0x3C00)
x:      .skip 128           // 32 floats 1.0
out:    .skip 16

.section .text
.global _start
_start:
    // fill W rows
    adr     x9, W
    mov     x10, #4
.Ltw_row:
    mov     x11, #32
    mov     w12, #0x7F
.Ltw_b:
    strb    w12, [x9], #1
    subs    x11, x11, #1
    b.ne    .Ltw_b
    mov     w12, #0x00
    strb    w12, [x9], #1
    mov     w12, #0x3C
    strb    w12, [x9], #1
    subs    x10, x10, #1
    b.ne    .Ltw_row
    // fill x with 1.0f
    adr     x9, x
    mov     x10, #32
    movz    w12, #0x0000
    movk    w12, #0x3F80, lsl #16
.Ltw_x:
    str     w12, [x9], #4
    subs    x10, x10, #1
    b.ne    .Ltw_x

    mov     x0, #1
    bl      matmul_set_fp16
    mov     x0, #4
    bl      tp_init
    adr     x0, W
    adr     x1, x
    adr     x2, out
    mov     x3, #4              // M
    mov     x4, #32             // K
    bl      tp_matmul_q8_0
    bl      tp_shutdown

    mov     x0, #1
    adr     x1, out
    mov     x2, #16
    bl      sys_write_all
    mov     x0, #0
    bl      sys_exit_group
