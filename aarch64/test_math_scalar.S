// test_math_scalar.S — early scalar exp/sincos smoke test
// Writes raw little-endian floats: sin(0.0), cos(0.0), exp(1.0)
.include "constants.inc"

.extern fast_sincosf
.extern fast_expf_avx2
.extern sys_write_all
.extern sys_exit_group

.section .bss
.balign 16
buf:    .skip 12

.section .text
.global _start
_start:
    fmov    s0, wzr
    bl      fast_sincosf
    adr     x9, buf
    str     s0, [x9]
    str     s1, [x9, #4]
    fmov    s0, #1.0
    bl      fast_expf_avx2
    adr     x9, buf
    str     s0, [x9, #8]
    mov     x0, #1
    adr     x1, buf
    mov     x2, #12
    bl      sys_write_all
    mov     x0, #0
    bl      sys_exit_group
