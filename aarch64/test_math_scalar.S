// Early scalar math smoke test: sin(0)=0, cos(0)=1, exp(1)=1.
    .section .bss
    .balign 4
buf:    .skip 12

    .text
    .global _start
    .extern sys_write_all
    .extern sys_exit_group
    .extern fast_sincosf
    .extern fast_expf_avx2
_start:
    fmov    s0, wzr
    bl      fast_sincosf
    adr     x19, buf
    str     s0, [x19]
    str     s1, [x19, #4]
    fmov    s0, #1.0
    bl      fast_expf_avx2
    adr     x19, buf
    str     s0, [x19, #8]
    mov     x0, #1
    adr     x1, buf
    mov     x2, #12
    bl      sys_write_all
    mov     x0, #0
    bl      sys_exit_group

    .section .note.GNU-stack,"",@progbits
