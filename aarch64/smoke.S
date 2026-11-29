// smoke.S — minimal AArch64 syscall smoke binary
.include "constants.inc"

.section .rodata
msg:        .ascii  "aarch64-syscall-smoke ok\n"
.equ MSG_LEN, . - msg

.section .text
.global _start
_start:
    mov     x0, #1
    adr     x1, msg
    mov     x2, #MSG_LEN
    mov     x8, #SYS_write
    svc     #0
    mov     x0, #0
    mov     x8, #SYS_exit_group
    svc     #0
    brk     #0
