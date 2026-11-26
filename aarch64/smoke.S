# ============================================================================
# smoke.S - AArch64 syscall layer smoke test binary (zero libc, zero deps)
# ============================================================================

.include "constants.inc"

# Generic raw syscall wrapper: x8 = syscall number, svc #0
.macro SYSCALL nr
    mov     x8, \nr
    svc     #0
.endm

    .section .rodata
msg:
    .ascii  "aarch64-syscall-smoke ok\n"
.equ MSG_LEN, . - msg

    .section .text
    .global _start
_start:
    mov     x0, #1
    adr     x1, msg
    mov     x2, MSG_LEN
    SYSCALL SYS_write
    mov     x0, #0
    SYSCALL SYS_exit_group
