/* Phase 2 AArch64 bare-metal kernel entry */

.extern console_init
.extern console_write
.extern console_write_cstr
.extern console_putc
.extern console_readline

.text

.global kernel_main
kernel_main:
    bl      console_init

    /* Preserve values in callee-saved-ish regs */
    mrs     x19, MIDR_EL1
    mrs     x20, CNTVCT_EL0
    mrs     x21, CNTFRQ_EL0
    cbz     x21, .Lno_clock
    udiv    x20, x20, x21               /* ns */
    movz    x1, #0x4240
    movk    x1, #0x0F, lsl #16
    udiv    x20, x20, x1                /* ms */
    b       .Lhave_ms
.Lno_clock:
    mov     x20, #0
.Lhave_ms:

    /* Banner */
    ldr     x0, =banner_title
    bl      console_write_cstr
    ldr     x0, =banner_rule
    bl      console_write_cstr

    /* CPU */
    ldr     x0, =banner_cpu
    bl      console_write_cstr
    mov     x0, x19
    bl      write_hex64_raw
    ldr     x0, =nl
    bl      console_write_cstr

    /* Boot ms */
    ldr     x0, =banner_boot_lbl
    bl      console_write_cstr
    mov     x0, x20
    bl      write_u64_serial
    ldr     x0, =banner_boot_nl
    bl      console_write_cstr

    /* Model status */
    ldr     x0, =banner_model
    bl      console_write_cstr
    ldr     x0, =banner_model_incomplete
    bl      console_write_cstr

    ldr     x0, =banner_rule
    bl      console_write_cstr

    b .Ldead

/* --- helpers --- */

/* write_u64_serial(x0 = u64) — write decimal to serial */
.global write_u64_serial
write_u64_serial:
    ldr     x2, =g_numbuf
    ldr     x3, =g_numbuf_end
    mov     x4, x3                    /* write ptr, moving left */
.Lnum_lp:
    mov     x5, #10
    udiv    x6, x0, x5
    msub    x7, x6, x5, x0
    add     x8, x7, #'0'
    sub     x4, x4, #1
    strb    w8, [x4]
    mov     x0, x6
    cbnz    x0, .Lnum_lp
    /* write buffer from x4 to x3 */
    mov     x0, x4
    sub     x1, x3, x4
    bl      console_write
    ret

/* write_hex64_raw(x0 = u64) — write 16 uppercase hex digits, no prefix */
.global write_hex64_raw
write_hex64_raw:
    ldr     x2, =g_numbuf
    ldr     x3, =g_numbuf_end
    mov     x4, x3
    mov     x5, #16
.Lhex_lp:
    and     x6, x0, #0xF
    lsr     x0, x0, #4
    add     x7, x6, #'0'
    cmp     x7, #'9'
    b.lo    .Lhex_digit
    add     x7, x7, #'A' - '9' - 1
.Lhex_digit:
    sub     x4, x4, #1
    strb    w7, [x4]
    sub     x5, x5, #1
    cbnz    x5, .Lhex_lp
    /* note: buffer holds digits with LSB rightmost; x4 = start */
    mov     x0, x4
    sub     x1, x3, x4
    bl      console_write
    ret

/* str_eq(x1 = buf, x2 = cstr) -> x0 = 1 / 0 */
.global str_eq
str_eq:
    mov     x3, x1
    mov     x4, x2
.Lseq_lp:
    ldrb    w5, [x3], #1
    ldrb    w6, [x4], #1
    cmp     w5, w6
    b.ne    .Lseq_ne
    cbz     w5, .Lseq_eq
    cbnz    x4, .Lseq_lp
.Lseq_ne:
    mov     x0, #0
    ret
.Lseq_eq:
    mov     x0, #1
    ret

/* shutdown_vm — QEMU virt semihosting SYS_EXIT */
.global shutdown_vm
shutdown_vm:
    mov     x8, #0x18
    mov     x0, xzr
    hvc     #0
    b       .Ldead

/* --- dead loop --- */
.section .text
.Ldead:
    wfe
    b .Ldead

/* --- data --- */
.section .rodata
banner_title:        .asciz "asm-llm-aarch64 OS v2.0 | Bare-Metal Qwen3-0.6B in 100% Pure AArch64 NEON Assembly"
banner_rule:         .asciz "----------------------------------------------------------------------------"
banner_cpu:          .asciz "CPU  : MIDR_EL1 = 0x"
banner_boot_lbl:     .asciz "Boot : "
banner_boot_nl:      .asciz " ms\n"
banner_model:        .asciz "Model: "
banner_model_incomplete: .asciz "(not yet wired — Phase 2 AArch64 port in progress)\n"
banner_repl:         .asciz "Interactive Bare-Metal Chat (/help, /clear, /halt)\n"
msg_prompt:          .asciz "asm-llm-aarch64> "
msg_help:            .asciz "Help: /help /clear /halt /quit\n"
msg_poweroff:        .asciz "Powering off bare-metal VM...\n"
msg_not_wired:       .asciz "[unsupported] not yet wired in this build\n"
help_str:            .asciz "/help"
halt_str:            .asciz "/halt"
quit_str:            .asciz "/quit"
nl:                  .asciz "\n"

.section .bss
.balign 16
g_line_buf:          .skip 1024
.balign 16
g_numbuf:            .skip 32
g_numbuf_end:

