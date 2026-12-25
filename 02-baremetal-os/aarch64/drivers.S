// ============================================================================
// drivers.S — PL011 UART console + CNTVCT timer + PSCI/syscon poweroff
// Bare-metal AArch64 (QEMU virt). Zero dependencies.
// ============================================================================

.include "os_constants.inc"

.section .text

.global serial_init
.global serial_putc
.global serial_try_getc
.global console_write
.global console_readline
.global timer_init
.global timer_ns
.global qemu_shutdown

// ----------------------------------------------------------------------------
// void serial_init(void)
// PL011: 115200 8N1, FIFOs on, TX/RX enabled. QEMU mostly needs CR|LCRH.
// ----------------------------------------------------------------------------
serial_init:
    movz    x9, #0x0000
    movk    x9, #0x0900, lsl #16        // UART_BASE
    // Disable UART while configuring
    str     wzr, [x9, #UART_CR]
    // IBRD=26, FBRD=3 -> 115200 from 24MHz (26.0417)
    mov     w10, #13
    str     w10, [x9, #UART_IBRD]
    mov     w10, #1
    str     w10, [x9, #UART_FBRD]
    // LCRH: 8 bits, FIFO enable (0x70)
    mov     w10, #0x70
    str     w10, [x9, #UART_LCRH]
    // IMSC: mask all interrupts (polling mode)
    str     wzr, [x9, #UART_IMSC]
    // CR: UARTEN | TXE | RXE (0x301)
    mov     w10, #0x301
    str     w10, [x9, #UART_CR]
    ret

// ----------------------------------------------------------------------------
// void serial_putc(char c)   (w0)
// ----------------------------------------------------------------------------
serial_putc:
    movz    x9, #0x0000
    movk    x9, #0x0900, lsl #16
    movz    w11, #0xFFFF                // bounded TXFF poll (avoid hard hang)
    movk    w11, #0x00FF, lsl #16
.Lsp_wait:
    ldr     w10, [x9, #UART_FR]
    tst     w10, #UART_FR_TXFF
    b.eq    .Lsp_put
    subs    w11, w11, #1
    b.ne    .Lsp_wait
.Lsp_put:
    str     w0, [x9, #UART_DR]
    ret

// ----------------------------------------------------------------------------
// int64 serial_try_getc(void) -> w0 = char (0..255) or -1 if none
// ----------------------------------------------------------------------------
serial_try_getc:
    movz    x9, #0x0000
    movk    x9, #0x0900, lsl #16
    ldr     w10, [x9, #UART_FR]
    tst     w10, #UART_FR_RXFE
    b.ne    .Lsg_none
    ldr     w0, [x9, #UART_DR]
    ret
.Lsg_none:
    mov     x0, #-1
    ret

// ----------------------------------------------------------------------------
// void console_write(const void *buf, uint64 len)   (x0, x1)
// CRLF translation: '\n' -> '\r' '\n'
// ----------------------------------------------------------------------------
console_write:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
.Lcw_lp:
    cbz     x20, .Lcw_done
    ldrb    w0, [x19]
    cmp     w0, #10
    b.ne    .Lcw_put
    mov     w0, #13
    bl      serial_putc
    mov     w0, #10
.Lcw_put:
    bl      serial_putc
    add     x19, x19, #1
    sub     x20, x20, #1
    b       .Lcw_lp
.Lcw_done:
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ----------------------------------------------------------------------------
// int64 console_readline(char *buf, uint64 max_len) -> x0 = len (>= 0)
// Echoes input, handles backspace (0x7F/0x08), ends on CR or LF.
// ----------------------------------------------------------------------------
console_readline:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0                     // buf
    sub     x20, x1, #1                 // max_len - 1
    mov     x21, xzr                    // len
.Lrl_lp:
    bl      serial_try_getc
    tst     x0, x0
    b.mi    .Lrl_lp                     // none -> poll
    cmp     w0, #13                     // CR
    b.eq    .Lrl_done
    cmp     w0, #10                     // LF
    b.eq    .Lrl_done
    cmp     w0, #127                    // DEL
    b.eq    .Lrl_bs
    cmp     w0, #8                      // BS
    b.eq    .Lrl_bs
    cmp     x21, x20
    b.hs    .Lrl_lp
    strb    w0, [x19, x21]
    add     x21, x21, #1
    bl      serial_putc                 // echo
    b       .Lrl_lp
.Lrl_bs:
    cbz     x21, .Lrl_lp
    sub     x21, x21, #1
    mov     w0, #8                      // BS, space, BS (erase on terminal)
    bl      serial_putc
    mov     w0, #32
    bl      serial_putc
    mov     w0, #8
    bl      serial_putc
    b       .Lrl_lp
.Lrl_done:
    strb    wzr, [x19, x21]
    mov     w0, #13
    bl      serial_putc
    mov     w0, #10
    bl      serial_putc
    mov     x0, x21
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ----------------------------------------------------------------------------
// void timer_init(void)   (nothing to do: CNTVCT always on at EL1)
// ----------------------------------------------------------------------------
timer_init:
    ret

// ----------------------------------------------------------------------------
// uint64 timer_ns(void)   — CNTVCT_EL0 based nanoseconds
// ----------------------------------------------------------------------------
timer_ns:
    mrs     x9, CNTVCT_EL0
    mrs     x10, CNTFRQ_EL0
    udiv    x11, x9, x10                // seconds
    msub    x12, x11, x10, x9           // remainder
    movz    x13, #0xCA00
    movk    x13, #0x3B9A, lsl #16       // 1e9
    mul     x11, x11, x13
    mul     x12, x12, x13
    udiv    x12, x12, x10
    add     x0, x11, x12
    ret

// ----------------------------------------------------------------------------
// void qemu_shutdown(void)
// Syscon poweroff first (accelerator-agnostic on QEMU virt: works under TCG
// and KVM alike), PSCI SYSTEM_OFF via SMC as fallback for real hardware.
// Order matters: at EL1 with HCR_EL2.TSC=0 (TCG), `smc` is UNDEF and the
// exception path would hang before ever reaching the syscon fallback.
// ----------------------------------------------------------------------------
qemu_shutdown:
    // QEMU virt syscon poweroff
    movz    x9, #0x0010
    movk    x9, #0x0900, lsl #16        // SYSCON_BASE
    mov     w10, #SYSCON_POWEROFF
    str     w10, [x9]
    // Fallback: PSCI SYSTEM_OFF via SMC
    movz    x0, #0x0008
    movk    x0, #0x8400, lsl #16        // PSCI_SYSTEM_OFF
    smc     #0
.Lqs_hang:
    wfi
    b       .Lqs_hang
