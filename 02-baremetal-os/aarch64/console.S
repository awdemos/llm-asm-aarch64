/* PL011 UART console (QEMU virt, no MMU/interrupts) */

.equ PL011_BASE,    0x09000000
.equ PL011_DR,      (PL011_BASE + 0x00)   /* DATA: read/write */
.equ PL011_FR,      (PL011_BASE + 0x18)   /* FLAG: read only */
.equ PL011_IBRD,    (PL011_BASE + 0x24)   /* Integer baud divisor */
.equ PL011_FBRD,    (PL011_BASE + 0x28)   /* Fractional baud divisor */
.equ PL011_LCRH,    (PL011_BASE + 0x2C)   /* Line control */
.equ PL011_CR,      (PL011_BASE + 0x30)   /* Control */

/* FR bits */
.equ FR_TXFE,       (1 << 7)              /* transmit FIFO empty */
.equ FR_RXFE,       (1 << 4)              /* receive FIFO empty */

.text

/* console_init: configure PL011 for 115200 8N1, TX+RX */
.global console_init
console_init:
    mov     w1, #0
    ldr     x0, =PL011_LCRH
    str     w1, [x0]                      /* disable FIFOs, reset */

    /* baud: 115200 @ 19.2 MHz (QEMU default: 24 MHz / 15625 = 1536; use 115200) */
    /* IBRD = 24,000,000 / 115,200 = 208.3 -> 208 (approx 114,286 bps, works) */
    ldr     x0, =PL011_IBRD
    mov     w1, #208
    str     w1, [x0]

    ldr     x0, =PL011_FBRD
    str     wzr, [x0]

    /* LCRH: 8 data bits, no parity, 1 stop (>0.5**  */
    ldr     x0, =PL011_LCRH
    mov     w1, #0x60
    str     w1, [x0]

    /* CR: UARTEN | TXE | RXE */
    ldr     x0, =PL011_CR
    mov     w1, #0x301
    str     w1, [x0]
    ret

/* console_putc(x0 = byte) — blocking write */
.global console_putc
console_putc:
    ldr     x1, =PL011_FR
.Lputc_wait:
    ldr     w3, [x1]
    tst     w3, #(1 << 7)                /* TXFE */
    b.eq    .Lputc_wait                 /* TXFE clear: keep waiting */
    b       .Lputc_ok                   /* TXFE set: write DR */
.Lputc_ok:
    mov     w3, w0
    ldr     x1, =PL011_DR
    str     w3, [x1]
    ret

/* console_write(x0 = buf, x1 = len) — writes raw bytes */
.global console_write
console_write:
    cbz     x1, .Lwrite_done
    cbz     x0, .Lwrite_done
    mov     x2, x1                        /* save len (x1 clobbered by callee) */
    mov     x9, x0                        /* save buf address in x9 (callee-saved) */
.Lwrite_lp:
    ldrb    w3, [x9]
    mov     w0, w3
    bl      console_putc
    add     x9, x9, #1
    sub     x2, x2, #1
    cbnz    x2, .Lwrite_lp
.Lwrite_done:
    ret

/* console_write_cstr(x0 = cstr) */
.global console_write_cstr
console_write_cstr:
    cbz     x0, .Ldone_cstr
    mov     x1, x0
.Llen_lp:
    ldrb    w2, [x1], #1
    cbz     w2, .Llen_done
    b       .Llen_lp
.Llen_done:
    sub     x1, x1, x0
    sub     x1, x1, #1                 /* exclude the NUL */
    bl      console_write
.Ldone_cstr:
    ret

/* console_readline(x0 = buf, x1 = max_len) -> x0 = length or -1 on EOF
 * Reads until newline or EOF. Strips trailing CR/LF. NUL-terminates buf. */
.global console_readline
console_readline:
    cbz     x1, .Lread_err
    ldr     x2, =PL011_FR
    mov     x3, x1                        /* max_len */
    mov     x4, xzr                       /* count */
.Lread_loop:
    ldr     w5, [x2]
    tst     w5, #(1 << 4)                /* RXFE — if set, nothing to read */
    b.ne    .Lread_loop

    ldr     x1, =PL011_DR
    ldr     w5, [x1]

    /* Ctrl-D (0x04) -> EOF */
    cmp     w5, #0x04
    b.eq    .Lread_eof

    /* CR / LF -> end of line */
    cmp     w5, #0x0A
    b.eq    .Lread_end
    cmp     w5, #0x0D
    b.eq    .Lread_end

    /* Backspace (0x08 or 0x7F) */
    cmp     w5, #0x08
    b.eq    .Lback
    cmp     w5, #0x7F
    b.eq    .Lback

    /* printable */
    cmp     w5, #0x20
    b.lo    .Lread_loop

    /* store into buf */
    cmp     x4, x3
    b.hs    .Lread_end
    strb    w5, [x0, x4]
    add     x4, x4, #1
    b       .Lread_loop

.Lback:
    cmp     x4, #0
    b.le    .Lread_loop
    sub     x4, x4, #1
    /* echo backspace */
    mov     w0, #0x08
    bl      console_putc
    mov     w0, #0x20
    bl      console_putc
    mov     w0, #0x08
    bl      console_putc
    b       .Lread_loop

.Lread_end:
    strb    wzr, [x0, x4]
    mov     x0, x4
    ret

.Lread_eof:
    strb    wzr, [x0, x4]
    mov     x0, #-1
    ret

.Lread_err:
    mov     x0, #-1
    ret
