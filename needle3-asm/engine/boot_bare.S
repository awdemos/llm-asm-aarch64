// needle3-asm — bare-metal boot stub (QEMU -M virt).
// Sets up a stack, zeroes bss, fabricates argc/argv ("needle 32" = decode 32
// tokens), and enters the engine. File I/O is via semihosting (sys_bare.inc).

    .section .text
    .global _start
_start:
    // enable FP/SIMD at EL1 (CPACR_EL1.FPEN = 0b11) — trapped otherwise
    mrs     x9, cpacr_el1
    orr     x9, x9, #(0b11 << 20)
    msr     cpacr_el1, x9
    isb
    // install exception vectors (print ESR/ELR and exit on any trap)
    adrp    x10, exc_vectors
    add     x10, x10, :lo12:exc_vectors
    mrs     x9, CurrentEL
    lsr     x9, x9, #2
    cmp     x9, #2
    b.eq    .Lel2
    msr     vbar_el1, x10
    b       .Lvbar
.Lel2:
    msr     vbar_el2, x10
.Lvbar:
    isb
    adrp    x0, _stack_top
    add     x0, x0, :lo12:_stack_top
    mov     sp, x0
    // early marker
    adrp    x0, prog_path
    add     x0, x0, :lo12:prog_path
    adrp    x1, msg_b
    add     x1, x1, :lo12:msg_b
    movz    x2, #2
    bl      append_file
    // zero bss (gt, wsp, heap_ptr)
    adrp    x0, gt
    add     x0, x0, :lo12:gt
    adrp    x1, _bss_end
    add     x1, x1, :lo12:_bss_end
.Lz:
    cmp     x0, x1
    b.ge    .Lzd
    str     xzr, [x0], #8
    b       .Lz
.Lzd:
    // fabricate argc/argv
    sub     sp, sp, #32
    movz    x0, #2
    str     x0, [sp]                   // argc
    adrp    x0, arg0
    add     x0, x0, :lo12:arg0
    str     x0, [sp, #8]               // argv[0]
    adrp    x0, arg1
    add     x0, x0, :lo12:arg1
    str     x0, [sp, #16]              // argv[1]
    // console banner
    movz    x0, #1
    adrp    x1, msg_boot
    add     x1, x1, :lo12:msg_boot
    bl      sh_puts
    bl      needle_start
.Lhang:
    wfe
    b       .Lhang

    .section .rodata
msg_b:  .asciz "B\n"
prog_path: .asciz "data/bare_progress.txt"
arg0:   .asciz "needle"
arg1:   .asciz "32"
msg_boot: .asciz "needle: bare-metal boot, decoding 32 tokens...\n"

    .section .bss
    .align 4
_stack: .skip 1048576
_stack_top:

    // exception vectors: 16 entries x 0x80, all -> exc_sync
    .balign 2048
exc_vectors:
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128
    b       exc_sync
    .balign 128

// exc_sync: print "EXC esr=XXXXXXXX elr=XXXXXXXXXXXXXXXX" and exit(4)
exc_sync:
    // copy template to exc_buf (39 bytes)
    adrp    x9, exc_template
    add     x9, x9, :lo12:exc_template
    adrp    x10, exc_buf
    add     x10, x10, :lo12:exc_buf
    mov     x11, #5
.Lcp:
    ldr     x12, [x9], #8
    str     x12, [x10], #8
    subs    x11, x11, #1
    b.ne    .Lcp
    mrs     x14, esr_el1
    adrp    x12, exc_buf
    add     x12, x12, :lo12:exc_buf
    add     x12, x12, #8
    movz    x13, #8
    bl      hexout
    mrs     x14, elr_el1
    adrp    x12, exc_buf
    add     x12, x12, :lo12:exc_buf
    add     x12, x12, #21
    movz    x13, #16
    bl      hexout
    adrp    x0, exc_path
    add     x0, x0, :lo12:exc_path
    adrp    x1, exc_buf
    add     x1, x1, :lo12:exc_buf
    movz    x2, #39
    bl      append_file
    movz    x0, #4
    b       exit

// hexout: x12=dst, x13=ndigits, x14=value (most significant first)
hexout:
    sub     x13, x13, #1
    lsl     x15, x13, #2               // shift = (n-1)*4
.Lh:
    lsr     x16, x14, x15
    and     x16, x16, #15
    cmp     x16, #10
    b.lt    .Lhd
    add     x16, x16, #'a'-10-'0'
.Lhd:
    add     x16, x16, #'0'
    strb    w16, [x12], #1
    subs    x15, x15, #4
    b.ge    .Lh
    ret

    .section .rodata
exc_template: .asciz "EXC esr=........ elr=................\n"
exc_path:     .asciz "data/bare_exception.txt"
    .section .bss
    .align 4
exc_buf: .skip 48
