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
