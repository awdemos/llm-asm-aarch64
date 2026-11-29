// needle3-asm — bare-metal (QEMU semihosting) syscall replacements.
// Same interface as sys.inc: atoi, map_file, alloc, write_file, plus exit.
// File I/O goes through ARM semihosting (HLT #0xF000); memory is a bump
// allocator over the heap region after _bss_end (see engine/needle.ld).

    .equ SH_OPEN,   0x01
    .equ SH_CLOSE,  0x02
    .equ SH_WRITE,  0x05
    .equ SH_READ,   0x06
    .equ SH_EXIT,   0x18
    .equ ADP_EXIT,  0x20026

// sh_puts(x0=fd, x1=str): write NUL-terminated string via semihosting
    .global sh_puts
sh_puts:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0                    // fd
    mov     x20, x1                    // str
    mov     x0, x1
    bl      strlen
    sub     sp, sp, #32
    str     x19, [sp, #0]
    str     x20, [sp, #8]
    str     x0, [sp, #16]
    movz    x0, #SH_WRITE
    mov     x1, sp
    bl      sh_call
    add     sp, sp, #32
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// atoi(x0=str) -> x0
atoi:
    mov     x1, xzr
.La:
    ldrb    w2, [x0], #1
    sub     w2, w2, #'0'
    cmp     w2, #9
    b.hi    .Lad
    movz    x3, #10
    mul     x1, x1, x3
    add     x1, x1, x2
    b       .La
.Lad:
    mov     x0, x1
    ret

// sh_call: x0 = op, x1 = param block -> x0 result
sh_call:
    hlt     #0xf000
    ret

// strlen(x0=str) -> x0
strlen:
    mov     x1, x0
.Ls:
    ldrb    w2, [x1], #1
    cbnz    w2, .Ls
    sub     x0, x1, x0
    sub     x0, x0, #1
    ret

// alloc(x0=bytes) -> x0 = ptr (bump, 16-aligned)
alloc:
    adrp    x9, heap_ptr
    add     x9, x9, :lo12:heap_ptr
    ldr     x10, [x9]
    cbnz    x10, .Lal_have
    adrp    x10, _heap_start
    add     x10, x10, :lo12:_heap_start
.Lal_have:
    add     x10, x10, #15
    and     x10, x10, #~15
    add     x11, x10, x0
    adrp    x12, _heap_end
    add     x12, x12, :lo12:_heap_end
    cmp     x11, x12
    b.hi    .Lal_oom
    str     x11, [x9]
    mov     x0, x10
    ret
.Lal_oom:
    movz    x0, #2
    adrp    x1, msg_oom
    add     x1, x1, :lo12:msg_oom
    bl      sh_puts
    movz    x0, #3
    b       exit

// map_file(x0=path, x1=bytes) -> x0 = ptr (semihosting open/read/close)
map_file:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                    // path
    mov     x20, x1                    // bytes
    // open {path, mode=1 ("rb"), len}
    mov     x0, x19
    bl      strlen
    sub     sp, sp, #32
    str     x19, [sp, #0]
    movz    x9, #1
    str     x9, [sp, #8]
    str     x0, [sp, #16]
    movz    x0, #SH_OPEN
    mov     x1, sp
    bl      sh_call
    add     sp, sp, #32
    mov     x21, x0                    // fd
    cmp     x21, #0
    b.lt    .Lmf_fail
    // buf = alloc(bytes)
    mov     x0, x20
    bl      alloc
    mov     x22, x0                    // buf
    // read loop
    mov     x23, x20                   // remaining
.Lmf_rd:
    cbz     x23, .Lmf_close
    sub     sp, sp, #32
    str     x21, [sp, #0]
    sub     x9, x20, x23
    add     x9, x22, x9
    str     x9, [sp, #8]
    str     x23, [sp, #16]
    movz    x0, #SH_READ
    mov     x1, sp
    bl      sh_call                    // x0 = bytes not read
    add     sp, sp, #32
    cmp     x0, x23
    b.eq    .Lmf_rdfail                // no progress -> fatal
    mov     x23, x0
    b       .Lmf_rd
.Lmf_close:
    sub     sp, sp, #16
    str     x21, [sp, #0]
    movz    x0, #SH_CLOSE
    mov     x1, sp
    bl      sh_call
    add     sp, sp, #16
    mov     x0, x22
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret
.Lmf_fail:
    movz    x0, #2
    adrp    x1, msg_openfail
    add     x1, x1, :lo12:msg_openfail
    bl      sh_puts
    movz    x0, #2
    b       exit
.Lmf_rdfail:
    movz    x0, #2
    adrp    x1, msg_readfail
    add     x1, x1, :lo12:msg_readfail
    bl      sh_puts
    movz    x0, #2
    b       exit

// write_file(x0=path, x1=buf, x2=bytes)
write_file:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x1                    // buf
    mov     x20, x2                    // bytes
    mov     x23, x0                    // path
    mov     x0, x23
    bl      strlen
    sub     sp, sp, #32
    str     x23, [sp, #0]
    movz    x9, #5                     // mode "wb"
    str     x9, [sp, #8]
    str     x0, [sp, #16]
    movz    x0, #SH_OPEN
    mov     x1, sp
    bl      sh_call
    add     sp, sp, #32
    mov     x21, x0                    // fd
    mov     x23, x20                   // remaining
.Lwf_wr:
    cbz     x23, .Lwf_close
    sub     sp, sp, #32
    str     x21, [sp, #0]
    sub     x9, x20, x23
    add     x9, x19, x9
    str     x9, [sp, #8]
    str     x23, [sp, #16]
    movz    x0, #SH_WRITE
    mov     x1, sp
    bl      sh_call
    add     sp, sp, #32
    cmp     x0, x23
    b.eq    .Lwf_close
    mov     x23, x0
    b       .Lwf_wr
.Lwf_close:
    sub     sp, sp, #16
    str     x21, [sp, #0]
    movz    x0, #SH_CLOSE
    mov     x1, sp
    bl      sh_call
    add     sp, sp, #16
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// append_file(x0=path, x1=buf, x2=bytes): open "ab", write, close
    .global append_file
append_file:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x1                    // buf
    mov     x20, x2                    // bytes
    mov     x23, x0                    // path
    mov     x0, x23
    bl      strlen
    sub     sp, sp, #32
    str     x23, [sp, #0]
    movz    x9, #9                     // mode "ab"
    str     x9, [sp, #8]
    str     x0, [sp, #16]
    movz    x0, #SH_OPEN
    mov     x1, sp
    bl      sh_call
    add     sp, sp, #32
    mov     x21, x0                    // fd
    cmp     x21, #0
    b.lt    .Laf_done
    sub     sp, sp, #32
    str     x21, [sp, #0]
    str     x19, [sp, #8]
    str     x20, [sp, #16]
    movz    x0, #SH_WRITE
    mov     x1, sp
    bl      sh_call
    add     sp, sp, #32
    sub     sp, sp, #16
    str     x21, [sp, #0]
    movz    x0, #SH_CLOSE
    mov     x1, sp
    bl      sh_call
    add     sp, sp, #16
.Laf_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// exit(x0=code)
    .global exit
exit:
    stp     x0, x30, [sp, #-16]!
    movz    x0, #1
    adrp    x1, msg_exit
    add     x1, x1, :lo12:msg_exit
    bl      sh_puts
    ldp     x0, x30, [sp], #16
    sub     sp, sp, #16
    movz    x9, #(ADP_EXIT & 0xFFFF)
    movk    x9, #((ADP_EXIT >> 16) & 0xFFFF), lsl #16
    str     x9, [sp, #0]
    movz    x0, #SH_EXIT
    mov     x1, sp
    bl      sh_call
.Lhang:
    wfe
    b       .Lhang

    .section .rodata
msg_oom:       .asciz "needle: heap exhausted\n"
msg_openfail:  .asciz "needle: cannot open weight file (run from needle3-asm/)\n"
msg_readfail:  .asciz "needle: short read on weight file\n"
msg_exit:      .asciz "needle: exit\n"

    .section .text
