// needle3-asm — shared no-libc Linux syscall helpers (included by harnesses)

    .equ SYS_openat, 56
    .equ SYS_write,  64
    .equ SYS_close,  57
    .equ SYS_mmap,   222
    .equ SYS_exit,   93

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

// map_file(x0=path, x1=bytes) -> x0 = ptr (open O_RDONLY + mmap)
map_file:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x1                    // bytes
    mov     x1, x0                     // path
    mov     x0, #-100                  // AT_FDCWD
    mov     x2, xzr                    // O_RDONLY
    mov     x3, xzr
    movz    x8, #SYS_openat
    svc     #0
    mov     x20, x0                    // fd
    cmp     x20, #0
    b.lt    .Lmf_err
    mov     x0, xzr
    mov     x1, x19                    // length
    movz    x2, #1                     // PROT_READ
    movz    x3, #2                     // MAP_PRIVATE
    mov     x4, x20                    // fd
    mov     x5, xzr                    // offset
    movz    x8, #SYS_mmap
    svc     #0
    mov     x19, x0
    mov     x0, x20
    movz    x8, #SYS_close
    svc     #0
    mov     x0, x19
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret
.Lmf_err:
    movz    x0, #2                     // stderr
    adrp    x1, msg_mapfail
    add     x1, x1, :lo12:msg_mapfail
    movz    x2, #45
    movz    x8, #SYS_write
    svc     #0
    movz    x0, #2
    movz    x8, #SYS_exit
    svc     #0

// alloc(x0=bytes) -> x0 = ptr (anonymous rw mmap, zero-filled)
alloc:
    mov     x1, x0
    mov     x0, xzr
    movz    x2, #3                     // PROT_READ|WRITE
    movz    x3, #0x22                  // MAP_PRIVATE|ANON
    movn    x4, #0                     // fd = -1
    mov     x5, xzr
    movz    x8, #SYS_mmap
    svc     #0
    ret

// write_file(x0=path, x1=buf, x2=bytes)
write_file:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x1                    // buf
    mov     x20, x2                    // bytes
    mov     x1, x0                     // path
    mov     x0, #-100                  // AT_FDCWD
    movz    x2, #0x241                 // O_WRONLY|O_CREAT|O_TRUNC
    movz    x3, #0x1a4                 // 0644
    movz    x8, #SYS_openat
    svc     #0
    mov     x9, x0                     // fd
    mov     x0, x9
    mov     x1, x19
    mov     x2, x20
    movz    x8, #SYS_write
    svc     #0
    mov     x0, x9
    movz    x8, #SYS_close
    svc     #0
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

    .section .rodata
msg_mapfail: .asciz "needle: cannot open weight file (run from needle3-asm/)\n"
    .section .text
