# ============================================================================
# syscalls.S - Raw Linux aarch64 syscall wrappers & tiny formatting helpers
# Native AArch64 GNU assembler source (zero libc, zero external dependencies)
# ============================================================================

.include "constants.inc"

# Generic raw syscall wrapper: x8 = syscall number, svc #0
.macro SYSCALL nr
    mov     x8, \nr
    svc     #0
.endm

    .section .text

    .global sys_openat_ro
    .global sys_openat_wr
    .global sys_close
    .global sys_fstat
    .global sys_mmap_file
    .global sys_mmap_anon
    .global sys_munmap
    .global sys_futex
    .global sys_write_all
    .global sys_clock_ns
    .global sys_exit_group
    .global str_len
    .global str_eq
    .global parse_u64
    .global parse_f32
    .global write_cstr
    .global write_u64
    .global write_f64_2dp

# int64 sys_openat_ro(const char *path)
# x0 = path -> x0 = fd (or negative errno)
sys_openat_ro:
    mov     x9, x0
    mov     x10, AT_FDCWD
    mov     x11, O_RDONLY
    mov     x8, SYS_openat
    mov     x0, x10                     // dirfd = AT_FDCWD
    mov     x1, x9                      // pathname
    mov     x2, x11                     // flags = O_RDONLY
    mov     x3, #0                      // mode
    SYSCALL SYS_openat
    ret

# int64 sys_openat_wr(const char *path)
# x0 = path -> x0 = fd (or negative errno)
sys_openat_wr:
    mov     x9, x0
    mov     x10, AT_FDCWD
    mov     x11, O_WRONLY_CREAT_TR
    mov     x12, MODE_0644
    mov     x8, SYS_openat
    mov     x0, x10                     // dirfd = AT_FDCWD
    mov     x1, x9                      // pathname
    mov     x2, x11                     // flags
    mov     x3, x12                     // mode
    SYSCALL SYS_openat
    ret

# int64 sys_close(int fd)
sys_close:
    mov     x8, SYS_close
    SYSCALL SYS_close
    ret

# int64 sys_fstat(int fd, void *statbuf)
sys_fstat:
    mov     x8, SYS_fstat
    SYSCALL SYS_fstat
    ret

# void *sys_mmap_file(uint64 size, int fd)
# x0 = size, x1 = fd -> x0 = mapped addr (or negative errno)
sys_mmap_file:
    mov     x9, x0
    mov     x10, x1
    mov     x11, PROT_READ
    mov     x12, MAP_PRIVATE
    mov     x8, SYS_mmap
    mov     x0, #0
    mov     x1, x9
    mov     x2, x11
    mov     x3, x12
    mov     x4, x10
    mov     x5, #0
    SYSCALL SYS_mmap
    ret

# void *sys_mmap_anon(uint64 size)
# x0 = size -> x0 = mapped addr (zeroed, page-aligned)
sys_mmap_anon:
    mov     x9, x0
    mov     x8, SYS_mmap
    mov     x0, #0
    mov     x1, x9
    mov     x2, PROT_RW
    mov     x3, MAP_PRIV_ANON
    mov     x4, -1
    mov     x5, #0
    SYSCALL SYS_mmap
    ret

# int64 sys_munmap(void *addr, uint64 size)
sys_munmap:
    mov     x8, SYS_munmap
    SYSCALL SYS_munmap
    ret

# int64 sys_futex(void *uaddr, int op, int val, void *timeout)
# Remaining syscall arguments (uaddr2, val3) pass through in x4/x5.
sys_futex:
    mov     x8, SYS_futex
    SYSCALL SYS_futex
    ret

# int64 sys_write_all(int fd, const void *buf, uint64 len)
# Handles partial writes reliably. Returns 0 on success, <0 on error.
sys_write_all:
    stp     x19, x20, [sp, #-16]!
    mov     w19, w0
    mov     x20, x1
    sys_write_all_loop:
    cbz     x2, sys_write_all_done
    mov     x0, x19
    mov     x1, x20
    SYSCALL SYS_write
    cmn     x0, #4
    b.eq    sys_write_all_loop
    cmp     x0, #0
    b.le    sys_write_all_err
    add     x20, x20, x0
    sub     x2, x2, x0
    b       sys_write_all_loop
sys_write_all_done:
    mov     x0, #0
    ldp     x19, x20, [sp], #16
    ret
sys_write_all_err:
    ldp     x19, x20, [sp], #16
    ret

# uint64 sys_clock_ns(void)
# Returns CLOCK_MONOTONIC time in nanoseconds.
sys_clock_ns:
    sub     sp, sp, #16
    mov     w0, #1
    mov     x1, sp
    SYSCALL SYS_clock_gettime
    ldr     x9, [sp]
    mov     x10, #1000
    movk     x10, #2762, lsl #16
    movk     x10, #953, lsl #32
    mul     x9, x9, x10
    ldr     x10, [sp, #8]
    add     x0, x9, x10
    add     sp, sp, #16
    ret

# void sys_exit_group(int code)
sys_exit_group:
    mov     x8, SYS_exit_group
    SYSCALL SYS_exit_group
    brk     #0

# uint64 str_len(const char *s)
str_len:
    mov     x9, x0
    mov     x10, x0
    mov     x0, #0
str_len_loop:
    ldrb    w11, [x10]
    cbz     w11, str_len_ret
    add     x10, x10, #1
    add     x0, x0, #1
    b       str_len_loop
str_len_ret:
    ret

# int str_eq(const char *a, const char *b) -> 1 if equal, 0 otherwise
str_eq:
    mov     x9, x0
    mov     x10, x1
str_eq_loop:
    ldrb    w11, [x9]
    ldrb    w12, [x10]
    cmp     w11, w12
    b.ne    str_eq_ne
    cbz     w11, str_eq_eq
    add     x9, x9, #1
    add     x10, x10, #1
    b       str_eq_loop
str_eq_eq:
    mov     x0, #1
    ret
str_eq_ne:
    mov     x0, #0
    ret

# uint64 parse_u64(const char *s)
# Parses unsigned decimal integer until non-digit.
parse_u64:
    mov     x9, x0
    mov     x10, x0
parse_u64_loop:
    ldrb    w11, [x10]
    sub     w11, w11, #48
    cmp     w11, #9
    b.hi    parse_u64_done
    mov     x12, x9
    mov     x13, #10
    mul     x12, x12, x13
    add     x12, x12, x11
    mov     x9, x12
    add     x10, x10, #1
    b       parse_u64_loop
parse_u64_done:
    mov     x0, x9
    ret

# float parse_f32(const char *s) -> s0
# Parses simple decimal float like "0.0", "0.6", "0.95", "1.25".
parse_f32:
    mov     x9, #0
    scvtf    d0, w9
    mov     x10, #10
    scvtf    d1, w10
    ldr     d4, d_tenth
    mov     w11, #0
    ldrb    w12, [x0]
    mov     w13, #45
    cmp     w12, w13
    b.ne    parse_f32_int_lp
    mov     w11, #1
    add     x0, x0, #1
parse_f32_int_lp:
    ldrb    w12, [x0]
    sub     w12, w12, #48
    cmp     w12, #9
    b.hi    parse_f32_check_dot
    scvtf    d2, w12
    fmul     d0, d0, d1
    fadd     d0, d0, d2
    add     x0, x0, #1
    b       parse_f32_int_lp
parse_f32_check_dot:
    ldrb    w12, [x0]
    mov     w13, #46
    cmp     w12, w13
    b.ne    parse_f32_finish
    add     x0, x0, #1
    fmov     d2, d4
parse_f32_frac_lp:
    ldrb    w12, [x0]
    sub     w12, w12, #48
    cmp     w12, #9
    b.hi    parse_f32_finish
    scvtf    d3, w12
    fmul     d3, d3, d2
    fadd     d0, d0, d3
    fmul     d2, d2, d4
    add     x0, x0, #1
    b       parse_f32_frac_lp
parse_f32_finish:
    cbz     w11, parse_f32_to_f32
    fneg     d0, d0
parse_f32_to_f32:
    fcvt    s0, d0
    ret

# void write_cstr(int fd, const char *s)
write_cstr:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x0, x1
    bl      str_len
    mov     x1, x20
    mov     x2, x0
    mov     x0, x19
    bl      sys_write_all
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

# void write_u64(int fd, uint64 val)
write_u64:
    stp     x19, x20, [sp, #-16]!
    sub     sp, sp, #64
    str     x30, [sp, #56]
    mov     x19, x0
    mov     x20, x1
    mov     x9, sp
    add     x9, x9, #63
    mov     x10, #10
    mov     x11, x20
    cbz     x11, write_u64_zero
    b       write_u64_loop
write_u64_zero:
    sub     x9, x9, #1
    mov     w14, #48
    strb    w14, [x9]
    b       write_u64_emit
write_u64_loop:
    mov     x12, x11
    udiv    x12, x12, x10
    mov     x13, x12
    mul     x13, x13, x10
    sub     x13, x11, x13
    sub     x9, x9, #1
    mov     w14, w13
    add     w14, w14, #48
    strb    w14, [x9]
    mov     x11, x12
    cbz     x11, write_u64_emit
    b       write_u64_loop
write_u64_emit:
    mov     x0, x19
    mov     x1, x9
    mov     x15, sp
    add     x15, x15, #63
    sub     x2, x15, x9
    bl      sys_write_all
    ldr     x30, [sp, #56]
    add     sp, sp, #64
    ldp     x19, x20, [sp], #16
    ret

# void write_f64_2dp(int fd, double val)
# Formats non-negative double with 2 decimal places (e.g., "123.45").
write_f64_2dp:
    stp     x19, x20, [sp, #-16]!
    sub     sp, sp, #32
    str     x30, [sp, #24]
    mov     x19, x0
    ldr     d1, d_100
    fmul     d0, d0, d1
    ldr     d2, d_half
    fadd     d0, d0, d2
    fcvtzs   x0, d0
    mov     x1, x0
    asr     x1, x1, #63
    and     x1, x1, x0
    cbz     x1, write_f64_2dp_pos
    mov     x0, #0
write_f64_2dp_pos:
    mov     x1, x0
    mov     x2, #100
    udiv    x3, x1, x2
    mov     x4, x3
    mul     x4, x4, x2
    sub     x20, x0, x4
    mov     x1, x3
    mov     x0, x19
    bl      write_u64
    mov     w2, #46
    strb    w2, [sp]
    mov     x5, x20
    mov     x6, #10
    udiv    x7, x5, x6
    mov     x8, x7
    mul     x8, x8, x6
    sub     x8, x5, x8
    mov     w3, w7
    add     w3, w3, #48
    strb    w3, [sp, #1]
    mov     w4, w8
    add     w4, w4, #48
    strb    w4, [sp, #2]
    mov     x0, x19
    mov     x1, sp
    mov     x2, #3
    bl      sys_write_all
    ldr     x30, [sp, #24]
    add     sp, sp, #32
    ldp     x19, x20, [sp], #16
    ret

    .section .rodata
    .align 16
d_ten:      .double 10.0
d_tenth:    .double 0.1
d_100:      .double 100.0
d_half:     .double 0.5
d_signbit:  .quad 0x8000000000000000
