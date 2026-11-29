// ============================================================================
// syscalls.S — Raw Linux AArch64 syscall wrappers & tiny formatting helpers
// Zero libc, zero external libraries.
// ============================================================================

.include "constants.inc"

.macro DO_SVC nr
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

// ----------------------------------------------------------------------------
// int64 sys_openat_ro(const char *path)
// x0 = path -> x0 = fd (or negative errno)
// ----------------------------------------------------------------------------
sys_openat_ro:
    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #O_RDONLY
    mov     x3, xzr
    DO_SVC  SYS_openat
    ret

// ----------------------------------------------------------------------------
// int64 sys_openat_wr(const char *path)
// x0 = path -> x0 = fd (or negative errno)
// ----------------------------------------------------------------------------
sys_openat_wr:
    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #O_WRONLY_CREAT_TR
    mov     x3, #MODE_0644
    DO_SVC  SYS_openat
    ret

// ----------------------------------------------------------------------------
// int64 sys_close(int fd)
// ----------------------------------------------------------------------------
sys_close:
    DO_SVC  SYS_close
    ret

// ----------------------------------------------------------------------------
// int64 sys_fstat(int fd, void *statbuf)
// ----------------------------------------------------------------------------
sys_fstat:
    DO_SVC  SYS_fstat
    ret

// ----------------------------------------------------------------------------
// void *sys_mmap_file(uint64 size, int fd)
// x0 = size, x1 = fd -> x0 = mapped addr (or negative errno)
// ----------------------------------------------------------------------------
sys_mmap_file:
    mov     x4, x1              // fd
    mov     x1, x0              // length
    mov     x0, xzr             // addr = NULL
    mov     x2, #PROT_READ
    mov     x3, #MAP_PRIVATE
    mov     x5, xzr             // offset = 0
    DO_SVC  SYS_mmap
    ret

// ----------------------------------------------------------------------------
// void *sys_mmap_anon(uint64 size)
// x0 = size -> x0 = mapped addr (zeroed, page-aligned)
// ----------------------------------------------------------------------------
sys_mmap_anon:
    mov     x1, x0              // length
    mov     x0, xzr             // addr = NULL
    mov     x2, #PROT_RW
    mov     x3, #MAP_PRIV_ANON
    mov     x4, #-1             // fd = -1
    mov     x5, xzr             // offset = 0
    DO_SVC  SYS_mmap
    ret

// ----------------------------------------------------------------------------
// int64 sys_munmap(void *addr, uint64 size)
// ----------------------------------------------------------------------------
sys_munmap:
    DO_SVC  SYS_munmap
    ret

// ----------------------------------------------------------------------------
// int64 sys_write_all(int fd, const void *buf, uint64 len)
// Handles partial writes reliably. Returns 0 on success, <0 on error.
// ----------------------------------------------------------------------------
sys_write_all:
    stp     x19, x20, [sp, #-16]!
    mov     w19, w0             // fd
    mov     x20, x1             // buf
.Lwa_loop:
    cbz     x2, .Lwa_done
    mov     w0, w19
    mov     x1, x20
    DO_SVC  SYS_write
    cmn     x0, #4              // EINTR
    b.eq    .Lwa_loop
    cmp     x0, #0
    b.le    .Lwa_err
    add     x20, x20, x0
    sub     x2, x2, x0
    b       .Lwa_loop
.Lwa_done:
    mov     x0, #0
    ldp     x19, x20, [sp], #16
    ret
.Lwa_err:
    ldp     x19, x20, [sp], #16
    ret

// ----------------------------------------------------------------------------
// uint64 sys_clock_ns(void)
// Returns CLOCK_MONOTONIC time in nanoseconds.
// ----------------------------------------------------------------------------
sys_clock_ns:
    sub     sp, sp, #16         // struct timespec { int64 tv_sec; int64 tv_nsec; }
    mov     w0, #CLOCK_MONOTONIC
    mov     x1, sp
    DO_SVC  SYS_clock_gettime
    ldr     x9, [sp]            // tv_sec
    movz    x10, #0xCA00
    movk    x10, #0x3B9A, lsl #16   // 1000000000
    mul     x9, x9, x10
    ldr     x10, [sp, #8]       // tv_nsec
    add     x0, x9, x10
    add     sp, sp, #16
    ret

// ----------------------------------------------------------------------------
// void sys_exit_group(int code)
// ----------------------------------------------------------------------------
sys_exit_group:
    DO_SVC  SYS_exit_group
    brk     #0

// ----------------------------------------------------------------------------
// uint64 str_len(const char *s)
// ----------------------------------------------------------------------------
str_len:
    mov     x1, xzr
.Lsl_lp:
    ldrb    w2, [x0, x1]
    cbz     w2, .Lsl_ret
    add     x1, x1, #1
    b       .Lsl_lp
.Lsl_ret:
    mov     x0, x1
    ret

// ----------------------------------------------------------------------------
// int str_eq(const char *a, const char *b) -> 1 if equal, 0 otherwise
// ----------------------------------------------------------------------------
str_eq:
.Lse_lp:
    ldrb    w2, [x0]
    ldrb    w3, [x1]
    cmp     w2, w3
    b.ne    .Lse_ne
    cbz     w2, .Lse_eq
    add     x0, x0, #1
    add     x1, x1, #1
    b       .Lse_lp
.Lse_eq:
    mov     w0, #1
    ret
.Lse_ne:
    mov     w0, wzr
    ret

// ----------------------------------------------------------------------------
// uint64 parse_u64(const char *s)
// Parses unsigned decimal integer until non-digit.
// ----------------------------------------------------------------------------
parse_u64:
    mov     x1, xzr             // acc
    mov     x3, #10
.Lpu_lp:
    ldrb    w2, [x0]
    sub     w2, w2, #'0'
    cmp     w2, #9
    b.hi    .Lpu_done
    mul     x1, x1, x3
    add     x1, x1, x2
    add     x0, x0, #1
    b       .Lpu_lp
.Lpu_done:
    mov     x0, x1
    ret

// ----------------------------------------------------------------------------
// float parse_f32(const char *s) -> s0
// Parses simple decimal float like "0.0", "0.6", "0.95", "1.25".
// ----------------------------------------------------------------------------
parse_f32:
    fmov    d0, xzr             // integer + frac accumulator (in double)
    mov     x4, #10
    ucvtf   d1, x4              // d1 = 10.0
    mov     x2, xzr             // sign flag
    ldrb    w4, [x0]
    cmp     w4, #'-'
    b.ne    .Lpf_int_lp
    mov     x2, #1
    add     x0, x0, #1
.Lpf_int_lp:
    ldrb    w4, [x0]
    sub     w4, w4, #'0'
    cmp     w4, #9
    b.hi    .Lpf_check_dot
    fmul    d0, d0, d1
    ucvtf   d2, w4
    fadd    d0, d0, d2
    add     x0, x0, #1
    b       .Lpf_int_lp
.Lpf_check_dot:
    ldrb    w4, [x0]
    cmp     w4, #'.'
    b.ne    .Lpf_finish
    add     x0, x0, #1
    movz    x4, #0x999A
    movk    x4, #0x9999, lsl #16
    movk    x4, #0x9999, lsl #32
    movk    x4, #0x3FB9, lsl #48
    fmov    d3, x4              // weight = 0.1 (exact double bits)
.Lpf_frac_lp:
    ldrb    w4, [x0]
    sub     w4, w4, #'0'
    cmp     w4, #9
    b.hi    .Lpf_finish
    ucvtf   d2, w4
    fmul    d2, d2, d3
    fadd    d0, d0, d2
    movz    x5, #0x999A
    movk    x5, #0x9999, lsl #16
    movk    x5, #0x9999, lsl #32
    movk    x5, #0x3FB9, lsl #48
    fmov    d5, x5
    fmul    d3, d3, d5          // weight *= 0.1
    add     x0, x0, #1
    b       .Lpf_frac_lp
.Lpf_finish:
    cbz     x2, .Lpf_to_f32
    fneg    d0, d0
.Lpf_to_f32:
    fcvt    s0, d0
    ret

// ----------------------------------------------------------------------------
// void write_cstr(int fd, const char *s)
// ----------------------------------------------------------------------------
write_cstr:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     w19, w0             // fd
    mov     x20, x1             // s
    mov     x0, x1
    bl      str_len
    mov     x2, x0              // len (save before x0 is clobbered!)
    mov     w0, w19
    mov     x1, x20
    bl      sys_write_all
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ----------------------------------------------------------------------------
// void write_u64(int fd, uint64 val)
// ----------------------------------------------------------------------------
write_u64:
    stp     x19, x20, [sp, #-48]!
    str     x30, [sp, #16]
    sub     sp, sp, #32
    mov     w19, w0             // fd
    mov     x9, x1              // val
    add     x10, sp, #31        // write backwards
    mov     x11, x10            // end ptr
    mov     x12, #10
    cbnz    x9, .Lwu_lp
    sub     x10, x10, #1
    mov     w13, #'0'
    strb    w13, [x10]
    b       .Lwu_emit
.Lwu_lp:
    udiv    x14, x9, x12
    msub    x15, x14, x12, x9   // remainder
    add     w15, w15, #'0'
    sub     x10, x10, #1
    strb    w15, [x10]
    mov     x9, x14
    cbnz    x9, .Lwu_lp
.Lwu_emit:
    mov     w0, w19
    mov     x1, x10
    sub     x2, x11, x10
    bl      sys_write_all
    add     sp, sp, #32
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// void write_f64_2dp(int fd, double val)
// Formats non-negative double with 2 decimal places (e.g., "123.45").
// ----------------------------------------------------------------------------
write_f64_2dp:
    stp     x19, x20, [sp, #-48]!
    str     x30, [sp, #16]
    sub     sp, sp, #32
    mov     w19, w0             // fd
    mov     x9, #100
    ucvtf   d1, x9              // 100.0
    fmul    d0, d0, d1
    mov     x9, #1
    ucvtf   d2, x9
    mov     x9, #2
    ucvtf   d3, x9
    fdiv    d2, d2, d3          // 0.5
    fadd    d0, d0, d2
    fcvtzs  x9, d0              // scaled integer (val * 100)
    cmp     x9, #0
    b.ge    .Lwf_pos
    mov     x9, xzr
.Lwf_pos:
    mov     x10, #100
    udiv    x11, x9, x10        // int part
    msub    x20, x11, x10, x9   // frac (0..99)
    mov     w0, w19
    mov     x1, x11
    bl      write_u64
    // Write ".XX"
    mov     w9, #'.'
    strb    w9, [sp]
    mov     x10, #10
    udiv    x11, x20, x10       // tens
    msub    x12, x11, x10, x20  // ones
    add     w11, w11, #'0'
    add     w12, w12, #'0'
    strb    w11, [sp, #1]
    strb    w12, [sp, #2]
    mov     w0, w19
    mov     x1, sp
    mov     x2, #3
    bl      sys_write_all
    add     sp, sp, #32
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret
