// ============================================================================
// runtime.S — Bare-metal runtime: bump allocator + console syscall shims +
// formatting helpers. Provides the same symbol interface as aarch64/syscalls.S
// so the shared Phase 1 modules link unmodified.
// ============================================================================

.include "constants.inc"
.include "os_constants.inc"

.extern console_write
.extern timer_ns
.extern g_initrd_end
.extern g_ram_end

.section .text

.global mem_init
.global sys_mmap_anon
.global sys_munmap
.global sys_write_all
.global sys_clock_ns
.global str_len
.global str_eq
.global parse_u64
.global parse_f32
.global write_cstr
.global write_u64
.global write_f64_2dp

// ----------------------------------------------------------------------------
// void mem_init(void)
// Bump allocator. Normal range: [align_2MB(g_initrd_end), g_ram_end).
// QEMU's -initrd placement varies by version (older QEMU: TOP of RAM, which
// collapses that range to ~0; QEMU 11: directly after the kernel). When the
// normal range is smaller than 64 MiB and an initrd is present, fall back to
// the free region below it: [align_2MB(_kernel_end), g_initrd_start).
// ----------------------------------------------------------------------------
mem_init:
    adr     x9, g_initrd_end
    ldr     x9, [x9]
    // align up to 2 MiB
    movz    x10, #0xFFFF
    movk    x10, #0x001F, lsl #16       // 0x1FFFFF
    add     x9, x9, x10
    bic     x9, x9, x10                 // x9 = align2MB(initrd_end)
    adr     x11, g_ram_end
    ldr     x11, [x11]                  // x11 = ram_end
    sub     x12, x11, x9                // normal range size
    movz    x13, #0x400, lsl #16        // 64 MiB
    cmp     x12, x13
    b.hi    .Lmi_store                  // normal range is healthy
    adr     x14, g_initrd_start
    ldr     x14, [x14]
    cbz     x14, .Lmi_store             // no initrd: keep legacy range
    adrp    x15, _kernel_end
    add     x15, x15, :lo12:_kernel_end
    add     x15, x15, x10
    bic     x15, x15, x10               // x15 = align2MB(kernel_end)
    cmp     x14, x15
    b.ls    .Lmi_store                  // degenerate: keep legacy range
    mov     x9, x15                     // base = align2MB(kernel_end)
    mov     x11, x14                    // end  = initrd_start
.Lmi_store:
    adr     x10, g_heap_cur
    str     x9, [x10]
    adr     x10, g_heap_base
    str     x9, [x10]
    adr     x10, g_heap_end
    str     x11, [x10]
    ret

// ----------------------------------------------------------------------------
// void *sys_mmap_anon(uint64 size) -> x0 = addr or -1 (bump allocate, 64B align)
// ----------------------------------------------------------------------------
sys_mmap_anon:
    add     x0, x0, #63
    and     x0, x0, #-64
    adr     x9, g_heap_cur
    ldr     x10, [x9]
    add     x11, x10, x0
    adr     x12, g_heap_end
    ldr     x12, [x12]
    cmp     x11, x12
    b.hi    .Lmm_fail
    str     x11, [x9]
    // zero the allocation (mmap semantics)
    mov     x9, x10
.Lmm_zero:
    cmp     x9, x11
    b.hs    .Lmm_done
    str     xzr, [x9], #8
    b       .Lmm_zero
.Lmm_done:
    mov     x0, x10
    ret
.Lmm_fail:
    mov     x0, #-1
    ret

// ----------------------------------------------------------------------------
// int64 sys_munmap(void *addr, uint64 size) -> 0 (no-op on bare metal)
// ----------------------------------------------------------------------------
sys_munmap:
    mov     x0, xzr
    ret

// ----------------------------------------------------------------------------
// int64 sys_write_all(int fd, const void *buf, uint64 len)
// fd 1/2 both go to the serial console. Returns 0.
// ----------------------------------------------------------------------------
sys_write_all:
    mov     x0, x1
    mov     x1, x2
    b       console_write

// ----------------------------------------------------------------------------
// uint64 sys_clock_ns(void)
// ----------------------------------------------------------------------------
sys_clock_ns:
    b       timer_ns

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
// ----------------------------------------------------------------------------
parse_u64:
    mov     x1, xzr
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
// ----------------------------------------------------------------------------
parse_f32:
    fmov    d0, xzr
    mov     x4, #10
    ucvtf   d1, x4                      // 10.0
    mov     x2, xzr                     // sign flag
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
    fmov    d3, x4                      // weight = 0.1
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
    fmul    d3, d3, d5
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
    mov     w19, w0
    mov     x20, x1
    mov     x0, x1
    bl      str_len
    mov     x2, x0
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
    mov     w19, w0
    mov     x9, x1
    add     x10, sp, #31
    mov     x11, x10
    mov     x12, #10
    cbnz    x9, .Lwu_lp
    sub     x10, x10, #1
    mov     w13, #'0'
    strb    w13, [x10]
    b       .Lwu_emit
.Lwu_lp:
    udiv    x14, x9, x12
    msub    x15, x14, x12, x9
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
// ----------------------------------------------------------------------------
write_f64_2dp:
    stp     x19, x20, [sp, #-48]!
    str     x30, [sp, #16]
    sub     sp, sp, #32
    mov     w19, w0
    mov     x9, #100
    ucvtf   d1, x9                      // 100.0
    fmul    d0, d0, d1
    mov     x9, #1
    ucvtf   d2, x9
    mov     x9, #2
    ucvtf   d3, x9
    fdiv    d2, d2, d3                  // 0.5
    fadd    d0, d0, d2
    fcvtzs  x9, d0
    cmp     x9, #0
    b.ge    .Lwf_pos
    mov     x9, xzr
.Lwf_pos:
    mov     x10, #100
    udiv    x11, x9, x10
    msub    x20, x11, x10, x9
    mov     w0, w19
    mov     x1, x11
    bl      write_u64
    mov     w9, #'.'
    strb    w9, [sp]
    mov     x10, #10
    udiv    x11, x20, x10
    msub    x12, x11, x10, x20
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

// ============================================================================
.section .bss
.balign 8
.global g_heap_base, g_heap_cur, g_heap_end
g_heap_base:    .skip 8
g_heap_cur:     .skip 8
g_heap_end:     .skip 8
