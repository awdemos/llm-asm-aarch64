// ============================================================================
// threads.S - Zero-libc Linux clone() + futex() thread pool
//
// Native AArch64 GNU-as port of shared/threads.asm (FAST_Q8=1 path).
// Uses ldxr/stxr acquire-release atomics (no LSE dependency), stlr/ldar for
// per-worker completion slots, and raw SYS_futex for idle wakeups.
// ============================================================================
    .include "constants.inc"

    .equ SPIN_LIMIT, 200000

    .text
    .global tp_init
    .global tp_shutdown
    .global tp_matmul_q8_0
    .global tp_gqa_attn

    .extern matmul_q8_0_range
    .extern quantize_x_q8_0
    .extern sys_mmap_anon
    .extern sys_munmap
    .extern sys_futex

// Temporary stub until Task 6 defines the real strong symbol.
    .weak gqa_attn_range
gqa_attn_range:
    ret

// ----------------------------------------------------------------------------
// Atomics.  AArch64 baseline has no LSE, so use exclusive loads/stores with
// full barriers around each RMW operation.
// ----------------------------------------------------------------------------
.macro ATOMIC_FETCH_ADD_W addr, dstreg, oldreg, newreg, statusreg
    dmb     ish
.Lafa\@:
    ldxr    \oldreg, [\addr]
    add     \newreg, \oldreg, #1
    stxr    \statusreg, \newreg, [\addr]
    cbnz    \statusreg, .Lafa\@
    mov     \dstreg, \newreg
    dmb     ish
.endm

.macro ATOMIC_INC_W addr, oldreg, newreg, statusreg
    dmb     ish
.Lainc\@:
    ldxr    \oldreg, [\addr]
    add     \newreg, \oldreg, #1
    stxr    \statusreg, \newreg, [\addr]
    cbnz    \statusreg, .Lainc\@
    dmb     ish
.endm

.macro ATOMIC_DEC_W addr, oldreg, newreg, statusreg
    dmb     ish
.Ladec\@:
    ldxr    \oldreg, [\addr]
    sub     \newreg, \oldreg, #1
    stxr    \statusreg, \newreg, [\addr]
    cbnz    \statusreg, .Ladec\@
    dmb     ish
.endm

.macro FUTEX_WAIT uaddr, valreg
    mov     x0, \uaddr
    mov     w1, #FUTEX_WAIT_PRIVATE
    mov     w2, \valreg
    mov     x3, xzr
    mov     x4, xzr
    mov     x5, xzr
    bl      sys_futex
.endm

.macro FUTEX_WAKE uaddr
    mov     x0, \uaddr
    mov     w1, #FUTEX_WAKE_PRIVATE
    ldr     w2, =FUTEX_WAKE_ALL
    mov     x3, xzr
    mov     x4, xzr
    mov     x5, xzr
    bl      sys_futex
.endm

// ----------------------------------------------------------------------------
// uint64 tp_init(uint64 n_threads)
// x0 = requested total thread count (clamped to [1, MAX_THREADS])
// ----------------------------------------------------------------------------
tp_init:
    sub     sp, sp, #64
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30, [sp, #48]

    cmp     x0, #1
    b.ge    .Lti_chk_max
    mov     x0, #1
.Lti_chk_max:
    cmp     x0, #MAX_THREADS
    b.le    .Lti_store
    mov     x0, #MAX_THREADS
.Lti_store:
    mov     x19, x0                     // total threads
    adrp    x22, tp_gen
    add     x22, x22, :lo12:tp_gen
    adrp    x23, tp_n_threads
    add     x23, x23, :lo12:tp_n_threads
    str     x19, [x23]
    str     wzr, [x22]                  // tp_gen = 0
    str     wzr, [x22, #4]              // tp_stop = 0
    adrp    x23, tp_waiters
    add     x23, x23, :lo12:tp_waiters
    str     wzr, [x23]

    adrp    x23, tp_done_arr
    add     x23, x23, :lo12:tp_done_arr
    mov     x24, #0
.Lti_clr_lp:
    cmp     x24, #MAX_THREADS
    b.ge    .Lti_clr_done
    lsl     x25, x24, #6
    str     wzr, [x23, x25]
    add     x24, x24, #1
    b       .Lti_clr_lp
.Lti_clr_done:

    cmp     x19, #1
    b.le    .Lti_done

    mov     x20, #1                     // worker tid = 1 .. n_threads-1
.Lti_spawn_lp:
    cmp     x20, x19
    b.ge    .Lti_done

    mov     x0, #WORKER_STACK_SIZE
    bl      sys_mmap_anon
    tst     x0, x0
    b.mi    .Lti_spawn_fail
    mov     x21, x0                     // stack base

    add     x2, x21, #WORKER_STACK_SIZE
    sub     x2, x2, #16                 // initial child SP (16B aligned)
    str     x22, [x2]                   // pass tp_gen base pointer
    str     x20, [x2, #8]               // pass worker tid

    ldr     x0, =CLONE_THREAD_FLAGS
    mov     x1, x2
    mov     x2, xzr                     // parent_tidptr
    mov     x3, xzr                     // TLS = 0
    mov     x4, xzr                     // child_tidptr
    mov     x8, #SYS_clone
    svc     #0

    cbz     x0, .Lworker_entry          // child path
    tst     x0, x0
    b.mi    .Lti_spawn_fail

    add     x20, x20, #1
    b       .Lti_spawn_lp

.Lti_spawn_fail:
    adrp    x23, tp_n_threads
    add     x23, x23, :lo12:tp_n_threads
    str     x20, [x23]                  // actual = workers successfully spawned + 1

.Lti_done:
    mov     x0, x19
    ldr     x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #64
    ret

// ----------------------------------------------------------------------------
// Worker entrypoint (runs on its own private mmap stack; never returns)
// x19 = tid, x20 = tp pointer, w21 = my_gen
// ----------------------------------------------------------------------------
.Lworker_entry:
    ldr     x20, [sp]                   // tp pointer
    ldr     x19, [sp, #8]               // tid
    add     sp, sp, #16
    mov     w21, #0

.Lworker_wait:
    ldr     w22, =SPIN_LIMIT
.Lworker_spin:
    adrp    x23, tp_gen
    add     x23, x23, :lo12:tp_gen
    ldar    w25, [x23]                  // acquire generation
    cmp     w25, w21
    b.ne    .Lworker_got_job
    yield
    sub     w22, w22, #1
    cbnz    w22, .Lworker_spin

    adrp    x23, tp_waiters
    add     x23, x23, :lo12:tp_waiters
    ATOMIC_INC_W x23, w24, w26, w27
    adrp    x23, tp_gen
    add     x23, x23, :lo12:tp_gen
    ldar    w25, [x23]
    cmp     w25, w21
    b.ne    .Lworker_unwait

    FUTEX_WAIT x23, w21

.Lworker_unwait:
    adrp    x23, tp_waiters
    add     x23, x23, :lo12:tp_waiters
    ATOMIC_DEC_W x23, w24, w26, w27
    b       .Lworker_wait

.Lworker_got_job:
    adrp    x23, tp_stop
    add     x23, x23, :lo12:tp_stop
    ldar    w26, [x23]
    cbnz    w26, .Lworker_exit
    mov     w21, w25                    // latch new generation

    // Deterministic ceiling-balanced slice [r0, r1) for tid = x19
    adrp    x23, tp_M
    add     x23, x23, :lo12:tp_M
    ldr     x24, [x23]
    adrp    x23, tp_n_threads
    add     x23, x23, :lo12:tp_n_threads
    ldr     x25, [x23]

    mul     x26, x19, x24
    add     x26, x26, x25
    sub     x26, x26, #1
    udiv    x26, x26, x25               // r0

    add     x27, x19, #1
    cmp     x27, x25
    b.eq    .Lworker_last_slice
    mul     x27, x27, x24
    add     x27, x27, x25
    sub     x27, x27, #1
    udiv    x27, x27, x25
    b       .Lworker_run_slice
.Lworker_last_slice:
    mov     x27, x24                    // r1 = M

.Lworker_run_slice:
    cmp     x27, x26
    b.le    .Lworker_job_done

    adrp    x23, tp_W
    add     x23, x23, :lo12:tp_W
    ldr     x0, [x23]
    adrp    x23, tp_x
    add     x23, x23, :lo12:tp_x
    ldr     x1, [x23]
    adrp    x23, tp_out
    add     x23, x23, :lo12:tp_out
    ldr     x2, [x23]
    adrp    x23, tp_K
    add     x23, x23, :lo12:tp_K
    ldr     x3, [x23]

    cbz     x3, .Lworker_attn
    mov     x4, x26
    mov     x5, x27
    bl      matmul_q8_0_range
    b       .Lworker_job_done

.Lworker_attn:
    mov     x3, x26                     // h0
    mov     x4, x27                     // h1
    bl      gqa_attn_range

.Lworker_job_done:
    adrp    x23, tp_done_arr
    add     x23, x23, :lo12:tp_done_arr
    lsl     x24, x19, #6
    add     x23, x23, x24
    stlr    w21, [x23]             // release store to private cache line
    b       .Lworker_wait

.Lworker_exit:
    mov     x0, xzr
    mov     x8, #SYS_exit
    svc     #0
    brk     #0

// ----------------------------------------------------------------------------
// void tp_shutdown(void)
// ----------------------------------------------------------------------------
tp_shutdown:
    sub     sp, sp, #32
    stp     x19, x20, [sp, #0]
    str     x30, [sp, #16]

    adrp    x19, tp_n_threads
    add     x19, x19, :lo12:tp_n_threads
    ldr     x20, [x19]
    cmp     x20, #1
    b.le    .Lts_ret

    adrp    x20, tp_stop
    add     x20, x20, :lo12:tp_stop
    mov     w9, #1
    str     w9, [x20]

    adrp    x19, tp_gen
    add     x19, x19, :lo12:tp_gen
    ATOMIC_INC_W x19, w9, w10, w11
    FUTEX_WAKE x19

.Lts_ret:
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #32
    ret

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(W, x, out, M, K)
// x0=W  x1=x  x2=out  x3=M  x4=K
// ----------------------------------------------------------------------------
tp_matmul_q8_0:
    sub     sp, sp, #48
    stp     x0, x1, [sp, #0]
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    str     x30, [sp, #40]              // bl quantize overwrites LR
    mov     x0, x1                      // quantize x once for all workers
    mov     x1, x4                      // K
    bl      quantize_x_q8_0
    ldp     x0, x1, [sp, #0]
    ldp     x2, x3, [sp, #16]
    ldp     x4, x5, [sp, #32]
    ldr     x30, [sp, #40]
    add     sp, sp, #48

    adrp    x9, tp_n_threads
    add     x9, x9, :lo12:tp_n_threads
    ldr     x9, [x9]
    cmp     x9, #1
    b.le    .Ltm_single

    sub     sp, sp, #112
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]

    mov     x19, x0                     // W
    mov     x20, x1                     // x
    mov     x21, x2                     // out
    mov     x22, x3                     // M
    mov     x23, x4                     // K
    mov     x24, x9                     // n_threads
    b       .Ldispatch_common

.Ltm_single:
    mov     x9, x3                      // save M
    mov     x3, x4                      // K
    mov     x4, xzr                     // r0
    mov     x5, x9                      // r1 = M
    b       matmul_q8_0_range

// ----------------------------------------------------------------------------
// void tp_gqa_attn(layer_kv_base, pos, scale_gqa_packed, n_heads)
// x0=layer_kv_base  x1=pos  x2=scale_gqa_packed  x3=n_heads
// ----------------------------------------------------------------------------
tp_gqa_attn:
    adrp    x9, tp_n_threads
    add     x9, x9, :lo12:tp_n_threads
    ldr     x9, [x9]
    cmp     x9, #1
    b.le    .Ltg_single

    sub     sp, sp, #112
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]

    mov     x19, x0                     // layer_kv_base
    mov     x20, x1                     // pos
    mov     x21, x2                     // scale_gqa_packed
    mov     x22, x3                     // n_heads
    mov     x23, xzr                    // K == 0 signals attention job
    mov     x24, x9                     // n_threads
    b       .Ldispatch_common

.Ltg_single:
    mov     x9, x3                      // save n_heads
    mov     x3, xzr                     // h0
    mov     x4, x9                      // h1 = n_heads
    b       gqa_attn_range

// ----------------------------------------------------------------------------
// Shared multi-thread dispatch.  Expects:
//   x19=W/base  x20=x/pos  x21=out/scale  x22=M/n_heads  x23=K(0 for attn)
//   x24=n_threads, and a 112-byte frame with callee-saved regs/x30 stored.
// ----------------------------------------------------------------------------
.Ldispatch_common:
    adrp    x26, tp_W
    add     x26, x26, :lo12:tp_W
    str     x19, [x26]
    adrp    x26, tp_x
    add     x26, x26, :lo12:tp_x
    str     x20, [x26]
    adrp    x26, tp_out
    add     x26, x26, :lo12:tp_out
    str     x21, [x26]
    adrp    x26, tp_M
    add     x26, x26, :lo12:tp_M
    str     x22, [x26]
    adrp    x26, tp_K
    add     x26, x26, :lo12:tp_K
    str     x23, [x26]

    adrp    x27, tp_gen
    add     x27, x27, :lo12:tp_gen
    ATOMIC_FETCH_ADD_W x27, w25, w9, w10, w11  // w25 = new generation

    adrp    x26, tp_waiters
    add     x26, x26, :lo12:tp_waiters
    ldar    w9, [x26]
    cbz     w9, .Ldispatch_main_slice
    FUTEX_WAKE x27

.Ldispatch_main_slice:
    mov     x26, x22
    add     x26, x26, x24
    sub     x26, x26, #1
    udiv    x26, x26, x24               // r1/h1 for tid 0: ceil(M / N)
    cbz     x26, .Ldispatch_wait

    cbz     x23, .Ldispatch_attn
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x23
    mov     x4, xzr
    mov     x5, x26
    bl      matmul_q8_0_range
    b       .Ldispatch_wait

.Ldispatch_attn:
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, xzr
    mov     x4, x26
    bl      gqa_attn_range

.Ldispatch_wait:
    adrp    x26, tp_done_arr
    add     x26, x26, :lo12:tp_done_arr
    mov     x27, #1
.Ldispatch_wait_tid:
    cmp     x27, x24
    b.ge    .Ldispatch_all_done
    lsl     x28, x27, #6
.Ldispatch_spin_tid:
    add     x9, x26, x28
    ldar    w10, [x9]
    cmp     w10, w25
    b.eq    .Ldispatch_next_tid
    yield
    b       .Ldispatch_spin_tid
.Ldispatch_next_tid:
    add     x27, x27, #1
    b       .Ldispatch_wait_tid

.Ldispatch_all_done:
    dmb     ishld
    ldr     x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #112
    ret

// ----------------------------------------------------------------------------
// Globals
// ----------------------------------------------------------------------------
    .bss
    .balign 64
    .global tp_gen
tp_gen:         .skip 4
    .global tp_stop
tp_stop:        .skip 4
tp_n_threads:   .skip 8
tp_W:           .skip 8
tp_x:           .skip 8
tp_out:         .skip 8
tp_M:           .skip 8
tp_K:           .skip 8

    .balign 64
    .global tp_waiters
tp_waiters:     .skip 4
    .skip 60

    .balign 64
    .global tp_done_arr
tp_done_arr:    .skip MAX_THREADS * 64
