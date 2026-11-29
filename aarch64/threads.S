// ============================================================================
// threads.S — Zero-libc Linux clone() + futex() thread pool for matmul_q8_0
// AArch64 port of shared/threads.asm.
//
// Memory-ordering mapping (x86 TSO -> ARM weak ordering):
//   lock xadd/inc/dec      -> ldaddal (acquire-release RMW, LSE)
//   plain done-flag store  -> stlr (release)
//   done-flag / gen reads  -> ldar (acquire)
//   pause                  -> yield
//   lfence                 -> dmb ish
// ============================================================================

.include "constants.inc"

.equ SPIN_LIMIT, 200000

// Atomically add \delta to [\addr] (acquire-release, == x86 lock xadd);
// \old receives the value before the add. Clobbers w13, w14.
.macro ATOMIC_ADD addr, delta, old
1:  ldaxr   \old, [\addr]
    add     w13, \old, \delta
    stlxr   w14, w13, [\addr]
    cbnz    w14, 1b
.endm

.extern sys_mmap_anon
.extern matmul_q8_0_range
.extern quantize_x_q8_0

.section .text

.global tp_init
.global tp_shutdown
.global tp_matmul_q8_0
.global tp_gqa_attn

// Temporary weak stub so this module links before transformer.S exists;
// the strong definition in transformer.S overrides it at final link time.
.weak gqa_attn_range
gqa_attn_range:
    ret

// ----------------------------------------------------------------------------
// void tp_init(uint64 n_threads)   (clamped to [1, MAX_THREADS])
// ----------------------------------------------------------------------------
tp_init:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]

    cmp     x0, #1
    b.ge    .Lti_chk_max
    mov     x0, #1
.Lti_chk_max:
    cmp     x0, #MAX_THREADS
    b.le    .Lti_store_n
    mov     x0, #MAX_THREADS
.Lti_store_n:
    adr     x9, tp_n_threads
    str     x0, [x9]
    adr     x9, tp_gen
    str     wzr, [x9]
    adr     x9, tp_stop
    str     wzr, [x9]
    adr     x9, tp_waiters
    str     wzr, [x9]

    // Clear per-worker completion slots
    adr     x9, tp_done_arr
    mov     x10, xzr
.Lti_clr_lp:
    cmp     x10, #MAX_THREADS
    b.hs    .Lti_clr_done
    add     x11, x9, x10, lsl #6
    str     wzr, [x11]
    add     x10, x10, #1
    b       .Lti_clr_lp
.Lti_clr_done:

    cmp     x0, #1
    b.le    .Lti_done

    mov     x20, x0                 // total threads
    mov     x19, #1                 // worker tid = 1 .. n_threads-1
.Lti_spawn_lp:
    cmp     x19, x20
    b.hs    .Lti_done

    mov     x0, #WORKER_STACK_SIZE
    bl      sys_mmap_anon
    tst     x0, x0
    b.mi    .Lti_spawn_fail

    mov     x1, #WORKER_STACK_SIZE - 16
    add     x1, x0, x1
    str     x19, [x1]               // pass tid on worker's own stack

    movz    x0, #0x0F00
    movk    x0, #0x0001, lsl #16    // CLONE_THREAD_FLAGS
    mov     x2, xzr                 // parent_tid = NULL
    mov     x3, xzr                 // tls = 0
    mov     x4, xzr                 // child_tid = NULL
    mov     x8, #SYS_clone
    svc     #0

    cbz     x0, .Lworker_entry
    tst     x0, x0
    b.mi    .Lti_spawn_fail

    add     x19, x19, #1
    b       .Lti_spawn_lp

.Lti_spawn_fail:
    adr     x9, tp_n_threads
    str     x19, [x9]
.Lti_done:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ----------------------------------------------------------------------------
// Worker thread entrypoint (runs on its own private mmap stack!)
// ----------------------------------------------------------------------------
.Lworker_entry:
    ldr     x19, [sp]               // tid (1 .. n_threads-1)
    mov     x9, sp
    and     x9, x9, #-16
    mov     sp, x9
    mov     x20, xzr                // my_gen = 0
    adr     x21, tp_gen
    adr     x22, tp_done_arr
    adr     x23, tp_stop

.Lworker_wait:
    movz    w9, #0x0D40
    movk    w9, #0x0003, lsl #16    // SPIN_LIMIT
.Lspin_lp:
    ldar    w10, [x21]              // tp_gen (acquire)
    cmp     w10, w20
    b.ne    .Lgot_job
    yield
    subs    w9, w9, #1
    b.ne    .Lspin_lp

    adr     x11, tp_waiters
    mov     w12, #1
    ATOMIC_ADD x11, w12, w13        // lock inc tp_waiters
    ldar    w10, [x21]
    cmp     w10, w20
    b.ne    .Lunwait

    mov     x0, x21                 // &tp_gen
    mov     x1, #FUTEX_WAIT_PRIVATE
    mov     w2, w20
    mov     x3, xzr
    mov     x4, xzr
    mov     x5, xzr
    mov     x8, #SYS_futex
    svc     #0

.Lunwait:
    adr     x11, tp_waiters
    mov     w12, #-1
    ATOMIC_ADD x11, w12, w13        // lock dec tp_waiters
    b       .Lworker_wait

.Lgot_job:
    ldar    w11, [x23]              // tp_stop
    cbnz    w11, .Lworker_exit
    mov     w20, w10                // latch new generation

    // Deterministic balanced row/head slice [r0, r1) for tid = x19:
    // r0 = (tid*M + N - 1) / N, r1 = ((tid+1)*M + N - 1) / N
    adr     x9, tp_M
    ldr     x9, [x9]                // M
    adr     x11, tp_n_threads
    ldr     x11, [x11]              // N
    sub     x12, x11, #1            // N - 1
    mul     x13, x9, x19
    add     x13, x13, x12
    udiv    x14, x13, x11           // r0
    add     x13, x19, #1
    cmp     x13, x11
    b.eq    .Llast_slice
    mul     x13, x13, x9
    add     x13, x13, x12
    udiv    x15, x13, x11           // r1
    b       .Lrun_slice
.Llast_slice:
    mov     x15, x9                 // r1 = M
.Lrun_slice:
    cmp     x15, x14
    b.le    .Ljob_done

    adr     x9, tp_W
    ldr     x0, [x9]
    adr     x9, tp_x
    ldr     x1, [x9]
    adr     x9, tp_out
    ldr     x2, [x9]
    adr     x9, tp_K
    ldr     x3, [x9]
    cbz     x3, .Lrun_attn          // K == 0 -> attention job
    mov     x4, x14                 // r0
    mov     x5, x15                 // r1
    bl      matmul_q8_0_range
    b       .Ljob_done
.Lrun_attn:
    mov     x3, x14                 // h0
    mov     x4, x15                 // h1
    bl      gqa_attn_range

.Ljob_done:
    // Release store to worker's private 64B cache line
    add     x11, x22, x19, lsl #6
    stlr    w20, [x11]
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
    adr     x9, tp_n_threads
    ldr     x9, [x9]
    cmp     x9, #1
    b.le    .Lts_ret
    adr     x9, tp_stop
    mov     w10, #1
    stlr    w10, [x9]
    adr     x9, tp_gen
    mov     w10, #1
    ATOMIC_ADD x9, w10, w11         // lock inc tp_gen
    mov     x0, x9
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     x2, #FUTEX_WAKE_ALL
    mov     x3, xzr
    mov     x4, xzr
    mov     x5, xzr
    mov     x8, #SYS_futex
    svc     #0
.Lts_ret:
    ret

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(x0=W, x1=x, x2=out, x3=M, x4=K)
// ----------------------------------------------------------------------------
tp_matmul_q8_0:
    // Quantize input vector x[0..K-1] to Q8_0 ONCE for all worker threads
    stp     x0, x1, [sp, #-64]!
    stp     x2, x3, [sp, #16]
    stp     x4, x30, [sp, #32]      // save x30 BEFORE the call
    mov     x0, x1                  // x
    mov     x1, x4                  // K
    bl      quantize_x_q8_0
    ldp     x2, x3, [sp, #16]
    ldp     x4, x30, [sp, #32]
    ldp     x0, x1, [sp], #64

    adr     x9, tp_n_threads
    ldr     x9, [x9]
    cmp     x9, #1
    b.le    .Ltm_single

    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x9                 // n_threads

    adr     x9, tp_W
    str     x0, [x9]
    adr     x9, tp_x
    str     x1, [x9]
    adr     x9, tp_out
    str     x2, [x9]
    adr     x9, tp_M
    str     x3, [x9]
    adr     x9, tp_K
    str     x4, [x9]

    // Release barrier: atomically increment generation, capture new gen
    adr     x9, tp_gen
    mov     w11, #1
    ATOMIC_ADD x9, w11, w20         // w20 = old gen
    add     w20, w20, #1            // w20 = new gen

    adr     x9, tp_waiters
    ldar    w10, [x9]
    cbz     w10, .Ltm_run_main
    adr     x0, tp_gen
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     x2, #FUTEX_WAKE_ALL
    mov     x3, xzr
    mov     x4, xzr
    mov     x5, xzr
    mov     x8, #SYS_futex
    svc     #0

.Ltm_run_main:
    adr     x9, tp_M
    ldr     x9, [x9]
    add     x9, x9, x19
    sub     x9, x9, #1
    udiv    x9, x9, x19             // r1 for tid = 0: ceil(M / N)
    cbz     x9, .Ltm_wait_workers

    adr     x10, tp_W
    ldr     x0, [x10]
    adr     x10, tp_x
    ldr     x1, [x10]
    adr     x10, tp_out
    ldr     x2, [x10]
    adr     x10, tp_K
    ldr     x3, [x10]
    cbz     x3, .Ltm_main_attn
    mov     x4, xzr                 // r0 = 0
    mov     x5, x9                  // r1
    bl      matmul_q8_0_range
    b       .Ltm_wait_workers
.Ltm_main_attn:
    mov     x3, xzr                 // h0 = 0
    mov     x4, x9                  // h1
    bl      gqa_attn_range

.Ltm_wait_workers:
    // Wait for each worker tid = 1 .. n_threads-1 to store new_gen
    adr     x9, tp_done_arr
    mov     x10, #1
.Ltm_wait_tid:
    cmp     x10, x19
    b.hs    .Ltm_all_done
.Ltm_spin_tid:
    add     x11, x9, x10, lsl #6
    ldar    w11, [x11]
    cmp     w11, w20
    b.eq    .Ltm_next_tid
    yield
    b       .Ltm_spin_tid
.Ltm_next_tid:
    add     x10, x10, #1
    b       .Ltm_wait_tid

.Ltm_all_done:
    dmb     ish                     // lfence
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

.Ltm_single:
    mov     x5, x3                  // r1 = M
    mov     x3, x4                  // K
    mov     x4, xzr                 // r0 = 0
    b       matmul_q8_0_range

// ----------------------------------------------------------------------------
// void tp_gqa_attn(x0=layer_kv_base, x1=pos, x2=scale_gqa_packed, x3=n_heads)
// Dispatches GQA attention across the thread pool (tp_K = 0 signals attn job).
// ----------------------------------------------------------------------------
tp_gqa_attn:
    adr     x9, tp_n_threads
    ldr     x9, [x9]
    cmp     x9, #1
    b.le    .Ltga_single

    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x9                 // n_threads

    adr     x9, tp_W
    str     x0, [x9]                // layer_kv_base
    adr     x9, tp_x
    str     x1, [x9]                // pos
    adr     x9, tp_out
    str     x2, [x9]                // scale_gqa_packed
    adr     x9, tp_M
    str     x3, [x9]                // n_heads
    adr     x9, tp_K
    str     xzr, [x9]               // K == 0 -> gqa_attn_range job

    adr     x9, tp_gen
    mov     w11, #1
    ATOMIC_ADD x9, w11, w20
    add     w20, w20, #1

    adr     x9, tp_waiters
    ldar    w10, [x9]
    cbz     w10, .Ltm_run_main
    adr     x0, tp_gen
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     x2, #FUTEX_WAKE_ALL
    mov     x3, xzr
    mov     x4, xzr
    mov     x5, xzr
    mov     x8, #SYS_futex
    svc     #0
    b       .Ltm_run_main

.Ltga_single:
    mov     x4, x3                  // h1 = n_heads
    mov     x3, xzr                 // h0 = 0
    b       gqa_attn_range

// ============================================================================
.section .bss
.balign 64
tp_gen:       .skip 4
tp_stop:      .skip 4
tp_n_threads: .skip 8
tp_W:         .skip 8
tp_x:         .skip 8
tp_out:       .skip 8
tp_M:         .skip 8
tp_K:         .skip 8

.balign 64
tp_waiters:   .skip 4
              .skip 60

.balign 64
// 64-byte isolated completion slot per worker (MAX_THREADS * 64 = 4096 bytes)
tp_done_arr:  .skip MAX_THREADS * 64
