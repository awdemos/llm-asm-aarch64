// ============================================================================
// sgemm.S — Zero-libc Generic Thread Pool + NEON FP32 SGEMM (AArch64)
// Port of 03-minigpt-train/sgemm.asm. Bit-exact with the x86-64 build:
// every C[i,j] is accumulated with sequential fused FMA over k, so any
// tiling reproduces the x86 per-element results exactly.
//
// Exports:
//   tp_init(x0=n_threads) / tp_shutdown / tp_get_threads
//   tp_run(x0=fn, x1=arg)   fn(tid, n_threads, arg)
//   tp_transpose_f32(x0=src, x1=dst, x2=rows, x3=cols)
//   tp_sgemm(x0=A, x1=B, x2=C, x3=M, x4=N, x5=K, [sp+8]=flags)
//   tp_sgemm_nt(x0=A, x1=B, x2=C, x3=M, x4=N, x5=K, [sp+8]=beta, [sp+16]=scratch)
// ============================================================================

.include "train_constants.inc"

.equ SPIN_LIMIT, 200000

.extern sys_mmap_anon

// SGEMM job descriptor offsets
.equ SJ_A,       0
.equ SJ_B,       8
.equ SJ_C,       16
.equ SJ_M,       24
.equ SJ_N,       32
.equ SJ_K,       40
.equ SJ_FLAGS,   48
.equ SJ_M_TILES, 56
.equ SJ_N_TILES, 64

// Atomically add \delta to [\addr] (acquire-release); \old = previous value.
.macro ATOMIC_ADD addr, delta, old
1:  ldaxr   \old, [\addr]
    add     w13, \old, \delta
    stlxr   w14, w13, [\addr]
    cbnz    w14, 1b
.endm

.section .text

.global tp_init
.global tp_shutdown
.global tp_get_threads
.global tp_run
.global tp_transpose_f32
.global tp_sgemm
.global tp_sgemm_nt

// ----------------------------------------------------------------------------
// void tp_init(x0 = n_threads)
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
    adr     x9, tp_done_arr
    mov     x10, xzr
.Lti_clr:
    cmp     x10, #MAX_THREADS
    b.hs    .Lti_clr_done
    add     x11, x9, x10, lsl #6
    str     wzr, [x11]
    add     x10, x10, #1
    b       .Lti_clr
.Lti_clr_done:
    cmp     x0, #1
    b.le    .Lti_done
    mov     x20, x0
    mov     x19, #1
.Lti_spawn:
    cmp     x19, x20
    b.hs    .Lti_done
    mov     x0, #WORKER_STACK_SIZE
    bl      sys_mmap_anon
    tst     x0, x0
    b.mi    .Lti_spawn_fail
    mov     x1, #WORKER_STACK_SIZE - 16
    add     x1, x0, x1
    str     x19, [x1]
    movz    x0, #0x0F00
    movk    x0, #0x0001, lsl #16        // CLONE_THREAD_FLAGS
    mov     x2, xzr
    mov     x3, xzr
    mov     x4, xzr
    mov     x8, #SYS_clone
    svc     #0
    cbz     x0, .Lworker_entry
    tst     x0, x0
    b.mi    .Lti_spawn_fail
    add     x19, x19, #1
    b       .Lti_spawn
.Lti_spawn_fail:
    adr     x9, tp_n_threads
    str     x19, [x9]
.Lti_done:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

.Lworker_entry:
    ldr     x19, [sp]                   // tid
    mov     x9, sp
    and     x9, x9, #-16
    mov     sp, x9
    mov     x20, xzr                    // my_gen
    adr     x21, tp_gen
    adr     x22, tp_done_arr
    adr     x23, tp_stop
.Lworker_wait:
    movz    w9, #0x0D40
    movk    w9, #0x0003, lsl #16        // SPIN_LIMIT
.Lspin_lp:
    ldar    w10, [x21]
    cmp     w10, w20
    b.ne    .Lgot_job
    yield
    subs    w9, w9, #1
    b.ne    .Lspin_lp
    adr     x11, tp_waiters
    mov     w12, #1
    ATOMIC_ADD x11, w12, w13
    ldar    w10, [x21]
    cmp     w10, w20
    b.ne    .Lunwait
    mov     x0, x21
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
    ATOMIC_ADD x11, w12, w13
    b       .Lworker_wait
.Lgot_job:
    ldar    w11, [x23]
    cbnz    w11, .Lworker_exit
    mov     w20, w10                    // latch new gen
    // call tp_fn(tid, n_threads, tp_arg)
    mov     x0, x19
    adr     x9, tp_n_threads
    ldr     x1, [x9]
    adr     x9, tp_arg
    ldr     x2, [x9]
    adr     x9, tp_fn
    ldr     x9, [x9]
    blr     x9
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
    ATOMIC_ADD x9, w10, w11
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
// uint64 tp_get_threads(void)
// ----------------------------------------------------------------------------
tp_get_threads:
    adr     x9, tp_n_threads
    ldr     x0, [x9]
    cbnz    x0, .Lgt_ok
    mov     x0, #1
.Lgt_ok:
    ret

// ----------------------------------------------------------------------------
// void tp_run(x0 = fn, x1 = arg)   fn(tid, n_threads, arg)
// ----------------------------------------------------------------------------
tp_run:
    adr     x9, tp_n_threads
    ldr     x9, [x9]
    cmp     x9, #1
    b.le    .Ltr_single
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x9                     // n_threads
    adr     x9, tp_fn
    str     x0, [x9]
    adr     x9, tp_arg
    str     x1, [x9]
    adr     x9, tp_gen
    mov     w11, #1
    ATOMIC_ADD x9, w11, w20
    add     w20, w20, #1                // new gen
    adr     x9, tp_waiters
    ldar    w10, [x9]
    cbz     w10, .Ltr_run_main
    adr     x0, tp_gen
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     x2, #FUTEX_WAKE_ALL
    mov     x3, xzr
    mov     x4, xzr
    mov     x5, xzr
    mov     x8, #SYS_futex
    svc     #0
.Ltr_run_main:
    mov     x0, xzr                     // tid = 0
    mov     x1, x19                     // n_threads
    adr     x9, tp_arg
    ldr     x2, [x9]
    adr     x9, tp_fn
    ldr     x9, [x9]
    blr     x9
    adr     x9, tp_done_arr
    mov     x10, #1
.Ltr_wait_tid:
    cmp     x10, x19
    b.hs    .Ltr_done
.Ltr_spin_tid:
    add     x11, x9, x10, lsl #6
    ldar    w11, [x11]
    cmp     w11, w20
    b.eq    .Ltr_next_tid
    yield
    b       .Ltr_spin_tid
.Ltr_next_tid:
    add     x10, x10, #1
    b       .Ltr_wait_tid
.Ltr_done:
    dmb     ish
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret
.Ltr_single:
    mov     x9, x0                      // fn
    mov     x2, x1                      // arg
    mov     x1, #1                      // n_threads = 1
    mov     x0, xzr                     // tid = 0
    br      x9

// ----------------------------------------------------------------------------
// void tp_transpose_f32(x0=src, x1=dst, x2=rows, x3=cols)
// ----------------------------------------------------------------------------
tp_transpose_f32:
    sub     sp, sp, #48
    stp     x0, x1, [sp]
    stp     x2, x3, [sp, #16]
    str     x30, [sp, #32]
    adr     x0, transpose_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #32]
    add     sp, sp, #48
    ret

transpose_worker:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    ldp     x8, x9, [x2]                // src, dst
    ldp     x10, x11, [x2, #16]         // rows, cols
    // r0 = (rows * tid) / n_threads, r1 = (rows * (tid+1)) / n_threads
    mul     x12, x10, x0
    udiv    x12, x12, x1                // r = r0
    add     x13, x0, #1
    mul     x13, x13, x10
    udiv    x13, x13, x1                // r1
    lsl     x14, x10, #2                // dst_row_bytes = rows * 4
    lsl     x15, x11, #2                // src_row_bytes = cols * 4
.Ltw_r_lp:
    cmp     x12, x13
    b.hs    .Ltw_done
    mul     x16, x12, x15
    add     x16, x8, x16                // &src[r, 0]
    add     x17, x9, x12, lsl #2        // &dst[0, r]
    mov     x18, xzr                    // c = 0
.Ltw_c_lp:
    cmp     x18, x11
    b.hs    .Ltw_r_next
    ldr     w19, [x16, x18, lsl #2]
    str     w19, [x17]
    add     x17, x17, x14
    add     x18, x18, #1
    b       .Ltw_c_lp
.Ltw_r_next:
    add     x12, x12, #1
    b       .Ltw_r_lp
.Ltw_done:
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// void tp_sgemm(x0=A, x1=B, x2=C, x3=M, x4=N, x5=K, [sp+8]=flags)
// ----------------------------------------------------------------------------
tp_sgemm:
    ldr     x10, [sp, #0]               // flags (7th arg; AArch64: no retaddr on stack)
    sub     sp, sp, #96
    str     x30, [sp, #80]              // save x30 (job uses 0..71)
    stp     x0, x1, [sp, #SJ_A]
    stp     x2, x3, [sp, #SJ_C]
    stp     x4, x5, [sp, #SJ_N]
    str     x10, [sp, #SJ_FLAGS]
    // m_tiles = (M + 3) / 4   (4-row NEON tiles)
    add     x11, x3, #3
    lsr     x11, x11, #2
    str     x11, [sp, #SJ_M_TILES]
    // n_tiles = (N + 15) >> 4
    add     x11, x4, #15
    lsr     x11, x11, #4
    str     x11, [sp, #SJ_N_TILES]
    adr     x0, sgemm_worker
    mov     x1, sp
    bl      tp_run
    ldr     x30, [sp, #80]
    add     sp, sp, #96
    ret

// ----------------------------------------------------------------------------
// void tp_sgemm_nt(x0=A, x1=B, x2=C, x3=M, x4=N, x5=K, [sp+8]=beta, [sp+16]=scratch)
// C[M,N] = beta*C + A[M,K] @ B[N,K]^T
// ----------------------------------------------------------------------------
tp_sgemm_nt:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    // after 64-byte frame: beta at [sp+64], scratch at [sp+72]
    ldr     x25, [sp, #64]              // beta_flag
    ldr     x24, [sp, #72]              // scratch_bt
    mov     x19, x0                     // A
    mov     x20, x2                     // C
    mov     x21, x3                     // M
    mov     x22, x4                     // N
    mov     x23, x5                     // K
    // transpose B[N,K] -> scratch[K,N]
    mov     x0, x1                      // src = B
    mov     x1, x24                     // dst = scratch
    mov     x2, x22                     // rows = N
    mov     x3, x23                     // cols = K
    bl      tp_transpose_f32
    // tp_sgemm(A, scratch, C, M, N, K, beta)
    mov     x0, x19
    mov     x1, x24
    mov     x2, x20
    mov     x3, x21
    mov     x4, x22
    mov     x5, x23
    str     x25, [sp, #-16]!            // 7th arg on stack
    bl      tp_sgemm
    add     sp, sp, #16
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void sgemm_worker(x0=tid, x1=n_threads, x2=job)
// 4x16 NEON micro-kernel (16 accumulators), sequential-FMA over k per element.
// Locals: [sp+0]=job [sp+8]=a_row_stride [sp+16]=a_k_stride [sp+24]=b_row_stride
//         [sp+32]=n_tiles [sp+40]=tiles_left [sp+48]=cur_it [sp+56]=cur_jt
//         [sp+64]=M [sp+72]=N [sp+80]=K [sp+88]=flags
// ----------------------------------------------------------------------------
sgemm_worker:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    sub     sp, sp, #96
    str     x2, [sp, #0]                // job
    ldr     x8,  [x2, #SJ_M]
    ldr     x9,  [x2, #SJ_N]
    ldr     x10, [x2, #SJ_K]
    ldr     x11, [x2, #SJ_FLAGS]
    stp     x8, x9, [sp, #64]
    stp     x10, x11, [sp, #80]

    // strides for A (NN vs TN) and B
    tst     x11, #SGEMM_TRANS_A
    b.ne    .Lsw_stride_tn
    lsl     x12, x10, #2                // NN: a_row_stride = K*4
    str     x12, [sp, #8]
    mov     x12, #4
    str     x12, [sp, #16]              // a_k_stride = 4
    b       .Lsw_stride_b
.Lsw_stride_tn:
    mov     x12, #4
    str     x12, [sp, #8]               // TN: a_row_stride = 4
    lsl     x12, x8, #2
    str     x12, [sp, #16]              // a_k_stride = M*4
.Lsw_stride_b:
    lsl     x12, x9, #2
    str     x12, [sp, #24]              // b_row_stride = N*4

    ldr     x12, [x2, #SJ_N_TILES]
    str     x12, [sp, #32]
    ldr     x13, [x2, #SJ_M_TILES]
    mul     x13, x13, x12               // total_tiles
    mul     x14, x13, x0
    udiv    x14, x14, x1                // t0
    add     x15, x0, #1
    mul     x15, x15, x13
    udiv    x15, x15, x1                // t1
    subs    x15, x15, x14               // tiles_left
    b.le    .Lsw_exit
    str     x15, [sp, #40]
    udiv    x16, x14, x12
    msub    x17, x16, x12, x14
    str     x16, [sp, #48]              // cur_it
    str     x17, [sp, #56]              // cur_jt

.Lsw_tile_lp:
    ldr     x9, [sp, #48]
    // i = it * 4 (4-row tiles for NEON)
    lsl     x9, x9, #2
    ldr     x10, [sp, #56]
    lsl     x10, x10, #4                // j = jt * 16

    // full 4x16 tile? (i + 4 <= M) && (j + 16 <= N)
    add     x11, x9, #4
    ldr     x12, [sp, #64]
    cmp     x11, x12
    b.hi    .Lsw_edge
    add     x11, x10, #16
    ldr     x12, [sp, #72]
    cmp     x11, x12
    b.hi    .Lsw_edge

    // ========================================================================
    // FAST 4x16 NEON MICRO-KERNEL
    // ========================================================================
    ldr     x19, [sp, #0]               // job
    // c_ptr = C + (i * N + j) * 4
    ldr     x11, [sp, #72]
    mul     x11, x9, x11
    add     x11, x11, x10
    lsl     x11, x11, #2
    ldr     x12, [x19, #SJ_C]
    add     x24, x12, x11               // x24 = c_ptr
    ldr     x23, [sp, #24]              // b_row_stride = c_row_stride

    // init 16 accumulators (v0-v15): zero or load C
    ldr     x12, [sp, #88]
    tst     x12, #SGEMM_BETA_ONE
    b.ne    .Lsw_load_c
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
    movi    v8.4s, #0
    movi    v9.4s, #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0
    b       .Lsw_prep_k
.Lsw_load_c:
    mov     x11, x24
    ldr     q0,  [x11]
    ldr     q1,  [x11, #16]
    ldr     q2,  [x11, #32]
    ldr     q3,  [x11, #48]
    add     x11, x11, x23
    ldr     q4,  [x11]
    ldr     q5,  [x11, #16]
    ldr     q6,  [x11, #32]
    ldr     q7,  [x11, #48]
    add     x11, x11, x23
    ldr     q8,  [x11]
    ldr     q9,  [x11, #16]
    ldr     q10, [x11, #32]
    ldr     q11, [x11, #48]
    add     x11, x11, x23
    ldr     q12, [x11]
    ldr     q13, [x11, #16]
    ldr     q14, [x11, #32]
    ldr     q15, [x11, #48]
.Lsw_prep_k:
    // a0 = A + i * a_row_stride; rows at +0,+1,+2,+3 * a_row_stride
    ldr     x11, [sp, #8]               // a_row_stride
    mul     x20, x9, x11
    ldr     x12, [x19, #SJ_A]
    add     x20, x12, x20               // x20 = a0
    ldr     x21, [sp, #16]              // a_k_stride
    add     x22, x20, x11               // a1 = a0 + a_row_stride
    add     x23, x22, x11               // a2 = a1 + a_row_stride
    add     x24, x23, x11               // a3 = a2 + a_row_stride
    ldr     x25, [x19, #SJ_B]
    add     x25, x25, x10, lsl #2       // b = B + j*4
    ldr     x26, [sp, #24]              // b_row_stride
    ldr     x27, [sp, #80]              // K
    cbz     x27, .Lsw_store_c
.Lsw_k_lp:
    ldr     q16, [x25]                  // B[k, j..j+3]
    ldr     q17, [x25, #16]
    ldr     q18, [x25, #32]
    ldr     q19, [x25, #48]
    ldr     s20, [x20]                  // A[i+0, k]
    dup     v20.4s, v20.s[0]
    fmla    v0.4s, v20.4s, v16.4s
    fmla    v1.4s, v20.4s, v17.4s
    fmla    v2.4s, v20.4s, v18.4s
    fmla    v3.4s, v20.4s, v19.4s
    ldr     s21, [x22]                  // A[i+1, k]
    dup     v21.4s, v21.s[0]
    fmla    v4.4s, v21.4s, v16.4s
    fmla    v5.4s, v21.4s, v17.4s
    fmla    v6.4s, v21.4s, v18.4s
    fmla    v7.4s, v21.4s, v19.4s
    ldr     s22, [x23]                  // A[i+2, k]
    dup     v22.4s, v22.s[0]
    fmla    v8.4s, v22.4s, v16.4s
    fmla    v9.4s, v22.4s, v17.4s
    fmla    v10.4s, v22.4s, v18.4s
    fmla    v11.4s, v22.4s, v19.4s
    ldr     s23, [x24]                  // A[i+3, k]
    dup     v23.4s, v23.s[0]
    fmla    v12.4s, v23.4s, v16.4s
    fmla    v13.4s, v23.4s, v17.4s
    fmla    v14.4s, v23.4s, v18.4s
    fmla    v15.4s, v23.4s, v19.4s
    add     x20, x20, x21
    add     x22, x22, x21
    add     x23, x23, x21
    add     x24, x24, x21
    add     x25, x25, x26
    subs    x27, x27, #1
    b.ne    .Lsw_k_lp
.Lsw_store_c:
    ldr     x19, [sp, #0]
    ldr     x11, [sp, #72]
    ldr     x9, [sp, #48]
    lsl     x9, x9, #2
    mul     x11, x9, x11
    ldr     x10, [sp, #56]
    lsl     x10, x10, #4
    add     x11, x11, x10
    lsl     x11, x11, #2
    ldr     x12, [x19, #SJ_C]
    add     x11, x12, x11               // c_ptr
    ldr     x23, [sp, #24]
    str     q0,  [x11]
    str     q1,  [x11, #16]
    str     q2,  [x11, #32]
    str     q3,  [x11, #48]
    add     x11, x11, x23
    str     q4,  [x11]
    str     q5,  [x11, #16]
    str     q6,  [x11, #32]
    str     q7,  [x11, #48]
    add     x11, x11, x23
    str     q8,  [x11]
    str     q9,  [x11, #16]
    str     q10, [x11, #32]
    str     q11, [x11, #48]
    add     x11, x11, x23
    str     q12, [x11]
    str     q13, [x11, #16]
    str     q14, [x11, #32]
    str     q15, [x11, #48]
    b       .Lsw_tile_next

    // ========================================================================
    // EDGE TILE (mr in 1..4, nr in 1..16), sequential-FMA per element
    // ========================================================================
.Lsw_edge:
    ldr     x19, [sp, #0]
    // mr = min(4, M - i)
    ldr     x12, [sp, #64]
    sub     x20, x12, x9                // mr
    cmp     x20, #4
    b.le    .Lsw_mr_ok
    mov     x20, #4
.Lsw_mr_ok:
    // nr = min(16, N - j)
    ldr     x12, [sp, #72]
    sub     x21, x12, x10               // nr
    cmp     x21, #16
    b.le    .Lsw_nr_ok
    mov     x21, #16
.Lsw_nr_ok:
    // a_row_base = A + i * a_row_stride
    ldr     x11, [sp, #8]
    mul     x22, x9, x11
    ldr     x12, [x19, #SJ_A]
    add     x22, x12, x22               // x22 = a_row_base
    // c_row_base = C + (i*N + j)*4
    ldr     x11, [sp, #72]
    mul     x11, x9, x11
    add     x11, x11, x10
    lsl     x11, x11, #2
    ldr     x12, [x19, #SJ_C]
    add     x23, x12, x11               // x23 = c_row_base
    // b_base = B + j*4
    ldr     x12, [x19, #SJ_B]
    add     x24, x12, x10, lsl #2       // x24 = b_base
    ldr     x25, [sp, #16]              // a_k_stride
    ldr     x26, [sp, #24]              // b_row_stride

.Lsw_edge_r_lp:
    cbz     x20, .Lsw_tile_next
    mov     x27, xzr                    // col c = 0
.Lsw_edge_c8_lp:
    add     x11, x27, #8
    cmp     x11, x21
    b.hi    .Lsw_edge_c1_lp
    // 8-wide column block
    ldr     x12, [sp, #88]
    tst     x12, #SGEMM_BETA_ONE
    b.ne    .Lsw_e8_ld
    movi    v0.4s, #0
    movi    v1.4s, #0
    b       .Lsw_e8_k
.Lsw_e8_ld:
    add     x11, x23, x27, lsl #2
    ldr     q0, [x11]
    ldr     q1, [x11, #16]
.Lsw_e8_k:
    mov     x12, x22                    // a_cur
    add     x13, x24, x27, lsl #2       // b_cur
    ldr     x14, [sp, #80]              // K
    cbz     x14, .Lsw_e8_st
.Lsw_e8_klp:
    ldr     s2, [x12]
    dup     v2.4s, v2.s[0]
    ldr     q3, [x13]
    ldr     q4, [x13, #16]
    fmla    v0.4s, v2.4s, v3.4s
    fmla    v1.4s, v2.4s, v4.4s
    add     x12, x12, x25
    add     x13, x13, x26
    subs    x14, x14, #1
    b.ne    .Lsw_e8_klp
.Lsw_e8_st:
    add     x11, x23, x27, lsl #2
    str     q0, [x11]
    str     q1, [x11, #16]
    add     x27, x27, #8
    b       .Lsw_edge_c8_lp
.Lsw_edge_c1_lp:
    cmp     x27, x21
    b.hs    .Lsw_edge_r_next
    ldr     x12, [sp, #88]
    tst     x12, #SGEMM_BETA_ONE
    b.ne    .Lsw_e1_ld
    fmov    s0, wzr
    b       .Lsw_e1_k
.Lsw_e1_ld:
    add     x11, x23, x27, lsl #2
    ldr     s0, [x11]
.Lsw_e1_k:
    mov     x12, x22
    add     x13, x24, x27, lsl #2
    ldr     x14, [sp, #80]
    cbz     x14, .Lsw_e1_st
.Lsw_e1_klp:
    ldr     s1, [x12]
    ldr     s2, [x13]
    fmadd   s0, s1, s2, s0
    add     x12, x12, x25
    add     x13, x13, x26
    subs    x14, x14, #1
    b.ne    .Lsw_e1_klp
.Lsw_e1_st:
    add     x11, x23, x27, lsl #2
    str     s0, [x11]
    add     x27, x27, #1
    b       .Lsw_edge_c1_lp
.Lsw_edge_r_next:
    ldr     x11, [sp, #8]
    add     x22, x22, x11               // next row of A
    add     x23, x23, x26               // next row of C
    subs    x20, x20, #1
    b       .Lsw_edge_r_lp

.Lsw_tile_next:
    ldr     x11, [sp, #40]
    subs    x11, x11, #1
    str     x11, [sp, #40]
    b.eq    .Lsw_exit
    ldr     x11, [sp, #56]              // jt
    add     x11, x11, #1
    ldr     x12, [sp, #32]              // n_tiles
    cmp     x11, x12
    b.lo    .Lsw_store_jt
    mov     x11, xzr
    ldr     x12, [sp, #48]
    add     x12, x12, #1
    str     x12, [sp, #48]              // ++it
.Lsw_store_jt:
    str     x11, [sp, #56]
    b       .Lsw_tile_lp

.Lsw_exit:
    add     sp, sp, #96
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// ============================================================================
.section .bss
.balign 64
tp_gen:       .skip 4
tp_stop:      .skip 4
tp_n_threads: .skip 8
tp_fn:        .skip 8
tp_arg:       .skip 8
.balign 64
tp_waiters:   .skip 4
              .skip 60
.balign 64
tp_done_arr:  .skip MAX_THREADS * 64
