// ============================================================================
// model.S — Mini-GPT Model Layout, Init, Forward, Backward, AdamW & Sampling
// AArch64 port of 03-minigpt-train/model.asm.
// ============================================================================

.include "train_constants.inc"

.extern sys_mmap_anon
.extern sys_munmap
.extern sys_write_all

.extern init_rope_freqs
.extern compute_rope_cs
.extern argmax_f32
.extern sample_top_p

.extern tp_sgemm
.extern tp_sgemm_nt

.extern zero_f32_avx2
.extern vec_add_f32_avx2
.extern vec_add3_f32_avx2
.extern tp_rmsnorm_fwd
.extern tp_rmsnorm_bwd
.extern tp_rope_batch
.extern tp_mha_fwd
.extern tp_mha_bwd
.extern tp_swiglu_fwd
.extern tp_swiglu_bwd
.extern tp_cross_entropy_fwd_bwd
.extern tp_grad_norm
.extern tp_vec_scale
.extern tp_adamw_range
.extern init_normal_f32
.extern init_ones_f32

.section .text

.global g_trn
.global gpt_init_layout
.global gpt_init_weights
.global gpt_free
.global gpt_forward
.global gpt_backward
.global gpt_adamw_step
.global gpt_sample

.macro ALIGN64R reg
    add     \reg, \reg, #63
    and     \reg, \reg, #-64
.endm

// assign x24-aligned offset to [x19+\off], advance x24 by \reg
.macro ALLOC_LOFF off, reg
    ALIGN64R x24
    str     x24, [x19, #\off]
    add     x24, x24, \reg
.endm
.macro ALLOC_ABUF off, reg
    ALIGN64R x24
    str     x24, [x19, #\off]
    add     x24, x24, \reg
.endm

// AdamW over \count params at [sp+24] float offset; \usewd=1 -> weight decay
.macro ADAMW_SPAN count, usewd
    ldr     x9, [sp, #24]
    lsl     x9, x9, #2
    ldr     x0, [x19, #TRN_PARAMS]
    add     x0, x0, x9
    ldr     x1, [x19, #TRN_GRADS]
    add     x1, x1, x9
    ldr     x2, [x19, #TRN_OPT_M]
    add     x2, x2, x9
    ldr     x3, [x19, #TRN_OPT_V]
    add     x3, x3, x9
    mov     x4, \count
    ldr     s0, [sp, #0]
    .if \usewd
    ldr     s1, [x19, #TRN_WD]
    .else
    fmov    s1, wzr
    .endif
    ldr     s2, [sp, #4]
    ldr     s3, [sp, #8]
    bl      tp_adamw_range
    ldr     x9, [sp, #24]
    add     x9, x9, \count
    str     x9, [sp, #24]
.endm

// ============================================================================
// int64 gpt_init_layout(void)
// ============================================================================
gpt_init_layout:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    sub     sp, sp, #16
    adr     x19, g_trn

    // head_dim = dim / heads
    ldr     x9, [x19, #TRN_DIM]
    ldr     x10, [x19, #TRN_HEADS]
    udiv    x9, x9, x10
    str     x9, [x19, #TRN_HEAD_DIM]
    // att_scale = 1/sqrt(head_dim)
    scvtf   s0, x9
    fsqrt   s0, s0
    ldr     s1, mf_one
    fdiv    s1, s1, s0
    str     s1, [x19, #TRN_ATT_SCALE]
    // BT = B * T
    ldr     x9, [x19, #TRN_BATCH]
    ldr     x10, [x19, #TRN_SEQ]
    mul     x9, x9, x10
    str     x9, [x19, #TRN_BT]

    // param sub-offsets (float counts)
    ldr     x20, [x19, #TRN_DIM]        // D
    ldr     x21, [x19, #TRN_HIDDEN]     // FF
    mul     x22, x20, x20               // D*D
    mul     x23, x20, x21               // D*FF

    str     xzr, [x19, #TRN_LOFF_LN1]
    mov     x9, x20
    str     x9, [x19, #TRN_LOFF_WQ]
    add     x9, x9, x22
    str     x9, [x19, #TRN_LOFF_WK]
    add     x9, x9, x22
    str     x9, [x19, #TRN_LOFF_WV]
    add     x9, x9, x22
    str     x9, [x19, #TRN_LOFF_WO]
    add     x9, x9, x22
    str     x9, [x19, #TRN_LOFF_LN2]
    add     x9, x9, x20
    str     x9, [x19, #TRN_LOFF_WGATE]
    add     x9, x9, x23
    str     x9, [x19, #TRN_LOFF_WUP]
    add     x9, x9, x23
    str     x9, [x19, #TRN_LOFF_WDOWN]
    add     x9, x9, x23
    str     x9, [x19, #TRN_LAYER_PARAMS]

    // global param offsets
    ldr     x10, [x19, #TRN_VOCAB]
    mul     x10, x10, x20               // V*D
    str     x10, [x19, #TRN_POFF_LAYERS]
    ldr     x11, [x19, #TRN_LAYERS]
    mul     x9, x9, x11                 // L * layer_params
    add     x9, x9, x10
    str     x9, [x19, #TRN_POFF_FINAL_LN]
    add     x9, x9, x20
    str     x9, [x19, #TRN_POFF_LM_HEAD]
    add     x9, x9, x10
    str     x9, [x19, #TRN_N_PARAMS]

    // allocate param arena (train: 4 blocks, sample-only: 1)
    lsl     x9, x9, #2
    ALIGN64R x9
    mov     x22, x9                     // single block size
    ldr     x10, [x19, #TRN_SAMPLE_ONLY]
    cbnz    x10, .Lil_pso
    lsl     x9, x9, #2
.Lil_pso:
    str     x9, [x19, #TRN_PARAM_ARENA_SZ]
    mov     x0, x9
    bl      sys_mmap_anon
    tst     x0, x0
    b.mi    .Lil_err
    str     x0, [x19, #TRN_PARAM_ARENA]
    str     x0, [x19, #TRN_PARAMS]
    ldr     x10, [x19, #TRN_SAMPLE_ONLY]
    cbnz    x10, .Lil_pdone
    add     x0, x0, x22
    str     x0, [x19, #TRN_GRADS]
    add     x0, x0, x22
    str     x0, [x19, #TRN_OPT_M]
    add     x0, x0, x22
    str     x0, [x19, #TRN_OPT_V]
.Lil_pdone:
    // AdamW FP64 powers = 1.0
    ldr     d0, md_one
    str     d0, [x19, #TRN_B1_POW]
    str     d0, [x19, #TRN_B2_POW]

    // per-layer activation offsets (LACT)
    ldr     x8, [x19, #TRN_BT]          // BT
    mul     x9, x8, x20
    lsl     x9, x9, #2                  // BT*D*4
    mul     x10, x8, x21
    lsl     x10, x10, #2                // BT*FF*4
    lsl     x11, x8, #2                 // BT*4
    mov     x24, xzr                    // running offset
    ALLOC_LOFF TRN_OFF_LN1_OUT, x9
    ALLOC_LOFF TRN_OFF_LN1_INV, x11
    ALLOC_LOFF TRN_OFF_Q, x9
    ALLOC_LOFF TRN_OFF_K, x9
    ALLOC_LOFF TRN_OFF_V, x9
    // probs: B*H*T*T*4
    ldr     x12, [x19, #TRN_BATCH]
    ldr     x13, [x19, #TRN_HEADS]
    mul     x12, x12, x13
    ldr     x13, [x19, #TRN_SEQ]
    mul     x12, x12, x13
    mul     x12, x12, x13
    lsl     x12, x12, #2
    ALLOC_LOFF TRN_OFF_PROBS, x12
    ALLOC_LOFF TRN_OFF_ATT_OUT, x9
    ALLOC_LOFF TRN_OFF_X_MID, x9
    ALLOC_LOFF TRN_OFF_LN2_OUT, x9
    ALLOC_LOFF TRN_OFF_LN2_INV, x11
    ALLOC_LOFF TRN_OFF_GATE, x10
    ALLOC_LOFF TRN_OFF_UP, x10
    ALLOC_LOFF TRN_OFF_ACT, x10
    ALIGN64R x24
    str     x24, [x19, #TRN_LACT_STRIDE]

    // global activation & scratch arena
    mov     x24, xzr
    // layer_x: (L+1) * BT*D*4
    ldr     x12, [x19, #TRN_LAYERS]
    add     x12, x12, #1
    mul     x12, x12, x9
    ALLOC_ABUF TRN_BUF_LAYER_X, x12
    // LACT: L * lact_stride
    ldr     x12, [x19, #TRN_LAYERS]
    ldr     x13, [x19, #TRN_LACT_STRIDE]
    mul     x12, x12, x13
    ALLOC_ABUF TRN_BUF_LACT, x12
    ALLOC_ABUF TRN_BUF_FINAL_OUT, x9
    ALLOC_ABUF TRN_BUF_FINAL_INV, x11
    // logits: BT * V * 4
    ldr     x12, [x19, #TRN_VOCAB]
    mul     x12, x8, x12
    lsl     x12, x12, #2
    ALLOC_ABUF TRN_BUF_LOGITS, x12
    ALLOC_ABUF TRN_BUF_LOSSES, x11
    // buf_wt: max(D*D, D*FF, V*D)*4
    mul     x12, x20, x20
    mul     x13, x20, x21
    cmp     x13, x12
    b.le    .Lil_wt1
    mov     x12, x13
.Lil_wt1:
    ldr     x13, [x19, #TRN_VOCAB]
    mul     x13, x13, x20
    cmp     x13, x12
    b.le    .Lil_wt2
    mov     x12, x13
.Lil_wt2:
    lsl     x12, x12, #2
    ALLOC_ABUF TRN_BUF_WT, x12
    ALLOC_ABUF TRN_BUF_DX, x9
    ALLOC_ABUF TRN_BUF_DTMP, x9
    ALLOC_ABUF TRN_BUF_DQ, x9
    ALLOC_ABUF TRN_BUF_DK, x9
    ALLOC_ABUF TRN_BUF_DV, x9
    ALLOC_ABUF TRN_BUF_DGATE, x10
    ALLOC_ABUF TRN_BUF_DUP, x10
    ALLOC_ABUF TRN_BUF_DACT, x10
    // RoPE: inv_freq (hd/2*8), cos/sin (T*hd/2*4)
    ldr     x12, [x19, #TRN_HEAD_DIM]
    lsl     x12, x12, #2
    ALLOC_ABUF TRN_BUF_INV_FREQ, x12
    ldr     x12, [x19, #TRN_HEAD_DIM]
    lsr     x12, x12, #1
    ldr     x13, [x19, #TRN_SEQ]
    mul     x12, x12, x13
    lsl     x12, x12, #2
    ALLOC_ABUF TRN_BUF_ROPE_COS, x12
    ALLOC_ABUF TRN_BUF_ROPE_SIN, x12
    ALLOC_ABUF TRN_BUF_BATCH_X, x11
    ALLOC_ABUF TRN_BUF_BATCH_Y, x11
    ldr     x12, [x19, #TRN_VOCAB]
    lsl     x12, x12, #2
    ALLOC_ABUF TRN_BUF_SAMPLE_P, x12
    ALIGN64R x24
    str     x24, [x19, #TRN_ACT_ARENA_SZ]

    mov     x0, x24
    bl      sys_mmap_anon
    tst     x0, x0
    b.mi    .Lil_err
    str     x0, [x19, #TRN_ACT_ARENA]
    // relocate activation buffers
    ldr     x9, [x19, #TRN_BUF_LAYER_X]
    add     x9, x9, x0
    str     x9, [x19, #TRN_BUF_LAYER_X]
    ldr     x9, [x19, #TRN_BUF_LACT]
    add     x9, x9, x0
    str     x9, [x19, #TRN_BUF_LACT]
    add     x10, x19, #TRN_BUF_FINAL_OUT
    mov     x11, #19
.Lil_reloc:
    ldr     x12, [x10]
    add     x12, x12, x0
    str     x12, [x10]
    add     x10, x10, #8
    subs    x11, x11, #1
    b.ne    .Lil_reloc

    // precompute RoPE inv_freq + cos/sin tables
    ldr     x0, [x19, #TRN_BUF_INV_FREQ]
    ldr     x1, [x19, #TRN_HEAD_DIM]
    ldr     s0, [x19, #TRN_ROPE_THETA]
    bl      init_rope_freqs
    ldr     x20, [x19, #TRN_HEAD_DIM]
    lsr     x20, x20, #1                // half_dim
    lsl     x21, x20, #2                // half_bytes
    mov     x22, xzr                    // t
.Lil_rope:
    ldr     x9, [x19, #TRN_SEQ]
    cmp     x22, x9
    b.hs    .Lil_ok
    mul     x9, x22, x21
    ldr     x0, [x19, #TRN_BUF_ROPE_COS]
    add     x0, x0, x9
    ldr     x1, [x19, #TRN_BUF_ROPE_SIN]
    add     x1, x1, x9
    ldr     x2, [x19, #TRN_BUF_INV_FREQ]
    mov     x3, x20
    mov     x4, x22
    bl      compute_rope_cs
    add     x22, x22, #1
    b       .Lil_rope
.Lil_ok:
    mov     x0, xzr
    b       .Lil_ret
.Lil_err:
    mov     x0, #-1
.Lil_ret:
    add     sp, sp, #16
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ============================================================================
// void gpt_init_weights(void)
// ============================================================================
gpt_init_weights:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    sub     sp, sp, #16
    adr     x19, g_trn
    ldr     x20, [x19, #TRN_DIM]        // D
    ldr     x21, [x19, #TRN_HIDDEN]     // FF
    mul     x22, x20, x20               // D*D
    mul     x23, x20, x21               // D*FF
    // std_res = 0.02 / sqrt(2L)
    ldr     x9, [x19, #TRN_LAYERS]
    add     x9, x9, x9
    scvtf   s0, x9
    fsqrt   s0, s0
    ldr     s1, mf_init_std
    fdiv    s1, s1, s0
    str     s1, [sp]                    // std_res
    add     x25, x19, #TRN_RNG          // &rng

    // 1. tok_emb [V*D]
    ldr     x0, [x19, #TRN_PARAMS]
    ldr     x1, [x19, #TRN_VOCAB]
    mul     x1, x1, x20
    ldr     s0, mf_init_std
    mov     x2, x25
    bl      init_normal_f32

    // 2. layers
    str     xzr, [sp, #8]
.Liw_layer:
    ldr     x9, [sp, #8]
    ldr     x10, [x19, #TRN_LAYERS]
    cmp     x9, x10
    b.hs    .Liw_final
    ldr     x10, [x19, #TRN_LAYER_PARAMS]
    mul     x9, x9, x10
    ldr     x10, [x19, #TRN_POFF_LAYERS]
    add     x9, x9, x10
    lsl     x9, x9, #2
    ldr     x10, [x19, #TRN_PARAMS]
    add     x9, x9, x10
    str     x9, [sp, #16]               // layer_base
    // ln1 = 1.0
    mov     x0, x9
    mov     x1, x20
    bl      init_ones_f32
    // wq, wk, wv [D*D]
    ldr     x9, [x19, #TRN_LOFF_WQ]
    lsl     x9, x9, #2
    ldr     x10, [sp, #16]
    add     x0, x10, x9
    mov     x1, x22
    ldr     s0, mf_init_std
    mov     x2, x25
    bl      init_normal_f32
    ldr     x9, [x19, #TRN_LOFF_WK]
    lsl     x9, x9, #2
    ldr     x10, [sp, #16]
    add     x0, x10, x9
    mov     x1, x22
    ldr     s0, mf_init_std
    mov     x2, x25
    bl      init_normal_f32
    ldr     x9, [x19, #TRN_LOFF_WV]
    lsl     x9, x9, #2
    ldr     x10, [sp, #16]
    add     x0, x10, x9
    mov     x1, x22
    ldr     s0, mf_init_std
    mov     x2, x25
    bl      init_normal_f32
    // wo [D*D] std_res
    ldr     x9, [x19, #TRN_LOFF_WO]
    lsl     x9, x9, #2
    ldr     x10, [sp, #16]
    add     x0, x10, x9
    mov     x1, x22
    ldr     s0, [sp]
    mov     x2, x25
    bl      init_normal_f32
    // ln2 = 1.0
    ldr     x9, [x19, #TRN_LOFF_LN2]
    lsl     x9, x9, #2
    ldr     x10, [sp, #16]
    add     x0, x10, x9
    mov     x1, x20
    bl      init_ones_f32
    // wgate, wup [FF*D]
    ldr     x9, [x19, #TRN_LOFF_WGATE]
    lsl     x9, x9, #2
    ldr     x10, [sp, #16]
    add     x0, x10, x9
    mov     x1, x23
    ldr     s0, mf_init_std
    mov     x2, x25
    bl      init_normal_f32
    ldr     x9, [x19, #TRN_LOFF_WUP]
    lsl     x9, x9, #2
    ldr     x10, [sp, #16]
    add     x0, x10, x9
    mov     x1, x23
    ldr     s0, mf_init_std
    mov     x2, x25
    bl      init_normal_f32
    // wdown [D*FF] std_res
    ldr     x9, [x19, #TRN_LOFF_WDOWN]
    lsl     x9, x9, #2
    ldr     x10, [sp, #16]
    add     x0, x10, x9
    mov     x1, x23
    ldr     s0, [sp]
    mov     x2, x25
    bl      init_normal_f32
    ldr     x9, [sp, #8]
    add     x9, x9, #1
    str     x9, [sp, #8]
    b       .Liw_layer
.Liw_final:
    // final_ln = 1.0
    ldr     x9, [x19, #TRN_POFF_FINAL_LN]
    lsl     x9, x9, #2
    ldr     x10, [x19, #TRN_PARAMS]
    add     x0, x10, x9
    mov     x1, x20
    bl      init_ones_f32
    // lm_head [V*D]
    ldr     x9, [x19, #TRN_POFF_LM_HEAD]
    lsl     x9, x9, #2
    ldr     x10, [x19, #TRN_PARAMS]
    add     x0, x10, x9
    ldr     x1, [x19, #TRN_VOCAB]
    mul     x1, x1, x20
    ldr     s0, mf_init_std
    mov     x2, x25
    bl      init_normal_f32
    add     sp, sp, #16
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ============================================================================
// void gpt_free(void)
// ============================================================================
gpt_free:
    stp     x19, x30, [sp, #-16]!
    adr     x19, g_trn
    ldr     x0, [x19, #TRN_ACT_ARENA]
    cbz     x0, .Lgf_p
    ldr     x1, [x19, #TRN_ACT_ARENA_SZ]
    bl      sys_munmap
.Lgf_p:
    ldr     x0, [x19, #TRN_PARAM_ARENA]
    cbz     x0, .Lgf_t
    ldr     x1, [x19, #TRN_PARAM_ARENA_SZ]
    bl      sys_munmap
.Lgf_t:
    ldr     x0, [x19, #TRN_TOK_IDS]
    cbz     x0, .Lgf_d
    ldr     x1, [x19, #TRN_DATA_SIZE]
    bl      sys_munmap
.Lgf_d:
    ldr     x0, [x19, #TRN_DATA_MMAP]
    cbz     x0, .Lgf_done
    ldr     x1, [x19, #TRN_DATA_SIZE]
    bl      sys_munmap
.Lgf_done:
    ldp     x19, x30, [sp], #16
    ret

// ============================================================================
// float gpt_forward(x0=x_toks, x1=y_toks, x2=cur_B, x3=cur_T,
//                   x4=compute_loss, x5=write_dlogits) -> s0 (loss)
// ============================================================================
gpt_forward:

    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    sub     sp, sp, #144
    // locals: [sp+32]=x_toks [sp+40]=y_toks [sp+48]=cur_B [sp+56]=cur_T
    //         [sp+64]=cur_BT [sp+72]=compute_loss [sp+80]=write_dlogits
    //         [sp+88]=layer_x_stride [sp+96]=l [sp+104]=cur_layer_w
    //         [sp+112]=cur_layer_a [sp+120]=cur_x_in [sp+128]=cur_x_out
    str     x0, [sp, #32]
    str     x1, [sp, #40]
    str     x2, [sp, #48]
    str     x3, [sp, #56]
    mul     x9, x2, x3
    str     x9, [sp, #64]
    str     x4, [sp, #72]
    str     x5, [sp, #80]
    adr     x19, g_trn
    ldr     x20, [x19, #TRN_DIM]        // D
    ldr     x21, [x19, #TRN_HIDDEN]     // FF
    ldr     x9, [x19, #TRN_BT]
    mul     x9, x9, x20
    lsl     x9, x9, #2
    str     x9, [sp, #88]               // layer_x_stride

    // 1. embedding lookup: layer_x[0][n] = tok_emb[x_toks[n]]
    ldr     x8, [sp, #32]               // x_toks
    ldr     x9, [x19, #TRN_PARAMS]      // tok_emb
    ldr     x10, [x19, #TRN_BUF_LAYER_X]
    ldr     x11, [sp, #64]              // cur_BT
    lsl     x22, x20, #2                // D_bytes
    mov     x23, xzr                    // n
.Lfwd_emb:
    cmp     x23, x11
    b.hs    .Lfwd_embd
    ldr     w12, [x8, x23, lsl #2]      // tid
    mul     x12, x12, x22
    add     x13, x9, x12                // src
    mov     x16, xzr
.Lfwd_embc:
    cmp     x16, x22
    b.hs    .Lfwd_embn
    add     x17, x13, x16
    ldr     q0, [x17]
    add     x17, x10, x16
    str     q0, [x17]
    add     x16, x16, #16
    b       .Lfwd_embc
.Lfwd_embn:
    add     x10, x10, x22
    add     x23, x23, #1
    b       .Lfwd_emb
.Lfwd_embd:

    // 2. layers
    str     xzr, [sp, #96]
.Lfwd_layer:
    ldr     x9, [sp, #96]
    ldr     x10, [x19, #TRN_LAYERS]
    cmp     x9, x10
    b.hs    .Lfwd_ldone
    // cur_layer_w
    ldr     x10, [x19, #TRN_LAYER_PARAMS]
    mul     x10, x9, x10
    ldr     x11, [x19, #TRN_POFF_LAYERS]
    add     x10, x10, x11
    lsl     x10, x10, #2
    ldr     x11, [x19, #TRN_PARAMS]
    add     x10, x10, x11
    str     x10, [sp, #104]
    // cur_layer_a
    ldr     x10, [x19, #TRN_LACT_STRIDE]
    mul     x10, x9, x10
    ldr     x11, [x19, #TRN_BUF_LACT]
    add     x10, x10, x11
    str     x10, [sp, #112]
    // cur_x_in / cur_x_out
    ldr     x10, [sp, #88]
    mul     x9, x9, x10
    ldr     x11, [x19, #TRN_BUF_LAYER_X]
    add     x9, x9, x11
    str     x9, [sp, #120]
    add     x9, x9, x10
    str     x9, [sp, #128]

    ldr     x22, [sp, #112]             // cur_layer_a
    ldr     x23, [sp, #104]             // cur_layer_w

    // 2a. ln1
    ldr     x0, [x19, #TRN_OFF_LN1_OUT]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_OFF_LN1_INV]
    add     x1, x22, x1
    ldr     x2, [sp, #120]
    mov     x3, x23                     // W_ln1 (LOFF=0)
    ldr     x4, [sp, #64]
    mov     x5, x20
    ldr     s0, [x19, #TRN_RMS_EPS]
    bl      tp_rmsnorm_fwd
    // 2b. Q = ln1_out @ Wq^T
    ldr     x0, [x19, #TRN_OFF_LN1_OUT]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_LOFF_WQ]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_OFF_Q]
    add     x2, x22, x2
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x20
    str     xzr, [sp, #0]               // beta=0
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    bl      tp_sgemm_nt
    // 2c. K
    ldr     x0, [x19, #TRN_OFF_LN1_OUT]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_LOFF_WK]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_OFF_K]
    add     x2, x22, x2
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x20
    str     xzr, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    bl      tp_sgemm_nt
    // 2d. V
    ldr     x0, [x19, #TRN_OFF_LN1_OUT]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_LOFF_WV]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_OFF_V]
    add     x2, x22, x2
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x20
    str     xzr, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    bl      tp_sgemm_nt
    // 2e. RoPE on Q, K
    ldr     x0, [x19, #TRN_OFF_Q]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldr     x3, [sp, #48]
    ldr     x4, [sp, #56]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #0]
    str     xzr, [sp, #8]
    bl      tp_rope_batch
    ldr     x0, [x19, #TRN_OFF_K]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldr     x3, [sp, #48]
    ldr     x4, [sp, #56]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #0]
    str     xzr, [sp, #8]
    bl      tp_rope_batch
    // 2f. causal MHA
    ldr     x0, [x19, #TRN_OFF_Q]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_OFF_K]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_OFF_V]
    add     x2, x22, x2
    ldr     x3, [x19, #TRN_OFF_PROBS]
    add     x3, x22, x3
    ldr     x4, [x19, #TRN_OFF_ATT_OUT]
    add     x4, x22, x4
    ldr     x5, [sp, #48]
    ldr     x9, [sp, #56]
    str     x9, [sp, #0]
    ldr     x9, [x19, #TRN_HEADS]
    str     x9, [sp, #8]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #16]
    ldr     s0, [x19, #TRN_ATT_SCALE]
    bl      tp_mha_fwd
    // 2g. O-proj + residual
    ldr     x0, [x19, #TRN_OFF_ATT_OUT]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_LOFF_WO]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x20
    str     xzr, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    bl      tp_sgemm_nt
    ldr     x0, [x19, #TRN_OFF_X_MID]
    add     x0, x22, x0
    ldr     x1, [sp, #120]
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mul     x3, x3, x20
    bl      vec_add3_f32_avx2
    // 2h. ln2
    ldr     x0, [x19, #TRN_OFF_LN2_OUT]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_OFF_LN2_INV]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_OFF_X_MID]
    add     x2, x22, x2
    ldr     x3, [x19, #TRN_LOFF_LN2]
    lsl     x3, x3, #2
    add     x3, x23, x3
    ldr     x4, [sp, #64]
    mov     x5, x20
    ldr     s0, [x19, #TRN_RMS_EPS]
    bl      tp_rmsnorm_fwd
    // 2i. gate, up
    ldr     x0, [x19, #TRN_OFF_LN2_OUT]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_LOFF_WGATE]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_OFF_GATE]
    add     x2, x22, x2
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x20
    str     xzr, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    bl      tp_sgemm_nt
    ldr     x0, [x19, #TRN_OFF_LN2_OUT]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_LOFF_WUP]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_OFF_UP]
    add     x2, x22, x2
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x20
    str     xzr, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    bl      tp_sgemm_nt
    // 2j. SwiGLU
    ldr     x0, [x19, #TRN_OFF_ACT]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_OFF_GATE]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_OFF_UP]
    add     x2, x22, x2
    ldr     x3, [sp, #64]
    mul     x3, x3, x21
    bl      tp_swiglu_fwd
    // 2k. down + residual
    ldr     x0, [x19, #TRN_OFF_ACT]
    add     x0, x22, x0
    ldr     x1, [x19, #TRN_LOFF_WDOWN]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x21
    str     xzr, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    bl      tp_sgemm_nt
    ldr     x0, [sp, #128]
    ldr     x1, [x19, #TRN_OFF_X_MID]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mul     x3, x3, x20
    bl      vec_add3_f32_avx2

    ldr     x9, [sp, #96]
    add     x9, x9, #1
    str     x9, [sp, #96]
    b       .Lfwd_layer
.Lfwd_ldone:
    // 3. final RMSNorm
    ldr     x9, [x19, #TRN_LAYERS]
    ldr     x10, [sp, #88]
    mul     x9, x9, x10
    ldr     x10, [x19, #TRN_BUF_LAYER_X]
    add     x2, x9, x10                 // layer_x[L]
    ldr     x0, [x19, #TRN_BUF_FINAL_OUT]
    ldr     x1, [x19, #TRN_BUF_FINAL_INV]
    ldr     x3, [x19, #TRN_POFF_FINAL_LN]
    lsl     x3, x3, #2
    ldr     x9, [x19, #TRN_PARAMS]
    add     x3, x9, x3
    ldr     x4, [sp, #64]
    mov     x5, x20
    ldr     s0, [x19, #TRN_RMS_EPS]
    bl      tp_rmsnorm_fwd
    // 4. LM head
    ldr     x0, [x19, #TRN_BUF_FINAL_OUT]
    ldr     x1, [x19, #TRN_POFF_LM_HEAD]
    lsl     x1, x1, #2
    ldr     x9, [x19, #TRN_PARAMS]
    add     x1, x9, x1
    ldr     x2, [x19, #TRN_BUF_LOGITS]
    ldr     x3, [sp, #64]
    ldr     x4, [x19, #TRN_VOCAB]
    mov     x5, x20
    str     xzr, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    bl      tp_sgemm_nt
    // 5. cross-entropy
    fmov    s0, wzr
    ldr     x9, [sp, #72]
    cbz     x9, .Lfwd_ret
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    ldr     x1, [x19, #TRN_BUF_LOSSES]
    ldr     x2, [sp, #40]
    ldr     x3, [sp, #64]
    ldr     x4, [x19, #TRN_VOCAB]
    ldr     x5, [sp, #80]
    bl      tp_cross_entropy_fwd_bwd
.Lfwd_ret:
    add     sp, sp, #144
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ============================================================================
// void gpt_backward(x0=x_toks)
// Exact analytical backward pass. BUF_LOGITS holds d_logits (write_dlogits=1).
// ============================================================================
gpt_backward:

    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    sub     sp, sp, #144
    // locals: [sp+56]=x_toks [sp+64]=BT [sp+72]=layer_x_stride [sp+80]=l
    //         [sp+88]=cur_w [sp+96]=cur_dw [sp+104]=cur_a [sp+112]=cur_x_in
    str     x0, [sp, #56]
    adr     x19, g_trn
    ldr     x20, [x19, #TRN_DIM]        // D
    ldr     x21, [x19, #TRN_HIDDEN]     // FF
    ldr     x9, [x19, #TRN_BT]
    str     x9, [sp, #64]
    mul     x9, x9, x20
    lsl     x9, x9, #2
    str     x9, [sp, #72]

    // 0. zero all grads
    ldr     x0, [x19, #TRN_GRADS]
    ldr     x1, [x19, #TRN_N_PARAMS]
    bl      zero_f32_avx2

    // 1. LM head backward: dW_lm_head += d_logits^T @ final_out (M=V,N=D,K=BT)
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    ldr     x1, [x19, #TRN_BUF_FINAL_OUT]
    ldr     x2, [x19, #TRN_POFF_LM_HEAD]
    lsl     x2, x2, #2
    ldr     x9, [x19, #TRN_GRADS]
    add     x2, x9, x2
    ldr     x3, [x19, #TRN_VOCAB]
    mov     x4, x20
    ldr     x5, [sp, #64]
    movz    x9, #SGEMM_TRANS_A | SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    // BUF_DTMP = d_logits @ W_lm_head (M=BT,N=D,K=V)
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    ldr     x1, [x19, #TRN_POFF_LM_HEAD]
    lsl     x1, x1, #2
    ldr     x9, [x19, #TRN_PARAMS]
    add     x1, x9, x1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x20
    ldr     x5, [x19, #TRN_VOCAB]
    str     xzr, [sp, #0]
    bl      tp_sgemm

    // 2. final RMSNorm backward
    ldr     x9, [x19, #TRN_LAYERS]
    ldr     x10, [sp, #72]
    mul     x9, x9, x10
    ldr     x10, [x19, #TRN_BUF_LAYER_X]
    add     x9, x9, x10                 // layer_x[L]
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_POFF_FINAL_LN]
    lsl     x1, x1, #2
    mov     x9, x1
    ldr     x10, [x19, #TRN_GRADS]
    add     x1, x10, x1                 // dW_final_ln
    ldr     x10, [x19, #TRN_PARAMS]
    add     x5, x10, x9                 // W_final_ln
    ldr     x2, [x19, #TRN_BUF_DTMP]    // dy
    mov     x3, x9                      // x = layer_x[L] (was in x9; fix below)
    // NOTE: x (layer_x[L]) was computed into x9 earlier; recompute cleanly:
    ldr     x9, [x19, #TRN_LAYERS]
    ldr     x10, [sp, #72]
    mul     x9, x9, x10
    ldr     x10, [x19, #TRN_BUF_LAYER_X]
    add     x3, x9, x10
    ldr     x4, [x19, #TRN_BUF_FINAL_INV]
    ldr     x9, [sp, #64]
    str     x9, [sp, #0]                // N = BT
    str     x20, [sp, #8]               // D
    bl      tp_rmsnorm_bwd

    // 3. reverse layer loop
    ldr     x9, [x19, #TRN_LAYERS]
    sub     x9, x9, #1
    str     x9, [sp, #80]
.Lbwd_layer:
    ldr     x9, [sp, #80]
    tst     x9, x9
    b.mi    .Lbwd_emb
    // cur_w, cur_dw
    ldr     x10, [x19, #TRN_LAYER_PARAMS]
    mul     x10, x9, x10
    ldr     x11, [x19, #TRN_POFF_LAYERS]
    add     x10, x10, x11
    lsl     x10, x10, #2
    ldr     x11, [x19, #TRN_PARAMS]
    add     x11, x10, x11
    str     x11, [sp, #88]              // cur_w
    ldr     x11, [x19, #TRN_GRADS]
    add     x10, x10, x11
    str     x10, [sp, #96]              // cur_dw
    // cur_a
    ldr     x10, [x19, #TRN_LACT_STRIDE]
    mul     x10, x9, x10
    ldr     x11, [x19, #TRN_BUF_LACT]
    add     x10, x10, x11
    str     x10, [sp, #104]
    // cur_x_in
    ldr     x10, [sp, #72]
    mul     x9, x9, x10
    ldr     x11, [x19, #TRN_BUF_LAYER_X]
    add     x9, x9, x11
    str     x9, [sp, #112]

    ldr     x22, [sp, #104]             // cur_a
    ldr     x23, [sp, #88]              // cur_w
    ldr     x24, [sp, #96]              // cur_dw

    // --- 3a. MLP backward ---
    // dW_down += BUF_DX^T @ act (M=D,N=FF,K=BT)
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_OFF_ACT]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_LOFF_WDOWN]
    lsl     x2, x2, #2
    add     x2, x24, x2
    mov     x3, x20
    mov     x4, x21
    ldr     x5, [sp, #64]
    movz    x9, #SGEMM_TRANS_A | SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    // BUF_DACT = BUF_DX @ W_down (M=BT,N=FF,K=D)
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_LOFF_WDOWN]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_BUF_DACT]
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x20
    str     xzr, [sp, #0]
    bl      tp_sgemm
    // SwiGLU backward
    ldr     x0, [x19, #TRN_BUF_DGATE]
    ldr     x1, [x19, #TRN_BUF_DUP]
    ldr     x2, [x19, #TRN_BUF_DACT]
    ldr     x3, [x19, #TRN_OFF_GATE]
    add     x3, x22, x3
    ldr     x4, [x19, #TRN_OFF_UP]
    add     x4, x22, x4
    ldr     x5, [sp, #64]
    mul     x5, x5, x21
    bl      tp_swiglu_bwd
    // dW_gate += BUF_DGATE^T @ ln2_out (M=FF,N=D,K=BT)
    ldr     x0, [x19, #TRN_BUF_DGATE]
    ldr     x1, [x19, #TRN_OFF_LN2_OUT]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_LOFF_WGATE]
    lsl     x2, x2, #2
    add     x2, x24, x2
    mov     x3, x21
    mov     x4, x20
    ldr     x5, [sp, #64]
    movz    x9, #SGEMM_TRANS_A | SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    // dW_up += BUF_DUP^T @ ln2_out
    ldr     x0, [x19, #TRN_BUF_DUP]
    ldr     x1, [x19, #TRN_OFF_LN2_OUT]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_LOFF_WUP]
    lsl     x2, x2, #2
    add     x2, x24, x2
    mov     x3, x21
    mov     x4, x20
    ldr     x5, [sp, #64]
    movz    x9, #SGEMM_TRANS_A | SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    // BUF_DTMP = BUF_DGATE @ W_gate + BUF_DUP @ W_up
    ldr     x0, [x19, #TRN_BUF_DGATE]
    ldr     x1, [x19, #TRN_LOFF_WGATE]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x21
    str     xzr, [sp, #0]
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DUP]
    ldr     x1, [x19, #TRN_LOFF_WUP]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x21
    movz    x9, #SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    // RMSNorm2 backward
    ldr     x0, [x19, #TRN_BUF_DQ]
    ldr     x1, [x19, #TRN_LOFF_LN2]
    lsl     x1, x1, #2
    mov     x9, x1
    add     x1, x24, x1                 // dW_ln2
    add     x5, x23, x9                 // W_ln2
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [x19, #TRN_OFF_X_MID]
    add     x3, x22, x3
    ldr     x4, [x19, #TRN_OFF_LN2_INV]
    add     x4, x22, x4
    ldr     x9, [sp, #64]
    str     x9, [sp, #0]
    str     x20, [sp, #8]
    bl      tp_rmsnorm_bwd
    // residual: BUF_DX += BUF_DQ
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_BUF_DQ]
    ldr     x2, [sp, #64]
    mul     x2, x2, x20
    bl      vec_add_f32_avx2

    // --- 3b. Attention backward ---
    // dW_o += BUF_DX^T @ att_out
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_OFF_ATT_OUT]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_LOFF_WO]
    lsl     x2, x2, #2
    add     x2, x24, x2
    mov     x3, x20
    mov     x4, x20
    ldr     x5, [sp, #64]
    movz    x9, #SGEMM_TRANS_A | SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    // BUF_DTMP = BUF_DX @ W_o
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_LOFF_WO]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x20
    str     xzr, [sp, #0]
    bl      tp_sgemm
    // MHA backward
    ldr     x0, [x19, #TRN_BUF_DTMP]
    ldr     x1, [x19, #TRN_OFF_Q]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_OFF_K]
    add     x2, x22, x2
    ldr     x3, [x19, #TRN_OFF_V]
    add     x3, x22, x3
    ldr     x4, [x19, #TRN_OFF_PROBS]
    add     x4, x22, x4
    ldr     x5, [x19, #TRN_BUF_DQ]
    ldr     x9, [x19, #TRN_BUF_DK]
    str     x9, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_DV]
    str     x9, [sp, #8]
    ldr     x9, [x19, #TRN_BATCH]
    str     x9, [sp, #16]
    ldr     x9, [x19, #TRN_SEQ]
    str     x9, [sp, #24]
    ldr     x9, [x19, #TRN_HEADS]
    str     x9, [sp, #32]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #40]
    ldr     s0, [x19, #TRN_ATT_SCALE]
    bl      tp_mha_bwd
    // RoPE backward on dQ, dK
    ldr     x0, [x19, #TRN_BUF_DQ]
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldr     x3, [x19, #TRN_BATCH]
    ldr     x4, [x19, #TRN_SEQ]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #0]
    movz    x9, #1
    str     x9, [sp, #8]
    bl      tp_rope_batch
    ldr     x0, [x19, #TRN_BUF_DK]
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldr     x3, [x19, #TRN_BATCH]
    ldr     x4, [x19, #TRN_SEQ]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #0]
    movz    x9, #1
    str     x9, [sp, #8]
    bl      tp_rope_batch
    // dW_q/k/v += d{Q,K,V}^T @ ln1_out
    ldr     x0, [x19, #TRN_BUF_DQ]
    ldr     x1, [x19, #TRN_OFF_LN1_OUT]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_LOFF_WQ]
    lsl     x2, x2, #2
    add     x2, x24, x2
    mov     x3, x20
    mov     x4, x20
    ldr     x5, [sp, #64]
    movz    x9, #SGEMM_TRANS_A | SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DK]
    ldr     x1, [x19, #TRN_OFF_LN1_OUT]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_LOFF_WK]
    lsl     x2, x2, #2
    add     x2, x24, x2
    mov     x3, x20
    mov     x4, x20
    ldr     x5, [sp, #64]
    movz    x9, #SGEMM_TRANS_A | SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DV]
    ldr     x1, [x19, #TRN_OFF_LN1_OUT]
    add     x1, x22, x1
    ldr     x2, [x19, #TRN_LOFF_WV]
    lsl     x2, x2, #2
    add     x2, x24, x2
    mov     x3, x20
    mov     x4, x20
    ldr     x5, [sp, #64]
    movz    x9, #SGEMM_TRANS_A | SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    // BUF_DTMP = dQ@Wq + dK@Wk + dV@Wv
    ldr     x0, [x19, #TRN_BUF_DQ]
    ldr     x1, [x19, #TRN_LOFF_WQ]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x20
    str     xzr, [sp, #0]
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DK]
    ldr     x1, [x19, #TRN_LOFF_WK]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x20
    movz    x9, #SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DV]
    ldr     x1, [x19, #TRN_LOFF_WV]
    lsl     x1, x1, #2
    add     x1, x23, x1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x20
    mov     x5, x20
    movz    x9, #SGEMM_BETA_ONE
    str     x9, [sp, #0]
    bl      tp_sgemm
    // RMSNorm1 backward
    ldr     x0, [x19, #TRN_BUF_DQ]
    mov     x1, x24                     // dW_ln1 (LOFF=0)
    mov     x5, x23                     // W_ln1
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #112]              // layer_x[l]
    ldr     x4, [x19, #TRN_OFF_LN1_INV]
    add     x4, x22, x4
    ldr     x9, [sp, #64]
    str     x9, [sp, #0]
    str     x20, [sp, #8]
    bl      tp_rmsnorm_bwd
    // residual: BUF_DX += BUF_DQ
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_BUF_DQ]
    ldr     x2, [sp, #64]
    mul     x2, x2, x20
    bl      vec_add_f32_avx2

    ldr     x9, [sp, #80]
    sub     x9, x9, #1
    str     x9, [sp, #80]
    b       .Lbwd_layer
.Lbwd_emb:
    // 4. embedding scatter-add: d_tok_emb[x_toks[n]] += BUF_DX[n]
    ldr     x8, [sp, #56]               // x_toks
    ldr     x9, [x19, #TRN_GRADS]       // d_tok_emb
    ldr     x10, [x19, #TRN_BUF_DX]     // src
    ldr     x11, [sp, #64]              // BT
    lsl     x22, x20, #2                // D_bytes
    mov     x23, xzr                    // n
.Lbwd_sc:
    cmp     x23, x11
    b.hs    .Lbwd_done
    ldr     w12, [x8, x23, lsl #2]
    mul     x12, x12, x22
    add     x13, x9, x12                // dst
    mov     x16, xzr
.Lbwd_sca:
    cmp     x16, x22
    b.hs    .Lbwd_scn
    add     x17, x13, x16
    ldr     q0, [x17]
    add     x18, x10, x16
    ldr     q1, [x18]
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x17]
    add     x16, x16, #16
    b       .Lbwd_sca
.Lbwd_scn:
    add     x10, x10, x22
    add     x23, x23, #1
    b       .Lbwd_sc
.Lbwd_done:
    add     sp, sp, #144
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ============================================================================
// void gpt_adamw_step(s0 = lr)
// ============================================================================
gpt_adamw_step:

    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    sub     sp, sp, #48
    // locals: [sp+0]=lr [sp+4]=inv_bc1 [sp+8]=inv_bc2 [sp+16]=l [sp+24]=byte_off
    str     s0, [sp, #0]
    adr     x19, g_trn
    str     s0, [x19, #TRN_LAST_LR]
    // 1. grad norm & clip
    ldr     x0, [x19, #TRN_GRADS]
    ldr     x1, [x19, #TRN_N_PARAMS]
    bl      tp_grad_norm
    str     s0, [x19, #TRN_LAST_GNORM]
    ldr     s1, [x19, #TRN_GRAD_CLIP]
    fmov    s2, wzr
    fcmp    s1, s2
    b.le    .Las_noclip
    ldr     s2, mf_clip_eps
    fadd    s0, s0, s2
    fdiv    s1, s1, s0                  // clip_coef
    ldr     s2, mf_one
    fcmp    s1, s2
    b.hs    .Las_noclip
    ldr     x0, [x19, #TRN_GRADS]
    ldr     x1, [x19, #TRN_N_PARAMS]
    fmov    s0, s1
    bl      tp_vec_scale
.Las_noclip:
    // 2. beta powers -> inv_bc1, inv_bc2
    ldr     d0, [x19, #TRN_B1_POW]
    ldr     d1, md_beta1
    fmul    d0, d0, d1
    str     d0, [x19, #TRN_B1_POW]
    ldr     d2, md_one
    fsub    d1, d2, d0
    fdiv    d1, d2, d1
    fcvt    s1, d1
    str     s1, [sp, #4]
    ldr     d0, [x19, #TRN_B2_POW]
    ldr     d1, md_beta2
    fmul    d0, d0, d1
    str     d0, [x19, #TRN_B2_POW]
    fsub    d1, d2, d0
    fdiv    d1, d2, d1
    fcvt    s1, d1
    str     s1, [sp, #8]

    ldr     x20, [x19, #TRN_DIM]        // D
    ldr     x21, [x19, #TRN_HIDDEN]     // FF
    mul     x22, x20, x20
    lsl     x22, x22, #2                // 4*D*D bytes? no: D*D floats; we need counts
    // recompute counts (floats)
    mul     x22, x20, x20               // D*D
    lsl     x22, x22, #2                // 4*D*D (wq,wk,wv,wo) count
    mul     x23, x20, x21               // D*FF
    mov     x23, x23
    add     x23, x23, x23, lsl #1       // 3*D*FF count
    str     xzr, [sp, #24]              // float offset = 0
    // tok_emb [V*D] decay
    ldr     x24, [x19, #TRN_VOCAB]
    mul     x24, x24, x20
    ADAMW_SPAN x24, 1
    // layers
    str     xzr, [sp, #16]
.Las_lp:
    ldr     x9, [sp, #16]
    ldr     x10, [x19, #TRN_LAYERS]
    cmp     x9, x10
    b.hs    .Las_tail
    ADAMW_SPAN x20, 0                // ln1
    ADAMW_SPAN x22, 1                  // wq,wk,wv,wo
    ADAMW_SPAN x20, 0                // ln2
    ADAMW_SPAN x23, 1                  // wgate,wup,wdown
    ldr     x9, [sp, #16]
    add     x9, x9, #1
    str     x9, [sp, #16]
    b       .Las_lp
.Las_tail:
    ADAMW_SPAN x20, 0                // final_ln
    ADAMW_SPAN x24, 1                  // lm_head
    add     sp, sp, #48
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ============================================================================
// void gpt_sample(x0=prompt, x1=max_gen, s0=temp, s1=topp, x2=&sample_rng)
// ============================================================================
gpt_sample:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    sub     sp, sp, #48
    // locals: [sp+0]=max_gen [sp+8]=sample_rng [sp+16]=temp [sp+20]=topp [sp+24]=byte
    str     x1, [sp, #0]
    str     x2, [sp, #8]
    str     s0, [sp, #16]
    str     s1, [sp, #20]
    adr     x19, g_trn
    adr     x20, sample_tok_buf
    mov     x21, xzr                    // tok_len
    // encode prompt + echo
    mov     x22, x0
    cbz     x22, .Lgs_empty
.Lgs_p:
    ldrb    w9, [x22]
    cbz     w9, .Lgs_empty
    cmp     w9, #'\'
    b.ne    .Lgs_pemit
    ldrb    w10, [x22, #1]
    cmp     w10, #'n'
    b.ne    .Lgs_pemit
    mov     w9, #10
    add     x22, x22, #1
.Lgs_pemit:
    add     x22, x22, #1
    mov     w23, w9                     // save byte
    strb    w9, [sp, #24]
    mov     x0, #1
    add     x1, sp, #24
    mov     x2, #1
    bl      sys_write_all
    // map byte -> token id
    add     x9, x19, #TRN_BYTE_TO_ID
    ldrb    w9, [x9, w23, uxtw]
    cmp     w9, #0xFF
    b.ne    .Lgs_pid
    mov     w9, wzr
.Lgs_pid:
    cmp     x21, #4096
    b.hs    .Lgs_p
    str     w9, [x20, x21, lsl #2]
    add     x21, x21, #1
    b       .Lgs_p
.Lgs_empty:
    cbnz    x21, .Lgs_gen
    str     wzr, [x20]
    mov     x21, #1
.Lgs_gen:
    mov     x22, xzr                    // gen_i
.Lgs_glp:
    ldr     x9, [sp, #0]
    cmp     x22, x9
    b.hs    .Lgs_done
    // cur_T = min(tok_len, seq)
    mov     x9, x21
    ldr     x10, [x19, #TRN_SEQ]
    cmp     x9, x10
    b.le    .Lgs_tok
    mov     x9, x10
.Lgs_tok:
    mov     x23, x9                     // cur_T
    sub     x10, x21, x9                // start
    add     x0, x20, x10, lsl #2        // x_toks
    mov     x1, xzr                     // y = NULL
    mov     x2, #1                      // B=1
    mov     x3, x9                      // cur_T
    mov     x4, xzr                     // compute_loss=0
    mov     x5, xzr                     // write_dlogits=0
    bl      gpt_forward
    // last_logits = BUF_LOGITS + (cur_T-1)*V*4
    sub     x9, x23, #1
    ldr     x10, [x19, #TRN_VOCAB]
    mul     x9, x9, x10
    lsl     x9, x9, #2
    ldr     x10, [x19, #TRN_BUF_LOGITS]
    add     x9, x9, x10
    // sample or argmax
    ldr     s0, [sp, #16]               // temp
    fmov    s2, wzr
    fcmp    s0, s2
    b.gt    .Lgs_sample
    mov     x0, x9
    ldr     x1, [x19, #TRN_VOCAB]
    bl      argmax_f32
    b       .Lgs_got
.Lgs_sample:
    mov     x0, x9
    ldr     x1, [x19, #TRN_BUF_SAMPLE_P]
    ldr     x2, [x19, #TRN_VOCAB]
    ldr     s1, [sp, #20]
    ldr     x3, [sp, #8]
    bl      sample_top_p
.Lgs_got:
    mov     x24, x0                     // next_tok
    // append (slide if full)
    cmp     x21, #4096
    b.lo    .Lgs_append
    mov     x9, xzr
.Lgs_shift:
    cmp     x9, #4095
    b.hs    .Lgs_shiftd
    add     x10, x20, x9, lsl #2
    ldr     w11, [x10, #4]
    str     w11, [x10]
    add     x9, x9, #1
    b       .Lgs_shift
.Lgs_shiftd:
    mov     x21, #4095
.Lgs_append:
    str     w24, [x20, x21, lsl #2]
    add     x21, x21, #1
    // decode token -> byte, stream
    add     x9, x19, #TRN_ID_TO_BYTE
    ldrb    w9, [x9, x24]
    strb    w9, [sp, #24]
    mov     x0, #1
    add     x1, sp, #24
    mov     x2, #1
    bl      sys_write_all
    add     x22, x22, #1
    b       .Lgs_glp
.Lgs_done:
    add     sp, sp, #48
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ============================================================================
.section .rodata
.balign 16
mf_one:      .word 0x3F800000
mf_init_std: .word 0x3CA3D70A      // 0.02
mf_clip_eps: .word 0x358637BD      // 1e-6
.balign 8
md_one:      .xword 0x3FF0000000000000
md_beta1:    .xword 0x3FECCCCCCCCCCCCD
md_beta2:    .xword 0x3FEFF7CED916872B      // 0.999

.section .bss
.balign 64
.global g_trn
g_trn:          .skip TRN_SIZE
.balign 64
sample_tok_buf: .skip 4096 * 4
