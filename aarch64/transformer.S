# ============================================================================
# transformer.S - Native AArch64 model loader / runtime context
# Task 5 portion: g_ctx, model_init, model_free
# Ported from shared/transformer.asm (FAST_Q8=1, zero libc)
# ============================================================================

.include "constants.inc"

.extern sys_openat_ro
.extern sys_close
.extern sys_fstat
.extern sys_mmap_file
.extern sys_mmap_anon
.extern sys_munmap
.extern write_cstr
.extern matmul_set_fp16
.extern init_rope_freqs
.extern dequant_row_q8_0
.extern rmsnorm_avx2
.extern compute_rope_cs
.extern rope_apply_avx2
.extern silu_mul_avx2
.extern vec_add_avx2
.extern tp_matmul_q8_0
.extern tp_gqa_attn
.extern dot_f32_avx2
.extern saxpy_f32_avx2
.extern softmax_avx2

.global g_ctx
.global model_init
.global model_free
.global transformer_forward
.global gqa_attn_range

.macro ALIGN64 reg
    add     \reg, \reg, #63
    bic     \reg, \reg, #63
.endm

# ALLOC_BUF offset-in-g_ctx, size-register
# x19 = &g_ctx, x25 = running arena offset, x28 = scratch.
# Never use x26/x27 as macro scratch: both are passed as size registers.
.macro ALLOC_BUF off, sz
    ALIGN64 x25
    add     x28, x19, #(\off)
    str     x25, [x28]
    add     x25, x25, \sz
.endm

.section .text

# ----------------------------------------------------------------------------
# int64 model_init(const char *path, uint64 max_seq_override)
# x0=path, x1=max_seq_override -> x0=0 (success) or negative errno
# ----------------------------------------------------------------------------
model_init:
    sub     sp, sp, #256
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30, [sp, #48]
    // stat buffer at [sp, #64 .. #192)

    mov     x20, x0                     // path
    mov     x21, x1                     // max_seq_override
    ldr     x19, =g_ctx

    mov     x0, x20
    bl      sys_openat_ro
    cmp     x0, #0
    b.lt    .Lerr_open
    mov     x22, x0                     // fd

    mov     x0, x22
    add     x1, sp, #64
    bl      sys_fstat
    cmp     x0, #0
    b.lt    .Lerr_close
    ldr     x24, [sp, #64+STAT_ST_SIZE] // file size

    mov     x0, x24
    mov     x1, x22
    bl      sys_mmap_file
    mov     x23, x0                     // mmap_base (or -errno)

    mov     x0, x22
    bl      sys_close

    cmp     x23, #0
    b.lt    .Lerr_mmap

    // File must be at least one header before any header read
    cmp     x24, #128
    b.lo    .Lerr_bad_hdr

// Verify header magic, version and exact file size
    ldr     w9, [x23, #HDR_MAGIC]
    ldr     w10, =ASMBIN_MAGIC
    cmp     w9, w10
    b.ne    .Lerr_bad_hdr
    ldr     w10, [x23, #HDR_VERSION]
    cmp     w10, #ASMBIN_VERSION
    b.eq    .Lver_ok
    cmp     w10, #ASMBIN_VERSION_V2
    b.ne    .Lerr_bad_hdr
.Lver_ok:
    ldr     x9, [x23, #HDR_FILE_SIZE]
    cmp     x9, x24
    b.ne    .Lerr_bad_hdr

    // ---- F3: validate layout offsets/regions against file size ----
    ldr     w9, [x23, #HDR_N_HEADS]
    cbz     w9, .Lerr_bad_hdr
    ldr     w10, [x23, #HDR_N_KV_HEADS]
    cbz     w10, .Lerr_bad_hdr
    ldr     w11, [x23, #HDR_HEAD_DIM]
    cbz     w11, .Lerr_bad_hdr
    ldr     w12, [x23, #HDR_DIM]
    cbz     w12, .Lerr_bad_hdr
    ldr     w13, [x23, #HDR_HIDDEN_DIM]
    cbz     w13, .Lerr_bad_hdr
    ldr     w14, [x23, #HDR_N_LAYERS]
    cbz     w14, .Lerr_bad_hdr
    ldr     w15, [x23, #HDR_VOCAB_SIZE]
    cbz     w15, .Lerr_bad_hdr
    cmp     w15, #1048576
    b.hi    .Lerr_bad_hdr

    // Tokenizer region: inner-header offsets must fit; B2T/offsets/HT regions must fit
    ldr     x16, [x23, #HDR_OFF_TOKENIZER]
    cmp     x16, #128
    b.lo    .Lerr_bad_hdr
    cmp     x16, x24
    b.hi    .Lerr_bad_hdr
    add     x12, x23, x16                   // tokenizer blob base
    sub     x13, x24, x16                   // remaining bytes after tokenizer start
    ldr     x14, [x12]                      // off_byte_to_tok
    ldr     x15, [x12, #8]                  // off_tok_offsets
    ldr     x16, [x12, #24]                 // off_merge_ht
    cmp     x14, #64
    b.lo    .Lerr_bad_hdr                   // B2T starts after inner header
    cmp     x14, x13
    b.hi    .Lerr_bad_hdr
    cmp     x15, x13
    b.hi    .Lerr_bad_hdr
    cmp     x16, x13
    b.hi    .Lerr_bad_hdr
    add     x14, x14, #1024                 // B2T end (256 u32)
    cmp     x14, x13
    b.hi    .Lerr_bad_hdr
    cmp     x15, x14
    b.lo    .Lerr_bad_hdr                   // offsets region after B2T
    ldr     w14, [x23, #HDR_VOCAB_SIZE]    // vocab (w15 holds off_tok_offsets now)
    uxtw x14, w14
    add     x14, x14, #1
    lsl     x14, x14, #2
    add     x15, x15, x14                   // offsets region end
    cmp     x15, x13
    b.hi    .Lerr_bad_hdr
    add     x16, x16, #8388608              // HT region end (524288 x 16 B)
    cmp     x16, x13
    b.hi    .Lerr_bad_hdr

    // Embed region: sane offset, strictly before layers
    ldr     x14, [x23, #HDR_OFF_EMBED]
    cmp     x14, #128
    b.lo    .Lerr_bad_hdr
    cmp     x14, x24
    b.hi    .Lerr_bad_hdr

    // Layers region: n_layers * layer_stride must fit
    ldr     x15, [x23, #HDR_OFF_LAYERS]
    cmp     x15, #128
    b.lo    .Lerr_bad_hdr
    cmp     x15, x24
    b.hi    .Lerr_bad_hdr
    cmp     x14, x15
    b.hs    .Lerr_bad_hdr                   // embed must precede layers
    sub     x12, x24, x15                   // remaining after off_layers
    ldr     w14, [x23, #HDR_N_LAYERS]     // n_layers
    uxtw x16, w14                    // n_layers
    udiv    x12, x12, x16                   // max bytes per layer
    ldr     x17, [x23, #HDR_LAYER_STRIDE]
    cbz     x17, .Lerr_bad_hdr
    cmp     x17, x12
    b.hi    .Lerr_bad_hdr
    mul     x12, x17, x16                   // layers total size (bounded)
    add     x12, x12, x15                   // layers end

    // Final-norm region: follows layers and fits
    ldr     x14, [x23, #HDR_OFF_FINAL_NORM]
    cmp     x14, x12
    b.lo    .Lerr_bad_hdr
    cmp     x14, x24
    b.hi    .Lerr_bad_hdr
    ldr     w15, [x23, #HDR_DIM]
    lsl     x15, x15, #2                    // dim * 4
    add     x15, x15, x14                   // final-norm region end
    cmp     x15, x24
    b.hi    .Lerr_bad_hdr

    // FP16 scales when flag 4 is set, or unconditionally for version 2
    mov     x20, #0
    ldr     w9, [x23, #HDR_FLAGS]
    tst     w9, #HDR_FLAG_FP16_SCALES
    b.ne    .Lset_fp16
    cmp     w10, #ASMBIN_VERSION_V2
    b.lo    .Lstore_scale_mode
.Lset_fp16:
    mov     x20, #1
.Lstore_scale_mode:
    str     w20, [x19, #CTX_FP16_SCALES]
    mov     x9, #3
    add     x9, x9, x20                 // 3 for FP32, 4 for FP16
    str     w9, [x19, #CTX_SCALE_SHIFT]
    mov     x0, x20
    bl      matmul_set_fp16

    str     x23, [x19, #CTX_MMAP_BASE]
    str     x24, [x19, #CTX_MMAP_SIZE]

    // Scalar dimensions from header
    ldr     w9, [x23, #HDR_DIM]
    str     x9, [x19, #CTX_DIM]
    ldr     w9, [x23, #HDR_HIDDEN_DIM]
    str     x9, [x19, #CTX_HIDDEN_DIM]
    ldr     w9, [x23, #HDR_N_LAYERS]
    str     x9, [x19, #CTX_N_LAYERS]
    ldr     w9, [x23, #HDR_N_HEADS]
    str     x9, [x19, #CTX_N_HEADS]
    ldr     w9, [x23, #HDR_N_KV_HEADS]
    str     x9, [x19, #CTX_N_KV_HEADS]
    ldr     w9, [x23, #HDR_HEAD_DIM]
    str     x9, [x19, #CTX_HEAD_DIM]

    // q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_HEAD_DIM]
    mul     x9, x9, x10
    str     x9, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_N_KV_HEADS]
    ldr     x10, [x19, #CTX_HEAD_DIM]
    mul     x9, x9, x10
    str     x9, [x19, #CTX_KV_DIM]

    ldr     w9, [x23, #HDR_VOCAB_SIZE]
    str     x9, [x19, #CTX_VOCAB_SIZE]
    ldr     w9, [x23, #HDR_MAX_SEQ_LEN]
    cbz     x21, .Luse_hdr_seq
    cmp     x21, x9
    b.hi    .Luse_hdr_seq
    mov     x9, x21
.Luse_hdr_seq:
    str     x9, [x19, #CTX_MAX_SEQ]

    ldr     x9, [x23, #HDR_LAYER_STRIDE]
    str     x9, [x19, #CTX_LAYER_STRIDE]
    ldr     w9, [x23, #HDR_HT_MASK]
    str     x9, [x19, #CTX_HT_MASK]
    ldr     w9, [x23, #HDR_EOS_1]
    str     x9, [x19, #CTX_EOS_1]
    ldr     w9, [x23, #HDR_EOS_2]
    str     x9, [x19, #CTX_EOS_2]
    ldr     w9, [x23, #HDR_RMS_EPS]
    str     w9, [x19, #CTX_RMS_EPS]
    ldr     w9, [x23, #HDR_ROPE_THETA]
    str     w9, [x19, #CTX_ROPE_THETA]

    // Resolve pointers into the mmap'd .asmbin
    ldr     x9, [x23, #HDR_OFF_TOKENIZER]
    add     x9, x23, x9
    ldr     x10, [x9, #TOKH_OFF_B2T]
    add     x10, x9, x10
    str     x10, [x19, #CTX_B2T_PTR]
    ldr     x10, [x9, #TOKH_OFF_OFFSETS]
    add     x10, x9, x10
    str     x10, [x19, #CTX_TOK_OFFS_PTR]
    ldr     x10, [x9, #TOKH_OFF_BYTES]
    add     x10, x9, x10
    str     x10, [x19, #CTX_TOK_BYTES_PTR]
    ldr     x10, [x9, #TOKH_OFF_HT]
    add     x10, x9, x10
    str     x10, [x19, #CTX_HT_PTR]

    ldr     x9, [x23, #HDR_OFF_EMBED]
    add     x9, x23, x9
    str     x9, [x19, #CTX_EMB_PTR]
    ldr     x9, [x23, #HDR_OFF_LAYERS]
    add     x9, x23, x9
    str     x9, [x19, #CTX_LAYERS_PTR]
    ldr     x9, [x23, #HDR_OFF_FINAL_NORM]
    add     x9, x23, x9
    str     x9, [x19, #CTX_FINAL_NORM_PTR]

    // Compute exact aligned offsets for the single anonymous arena
    mov     x25, #0

    ldr     x26, [x19, #CTX_DIM]
    lsl     x26, x26, #2
    ALLOC_BUF CTX_BUF_X, x26
    ALLOC_BUF CTX_BUF_XB, x26

    // Q+K+V are contiguous so they can use one fused matmul
    ldr     x26, [x19, #CTX_Q_DIM]
    lsl     x26, x26, #2
    ALLOC_BUF CTX_BUF_Q, x26
    ldr     x26, [x19, #CTX_KV_DIM]
    lsl     x26, x26, #2
    ALLOC_BUF CTX_BUF_K, x26
    ALLOC_BUF CTX_BUF_V, x26

    ldr     x26, [x19, #CTX_Q_DIM]
    lsl     x26, x26, #2
    ALLOC_BUF CTX_BUF_ATT_OUT, x26

    ldr     x26, [x19, #CTX_N_HEADS]
    ldr     x27, [x19, #CTX_MAX_SEQ]
    mul     x26, x26, x27
    lsl     x26, x26, #2
    ALLOC_BUF CTX_BUF_ATT_SCR, x26

    // gate+up are contiguous for one fused matmul
    ldr     x26, [x19, #CTX_HIDDEN_DIM]
    lsl     x26, x26, #2
    ALLOC_BUF CTX_BUF_GATE, x26
    ALLOC_BUF CTX_BUF_UP, x26

    ldr     x26, [x19, #CTX_VOCAB_SIZE]
    lsl     x26, x26, #2
    ALLOC_BUF CTX_BUF_LOGITS, x26
    ALLOC_BUF CTX_BUF_PROBS, x26

    // Q8 activation buffers: max_K = max(hidden_dim, q_dim)
    ldr     x26, [x19, #CTX_HIDDEN_DIM]
    ldr     x27, [x19, #CTX_Q_DIM]
    cmp     x26, x27
    b.hs    .Lkmax_ok
    mov     x26, x27
.Lkmax_ok:
    ALLOC_BUF CTX_BUF_XQ, x26           // max_K int8 bytes
    mov     x27, x26
    lsr     x27, x27, #3                // (max_K / 32) * 4 scale bytes
    ALLOC_BUF CTX_BUF_XS, x27

    // RoPE buffers: inv_freq (head_dim/2 * 8), cos/sin (head_dim/2 * 4)
    ldr     x26, [x19, #CTX_HEAD_DIM]
    lsl     x26, x26, #2
    ALLOC_BUF CTX_BUF_INV_FREQ, x26
    lsr     x26, x26, #1
    ALLOC_BUF CTX_BUF_COS, x26
    ALLOC_BUF CTX_BUF_SIN, x26

    // Prompt and generation token buffers
    ldr     x26, =(MAX_PROMPT_TOKENS * 4)
    ALLOC_BUF CTX_BUF_PROMPT, x26
    ldr     x26, =(MAX_GEN_TOKENS * 4)
    ALLOC_BUF CTX_BUF_GEN, x26

    // KV cache: n_layers * max_seq * kv_dim * 4 bytes, head-major
    ldr     x26, [x19, #CTX_N_LAYERS]
    ldr     x27, [x19, #CTX_MAX_SEQ]
    mul     x26, x26, x27
    ldr     x27, [x19, #CTX_KV_DIM]
    mul     x26, x26, x27
    lsl     x26, x26, #2
    ALLOC_BUF CTX_BUF_K_CACHE, x26
    ALLOC_BUF CTX_BUF_V_CACHE, x26

    ALIGN64 x25
    str     x25, [x19, #CTX_ARENA_SIZE]

    mov     x0, x25
    bl      sys_mmap_anon
    cmp     x0, #0
    b.lt    .Lerr_arena
    mov     x27, x0                     // arena base
    str     x27, [x19, #CTX_ARENA_BASE]

    // Relocate the 20 CTX_BUF_* offsets to absolute pointers
    add     x26, x19, #CTX_BUF_X
    mov     x28, #20
.Lreloc_lp:
    ldr     x9, [x26]
    add     x9, x9, x27
    str     x9, [x26]
    add     x26, x26, #8
    subs    x28, x28, #1
    b.ne    .Lreloc_lp

    // Precompute exact FP64 RoPE inverse frequencies
    ldr     x0, [x19, #CTX_BUF_INV_FREQ]
    ldr     x1, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_ROPE_THETA]
    bl      init_rope_freqs

    mov     x0, #0
    b       .Lret

.Lerr_arena:
    mov     x0, x23
    mov     x1, x24
    bl      sys_munmap
    mov     x0, #2
    ldr     x1, =.Lmsg_arena
    bl      write_cstr
    mov     x0, #-4
    b       .Lret
.Lerr_bad_hdr:
    mov     x0, x23
    mov     x1, x24
    bl      sys_munmap
    mov     x0, #2
    ldr     x1, =.Lmsg_hdr
    bl      write_cstr
    mov     x0, #-3
    b       .Lret
.Lerr_mmap:
    mov     x0, #2
    ldr     x1, =.Lmsg_mmap
    bl      write_cstr
    mov     x0, #-2
    b       .Lret
.Lerr_close:
    mov     x0, x22
    bl      sys_close
.Lerr_open:
    mov     x0, #2
    ldr     x1, =.Lmsg_open
    bl      write_cstr
    mov     x0, #-1
.Lret:
    ldp     x19, x20, [sp, #0]
    ldp     x21, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldr     x30, [sp, #48]
    add     sp, sp, #256
    ret

# ----------------------------------------------------------------------------
# void model_free(void)
# ----------------------------------------------------------------------------
model_free:
    sub     sp, sp, #32
    stp     x19, x30, [sp, #0]
    ldr     x19, =g_ctx

    ldr     x0, [x19, #CTX_ARENA_BASE]
    cbz     x0, .Lunmap_model
    ldr     x1, [x19, #CTX_ARENA_SIZE]
    bl      sys_munmap
.Lunmap_model:
    ldr     x0, [x19, #CTX_MMAP_BASE]
    cbz     x0, .Lfree_done
    ldr     x1, [x19, #CTX_MMAP_SIZE]
    bl      sys_munmap
.Lfree_done:
    ldp     x19, x30, [sp, #0]
    add     sp, sp, #32
    ret


# ----------------------------------------------------------------------------
# void transformer_forward(uint32 token, uint64 pos, uint64 compute_logits)
# x0=token, x1=pos, x2=compute_logits
# ----------------------------------------------------------------------------
transformer_forward:
    sub     sp, sp, #224
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    // Locals at [sp,#96]: pos, compute_logits, layer_idx, 11 tensor ptrs,
    // att_scale, gqa_ratio, layer_kv_base.

    mov     x20, x1                     // pos
    mov     x21, x2                     // compute_logits
    str     x21, [sp, #104]             // compute_logits (callee-saved across calls)
    ldr     x19, =g_ctx

    // att_scale = 1.0f / sqrtf(head_dim)
    ldr     x9, [x19, #CTX_HEAD_DIM]
    scvtf   s0, x9
    fsqrt   s0, s0
    ldr     x9, =.Lt_one
    ldr     s1, [x9]
    fdiv    s1, s1, s0
    str     s1, [sp, #208]

    // gqa_ratio = n_heads / n_kv_heads
    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_N_KV_HEADS]
    udiv    x9, x9, x10
    str     w9, [sp, #212]

    // Embedding: dequant_row_q8_0(embed + token * row_stride, buf_x, dim)
    ldr     x9, [x19, #CTX_DIM]
    ldr     w10, [x19, #CTX_SCALE_SHIFT]
    lsrv    x11, x9, x10
    add     x11, x11, x9
    mul     x0, x0, x11
    ldr     x10, [x19, #CTX_EMB_PTR]
    add     x0, x0, x10
    ldr     x1, [x19, #CTX_BUF_X]
    mov     x2, x9
    bl      dequant_row_q8_0

    // RoPE tables for this position (shared by all layers)
    ldr     x0, [x19, #CTX_BUF_COS]
    ldr     x1, [x19, #CTX_BUF_SIN]
    ldr     x2, [x19, #CTX_BUF_INV_FREQ]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    lsr     x3, x3, #1
    mov     x4, x20
    bl      compute_rope_cs

    str     xzr, [sp, #112]             // layer_idx = 0
.Ltf_layer_lp:
    ldr     x9, [sp, #112]
    ldr     x10, [x19, #CTX_N_LAYERS]
    cmp     x9, x10
    b.hs    .Ltf_layers_done

    // Walk layer tensor pointers (FAST_Q8 / export_weights.py layout)
    ldr     x10, [x19, #CTX_LAYER_STRIDE]
    mul     x10, x9, x10
    ldr     x11, [x19, #CTX_LAYERS_PTR]
    add     x10, x10, x11
    str     x10, [sp, #120]             // in_norm
    ldr     x9, [x19, #CTX_DIM]
    lsl     x9, x9, #2
    add     x10, x10, x9
    str     x10, [sp, #128]             // q_norm
    ldr     x9, [x19, #CTX_HEAD_DIM]
    lsl     x9, x9, #2
    add     x10, x10, x9
    str     x10, [sp, #136]             // k_norm
    add     x10, x10, x9
    str     x10, [sp, #144]             // post_norm
    ldr     x9, [x19, #CTX_DIM]
    lsl     x9, x9, #2
    add     x10, x10, x9

    ldr     w11, [x19, #CTX_SCALE_SHIFT]
    ldr     x12, [x19, #CTX_DIM]
    lsrv    x13, x12, x11
    add     x12, x12, x13               // dim_stride

    ALIGN64 x10
    str     x10, [sp, #152]             // q_proj
    ldr     x9, [x19, #CTX_Q_DIM]
    mul     x9, x9, x12
    add     x10, x10, x9
    ALIGN64 x10
    str     x10, [sp, #160]             // k_proj
    ldr     x9, [x19, #CTX_KV_DIM]
    mul     x9, x9, x12
    add     x10, x10, x9
    ALIGN64 x10
    str     x10, [sp, #168]             // v_proj
    add     x10, x10, x9
    ALIGN64 x10
    str     x10, [sp, #176]             // o_proj
    ldr     w11, [x19, #CTX_SCALE_SHIFT]
    ldr     x13, [x19, #CTX_Q_DIM]
    lsrv    x14, x13, x11
    add     x13, x13, x14
    ldr     x14, [x19, #CTX_DIM]
    mul     x13, x13, x14
    add     x10, x10, x13
    ALIGN64 x10
    str     x10, [sp, #184]             // gate_proj
    ldr     x9, [x19, #CTX_HIDDEN_DIM]
    mul     x9, x9, x12
    add     x10, x10, x9
    ALIGN64 x10
    str     x10, [sp, #192]             // up_proj
    add     x10, x10, x9
    ALIGN64 x10
    str     x10, [sp, #200]             // down_proj

    // 3a. Input RMSNorm
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #120]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2

    // 3b. Fused Q+K+V projection
    ldr     x0, [sp, #152]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_Q]
    ldr     x3, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_KV_DIM]
    add     x3, x3, x9
    add     x3, x3, x9
    ldr     x4, [x19, #CTX_DIM]
    bl      tp_matmul_q8_0

    // 3c. Per-head Q and K RMSNorm, in place
    ldr     x23, [x19, #CTX_BUF_Q]
    ldr     x24, [x19, #CTX_N_HEADS]
    ldr     x25, [x19, #CTX_HEAD_DIM]
    lsl     x25, x25, #2
.Ltf_qnorm_lp:
    mov     x0, x23
    mov     x1, x23
    ldr     x2, [sp, #128]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2
    add     x23, x23, x25
    subs    x24, x24, #1
    b.ne    .Ltf_qnorm_lp
    ldr     x23, [x19, #CTX_BUF_K]
    ldr     x24, [x19, #CTX_N_KV_HEADS]
.Ltf_knorm_lp:
    mov     x0, x23
    mov     x1, x23
    ldr     x2, [sp, #136]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2
    add     x23, x23, x25
    subs    x24, x24, #1
    b.ne    .Ltf_knorm_lp

    // 3d. Split-half RoPE on Q and K
    ldr     x0, [x19, #CTX_BUF_Q]
    ldr     x1, [x19, #CTX_BUF_COS]
    ldr     x2, [x19, #CTX_BUF_SIN]
    ldr     x3, [x19, #CTX_N_HEADS]
    ldr     x4, [x19, #CTX_HEAD_DIM]
    bl      rope_apply_avx2
    ldr     x0, [x19, #CTX_BUF_K]
    ldr     x1, [x19, #CTX_BUF_COS]
    ldr     x2, [x19, #CTX_BUF_SIN]
    ldr     x3, [x19, #CTX_N_KV_HEADS]
    ldr     x4, [x19, #CTX_HEAD_DIM]
    bl      rope_apply_avx2

    // 3e. Store K/V at cache[l, kv_h, pos, head_dim]
    ldr     x9, [sp, #112]
    ldr     x10, [x19, #CTX_MAX_SEQ]
    mul     x9, x9, x10
    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x9, x9, x10
    lsl     x9, x9, #2
    str     x9, [sp, #216]

    ldr     x23, [x19, #CTX_HEAD_DIM]
    lsl     x23, x23, #2               // head_bytes
    ldr     x24, [x19, #CTX_MAX_SEQ]
    mul     x24, x24, x23               // kv_head_stride
    mul     x25, x20, x23               // pos_off
    add     x9, x9, x25
    ldr     x0, [x19, #CTX_BUF_K_CACHE]
    add     x0, x0, x9
    ldr     x2, [x19, #CTX_BUF_V_CACHE]
    add     x2, x2, x9
    ldr     x1, [x19, #CTX_BUF_K]
    ldr     x3, [x19, #CTX_BUF_V]
    ldr     x26, [x19, #CTX_N_KV_HEADS]
.Ltf_kv_head_lp:
    mov     x27, #0
.Ltf_kv_copy_lp:
    cmp     x27, x23
    b.hs    .Ltf_kv_head_next
    ldr     q0, [x1, x27]
    ldr     q1, [x3, x27]
    str     q0, [x0, x27]
    str     q1, [x2, x27]
    add     x27, x27, #16
    b       .Ltf_kv_copy_lp
.Ltf_kv_head_next:
    add     x1, x1, x23
    add     x3, x3, x23
    add     x0, x0, x24
    add     x2, x2, x24
    subs    x26, x26, #1
    b.ne    .Ltf_kv_head_lp

    // 3f. Parallel GQA attention
    ldr     x0, [sp, #216]
    mov     x1, x20
    ldr     w9, [sp, #208]
    mov     x2, x9
    ldr     w10, [sp, #212]
    lsl     x10, x10, #32
    orr     x2, x2, x10
    ldr     x3, [x19, #CTX_N_HEADS]
    bl      tp_gqa_attn

    // 3g. Output projection + residual
    ldr     x0, [sp, #176]
    ldr     x1, [x19, #CTX_BUF_ATT_OUT]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_Q_DIM]
    bl      tp_matmul_q8_0
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_avx2

    // 3h. Post-attention norm, SwiGLU MLP, residual
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #144]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2
    ldr     x0, [sp, #184]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_GATE]
    ldr     x3, [x19, #CTX_HIDDEN_DIM]
    add     x3, x3, x3
    ldr     x4, [x19, #CTX_DIM]
    bl      tp_matmul_q8_0
    ldr     x0, [x19, #CTX_BUF_GATE]
    ldr     x1, [x19, #CTX_BUF_UP]
    ldr     x2, [x19, #CTX_HIDDEN_DIM]
    bl      silu_mul_avx2
    ldr     x0, [sp, #200]
    ldr     x1, [x19, #CTX_BUF_GATE]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_HIDDEN_DIM]
    bl      tp_matmul_q8_0
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_avx2

    ldr     x9, [sp, #112]
    add     x9, x9, #1
    str     x9, [sp, #112]
    b       .Ltf_layer_lp

.Ltf_layers_done:
    ldr     x9, [sp, #104]
    cbz     x9, .Ltf_done
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2
    ldr     x0, [x19, #CTX_EMB_PTR]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_BUF_LOGITS]
    ldr     x3, [x19, #CTX_VOCAB_SIZE]
    ldr     x4, [x19, #CTX_DIM]
    bl      tp_matmul_q8_0

.Ltf_done:
    ldp     x19, x20, [sp, #0]
    ldp     x21, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldp     x25, x26, [sp, #48]
    ldp     x27, x28, [sp, #64]
    ldr     x30, [sp, #80]
    add     sp, sp, #224
    ret

# ----------------------------------------------------------------------------
# void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 packed,
#                     uint64 h0, uint64 h1)
# x0=base, x1=pos, x2=(gqa_ratio<<32)|att_scale_bits, x3=h0, x4=h1
# ----------------------------------------------------------------------------
gqa_attn_range:
    sub     sp, sp, #160
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    // [sp,#88] scale bits, #96 kvbase, #104 q_head, #112 kptr,
    // #120 scores, #128 vptr, #136 att_head, #144 head_bytes

    mov     x21, x0                     // layer_kv_base
    mov     x20, x1                     // pos
    mov     x22, x3                     // h0
    mov     x24, x4                     // h1
    str     w2, [sp, #88]               // att_scale bits
    lsr     x9, x2, #32
    mov     x23, x9                     // gqa_ratio
    ldr     x19, =g_ctx
    ldr     x9, [x19, #CTX_HEAD_DIM]
    lsl     x9, x9, #2
    mov     x26, x9                     // head_bytes
    str     x26, [sp, #144]
    ldr     x10, [x19, #CTX_MAX_SEQ]
    mul     x25, x10, x26               // kv_head_stride

    mov     x27, x22
.Lgqa_hlp:
    cmp     x27, x24
    b.hs    .Lgqa_hdone

    udiv    x9, x27, x23                // kv_h
    mul     x9, x9, x25
    add     x9, x9, x21
    str     x9, [sp, #96]
    ldr     x10, [x19, #CTX_BUF_Q]
    mul     x11, x27, x26
    add     x11, x10, x11
    str     x11, [sp, #104]
    ldr     x10, [x19, #CTX_BUF_K_CACHE]
    add     x10, x10, x9
    str     x10, [sp, #112]
    ldr     x10, [x19, #CTX_BUF_V_CACHE]
    add     x10, x10, x9
    str     x10, [sp, #128]
    ldr     x10, [x19, #CTX_BUF_ATT_SCR]
    ldr     x11, [x19, #CTX_MAX_SEQ]
    mul     x11, x27, x11
    lsl     x11, x11, #2
    add     x10, x10, x11
    str     x10, [sp, #120]
    ldr     x10, [x19, #CTX_BUF_ATT_OUT]
    mul     x11, x27, x26
    add     x10, x10, x11
    str     x10, [sp, #136]

    mov     x28, #0
.Lgqa_sc_lp:
    cmp     x28, x20
    b.hi    .Lgqa_sc_done
    ldr     x0, [sp, #104]
    ldr     x1, [sp, #112]
    ldr     x2, [x19, #CTX_HEAD_DIM]
    bl      dot_f32_avx2
    ldr     s1, [sp, #88]
    fmul    s0, s0, s1
    ldr     x9, [sp, #120]
    str     s0, [x9, x28, lsl #2]
    ldr     x9, [sp, #112]
    add     x9, x9, x26
    str     x9, [sp, #112]
    add     x28, x28, #1
    b       .Lgqa_sc_lp
.Lgqa_sc_done:
    ldr     x0, [sp, #120]
    mov     x1, x20
    add     x1, x1, #1
    bl      softmax_avx2

    ldr     x9, [sp, #136]
    movi    v0.4s, #0
    mov     x10, #0
.Lgqa_zero_lp:
    cmp     x10, x26
    b.hs    .Lgqa_v_lp
    str     q0, [x9, x10]
    add     x10, x10, #16
    b       .Lgqa_zero_lp

.Lgqa_v_lp:
    mov     x28, #0
.Lgqa_v_acc:
    cmp     x28, x20
    b.hi    .Lgqa_hnext
    ldr     x9, [sp, #120]
    ldr     s0, [x9, x28, lsl #2]
    ldr     x0, [sp, #136]
    ldr     x1, [sp, #128]
    ldr     x2, [x19, #CTX_HEAD_DIM]
    bl      saxpy_f32_avx2
    ldr     x9, [sp, #128]
    add     x9, x9, x26
    str     x9, [sp, #128]
    add     x28, x28, #1
    b       .Lgqa_v_acc
.Lgqa_hnext:
    add     x27, x27, #1
    b       .Lgqa_hlp

.Lgqa_hdone:
    ldp     x19, x20, [sp, #0]
    ldp     x21, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldp     x25, x26, [sp, #48]
    ldp     x27, x28, [sp, #64]
    ldr     x30, [sp, #80]
    add     sp, sp, #160
    ret

.ltorg

.section .rodata
.balign 8
.Lmsg_open:  .asciz "model_init: open/fstat failed\n"
.Lmsg_mmap:  .asciz "model_init: mmap failed\n"
.Lmsg_hdr:   .asciz "model_init: bad .asmbin header\n"
.Lmsg_arena: .asciz "model_init: arena mmap failed\n"
.Lt_one:    .float 1.0

.section .bss
.balign 64
g_ctx:  .skip CTX_SIZE
