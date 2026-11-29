// ============================================================================
// transformer.S — Full Qwen3-0.6B Transformer Forward Pass & Model Loader
// AArch64 port of shared/transformer.asm (Linux, FAST_Q8=1).
// This file currently contains: g_ctx, model_init, model_free.
// transformer_forward / gqa_attn_range are added in Task 6.
// ============================================================================

.include "constants.inc"

.extern sys_openat_ro
.extern sys_close
.extern sys_fstat
.extern sys_mmap_file
.extern sys_mmap_anon
.extern sys_munmap

.extern init_rope_freqs
.extern compute_rope_cs
.extern rope_apply_avx2
.extern rmsnorm_avx2
.extern softmax_avx2
.extern silu_mul_avx2
.extern vec_add_avx2

.extern matmul_set_fp16
.extern dequant_row_q8_0
.extern dot_f32_avx2
.extern saxpy_f32_avx2

.extern tp_matmul_q8_0
.extern tp_gqa_attn

// Align x24 (arena running offset) up to 64 and assign a buffer offset
.macro ALLOC_BUF off, reg
    add     x24, x24, #63
    and     x24, x24, #-64
    str     x24, [x19, #\off]
    add     x24, x24, \reg
.endm

.section .text

.global g_ctx
.global model_init
.global model_free

// ----------------------------------------------------------------------------
// int64 model_init(x0=path, x1=max_seq_override)
// Returns 0 on success, negative error code on failure.
// ----------------------------------------------------------------------------
model_init:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    sub     sp, sp, #STAT_SIZE

    adr     x19, g_ctx
    mov     x22, x1                     // max_seq_override

    // Open .asmbin read-only
    bl      sys_openat_ro
    tst     x0, x0
    b.mi    .Lmi_err
    mov     x23, x0                     // fd

    // fstat to get file size
    mov     x0, x23
    mov     x1, sp
    bl      sys_fstat
    tst     x0, x0
    b.mi    .Lmi_err_close
    ldr     x20, [sp, #STAT_ST_SIZE]    // file size

    // mmap entire .asmbin read-only
    mov     x0, x20
    mov     x1, x23
    bl      sys_mmap_file
    mov     x21, x0                     // mmap_base

    // Close fd (mmap keeps mapping alive)
    mov     x0, x23
    bl      sys_close

    tst     x21, x21
    b.mi    .Lmi_err_mmap

    // Verify header magic and version (v2 fp16 scales required)
    ldr     w9, [x21, #HDR_MAGIC]
    movz    w10, #0x5341
    movk    w10, #0x4C4D, lsl #16       // ASMBIN_MAGIC
    cmp     w9, w10
    b.ne    .Lmi_err_bad_hdr
    ldr     w9, [x21, #HDR_VERSION]
    cmp     w9, #ASMBIN_VERSION
    b.eq    .Lmi_ver_ok
    cmp     w9, #ASMBIN_VERSION_V2
    b.ne    .Lmi_err_bad_hdr
.Lmi_ver_ok:
    ldr     w10, [x21, #HDR_FLAGS]
    tst     w10, #HDR_FLAG_FP16_SCALES
    cset    w10, ne
    cmp     w9, #ASMBIN_VERSION_V2
    b.lo    .Lmi_store_scale
    mov     w10, #1
.Lmi_store_scale:
    str     w10, [x19, #CTX_FP16_SCALES]
    add     w11, w10, #3                // 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    str     w11, [x19, #CTX_SCALE_SHIFT]
    mov     w0, w10
    bl      matmul_set_fp16

    str     x21, [x19, #CTX_MMAP_BASE]
    str     x20, [x19, #CTX_MMAP_SIZE]

    // Load scalar dimensions from header (32-bit loads zero-extend)
    ldr     w9, [x21, #HDR_DIM]
    str     x9, [x19, #CTX_DIM]
    ldr     w9, [x21, #HDR_HIDDEN_DIM]
    str     x9, [x19, #CTX_HIDDEN_DIM]
    ldr     w9, [x21, #HDR_N_LAYERS]
    str     x9, [x19, #CTX_N_LAYERS]
    ldr     w9, [x21, #HDR_N_HEADS]
    str     x9, [x19, #CTX_N_HEADS]
    ldr     w9, [x21, #HDR_N_KV_HEADS]
    str     x9, [x19, #CTX_N_KV_HEADS]
    ldr     w9, [x21, #HDR_HEAD_DIM]
    str     x9, [x19, #CTX_HEAD_DIM]

    // q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_HEAD_DIM]
    mul     x9, x9, x10
    str     x9, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_N_KV_HEADS]
    mul     x9, x9, x10
    str     x9, [x19, #CTX_KV_DIM]

    ldr     w9, [x21, #HDR_VOCAB_SIZE]
    str     x9, [x19, #CTX_VOCAB_SIZE]
    ldr     w9, [x21, #HDR_MAX_SEQ_LEN]
    cbz     x22, .Lmi_use_hdr_seq
    cmp     x22, x9
    b.hi    .Lmi_use_hdr_seq
    mov     x9, x22
.Lmi_use_hdr_seq:
    str     x9, [x19, #CTX_MAX_SEQ]

    ldr     x9, [x21, #HDR_LAYER_STRIDE]
    str     x9, [x19, #CTX_LAYER_STRIDE]
    ldr     w9, [x21, #HDR_HT_MASK]
    str     x9, [x19, #CTX_HT_MASK]
    ldr     w9, [x21, #HDR_EOS_1]
    str     x9, [x19, #CTX_EOS_1]
    ldr     w9, [x21, #HDR_EOS_2]
    str     x9, [x19, #CTX_EOS_2]
    ldr     w9, [x21, #HDR_RMS_EPS]
    str     w9, [x19, #CTX_RMS_EPS]
    ldr     w9, [x21, #HDR_ROPE_THETA]
    str     w9, [x19, #CTX_ROPE_THETA]

    // Resolve pointers into mmap'd .asmbin
    ldr     x9, [x21, #HDR_OFF_TOKENIZER]
    add     x9, x9, x21                 // tok_base
    ldr     x10, [x9, #TOKH_OFF_B2T]
    add     x10, x10, x9
    str     x10, [x19, #CTX_B2T_PTR]
    ldr     x10, [x9, #TOKH_OFF_OFFSETS]
    add     x10, x10, x9
    str     x10, [x19, #CTX_TOK_OFFS_PTR]
    ldr     x10, [x9, #TOKH_OFF_BYTES]
    add     x10, x10, x9
    str     x10, [x19, #CTX_TOK_BYTES_PTR]
    ldr     x10, [x9, #TOKH_OFF_HT]
    add     x10, x10, x9
    str     x10, [x19, #CTX_HT_PTR]

    ldr     x9, [x21, #HDR_OFF_EMBED]
    add     x9, x9, x21
    str     x9, [x19, #CTX_EMB_PTR]
    ldr     x9, [x21, #HDR_OFF_LAYERS]
    add     x9, x9, x21
    str     x9, [x19, #CTX_LAYERS_PTR]
    ldr     x9, [x21, #HDR_OFF_FINAL_NORM]
    add     x9, x9, x21
    str     x9, [x19, #CTX_FINAL_NORM_PTR]

    // Compute arena offsets (relative first, relocated after mmap)
    mov     x24, xzr                    // running offset = 0

    ldr     x9, [x19, #CTX_DIM]
    lsl     x9, x9, #2                  // dim * 4
    ALLOC_BUF CTX_BUF_X, x9
    ALLOC_BUF CTX_BUF_XB, x9

    // buf_q, buf_k, buf_v CONTIGUOUS so Q+K+V execute in ONE fused matmul
    ldr     x9, [x19, #CTX_Q_DIM]
    lsl     x9, x9, #2
    ALLOC_BUF CTX_BUF_Q, x9
    ldr     x9, [x19, #CTX_KV_DIM]
    lsl     x9, x9, #2
    ALLOC_BUF CTX_BUF_K, x9
    ALLOC_BUF CTX_BUF_V, x9

    ldr     x9, [x19, #CTX_Q_DIM]
    lsl     x9, x9, #2
    ALLOC_BUF CTX_BUF_ATT_OUT, x9

    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_MAX_SEQ]
    mul     x9, x9, x10
    lsl     x9, x9, #2                  // n_heads * max_seq * 4
    ALLOC_BUF CTX_BUF_ATT_SCR, x9

    // buf_gate, buf_up CONTIGUOUS so gate+up execute in ONE fused matmul
    ldr     x9, [x19, #CTX_HIDDEN_DIM]
    lsl     x9, x9, #2
    ALLOC_BUF CTX_BUF_GATE, x9
    ALLOC_BUF CTX_BUF_UP, x9

    ldr     x9, [x19, #CTX_VOCAB_SIZE]
    lsl     x9, x9, #2
    ALLOC_BUF CTX_BUF_LOGITS, x9
    ALLOC_BUF CTX_BUF_PROBS, x9

    // Activation Q8_0 buffers (max K = max(dim, q_dim, hidden_dim))
    ldr     x9, [x19, #CTX_HIDDEN_DIM]
    ldr     x10, [x19, #CTX_Q_DIM]
    cmp     x9, x10
    b.hs    .Lmi_kmax_ok
    mov     x9, x10
.Lmi_kmax_ok:
    ALLOC_BUF CTX_BUF_XQ, x9            // max_K int8
    lsr     x10, x9, #3                 // (max_K / 32) * 4
    ALLOC_BUF CTX_BUF_XS, x10

    // RoPE buffers
    ldr     x9, [x19, #CTX_HEAD_DIM]
    lsl     x9, x9, #2                  // (head_dim/2) * 8
    ALLOC_BUF CTX_BUF_INV_FREQ, x9
    lsr     x9, x9, #1                  // (head_dim/2) * 4
    ALLOC_BUF CTX_BUF_COS, x9
    ALLOC_BUF CTX_BUF_SIN, x9

    // Prompt & gen token buffers
    mov     x9, #MAX_PROMPT_TOKENS * 4
    ALLOC_BUF CTX_BUF_PROMPT, x9
    mov     x9, #MAX_GEN_TOKENS * 4
    ALLOC_BUF CTX_BUF_GEN, x9

    // KV-cache: each is n_layers * max_seq * kv_dim * 4 bytes
    ldr     x9, [x19, #CTX_N_LAYERS]
    ldr     x10, [x19, #CTX_MAX_SEQ]
    mul     x9, x9, x10
    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x9, x9, x10
    lsl     x9, x9, #2
    ALLOC_BUF CTX_BUF_K_CACHE, x9
    ALLOC_BUF CTX_BUF_V_CACHE, x9

    add     x24, x24, #63
    and     x24, x24, #-64
    str     x24, [x19, #CTX_ARENA_SIZE]

    // Allocate arena via anonymous mmap
    mov     x0, x24
    bl      sys_mmap_anon
    tst     x0, x0
    b.mi    .Lmi_err_arena
    str     x0, [x19, #CTX_ARENA_BASE]

    // Relocate all 20 CTX_BUF_* offsets -> absolute pointers
    add     x9, x19, #CTX_BUF_X
    mov     x10, #20
.Lmi_reloc_lp:
    ldr     x11, [x9]
    add     x11, x11, x0
    str     x11, [x9]
    add     x9, x9, #8
    subs    x10, x10, #1
    b.ne    .Lmi_reloc_lp

    // Precompute exact FP64 RoPE inverse frequencies
    ldr     x0, [x19, #CTX_BUF_INV_FREQ]
    ldr     x1, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_ROPE_THETA]
    bl      init_rope_freqs

    mov     x0, xzr                     // success!
    b       .Lmi_ret

.Lmi_err_arena:
    mov     x0, x21
    mov     x1, x20
    bl      sys_munmap
    mov     x0, #-4
    b       .Lmi_ret
.Lmi_err_bad_hdr:
    mov     x0, x21
    mov     x1, x20
    bl      sys_munmap
    mov     x0, #-3
    b       .Lmi_ret
.Lmi_err_mmap:
    mov     x0, #-2
    b       .Lmi_ret
.Lmi_err_close:
    mov     x0, x23
    bl      sys_close
.Lmi_err:
    mov     x0, #-1
.Lmi_ret:
    add     sp, sp, #STAT_SIZE
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void model_free(void)
// ----------------------------------------------------------------------------
model_free:
    stp     x30, xzr, [sp, #-16]!
    adr     x9, g_ctx
    ldr     x0, [x9, #CTX_ARENA_BASE]
    cbz     x0, .Lmf_unmap_model
    ldr     x1, [x9, #CTX_ARENA_SIZE]
    bl      sys_munmap
.Lmf_unmap_model:
    adr     x9, g_ctx
    ldr     x0, [x9, #CTX_MMAP_BASE]
    cbz     x0, .Lmf_done
    ldr     x1, [x9, #CTX_MMAP_SIZE]
    bl      sys_munmap
.Lmf_done:
    ldp     x30, xzr, [sp], #16
    ret

// ============================================================================
.section .bss
.balign 64
g_ctx:  .skip CTX_SIZE
