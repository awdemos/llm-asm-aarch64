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
.ifdef BARE_METAL
    // Bare-metal: x0 = model base in physical RAM, x1 = size, x2 = max_seq_override
    mov     x21, x0                     // mmap_base
    mov     x20, x1                     // file size
    mov     x22, x2                     // max_seq_override
.else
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
.endif
.Lmi_verify:
    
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
.ifndef BARE_METAL
.Lmi_err_mmap:
    mov     x0, #-2
    b       .Lmi_ret
.Lmi_err_close:
    mov     x0, x23
    bl      sys_close
.Lmi_err:
    mov     x0, #-1
.endif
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

// ----------------------------------------------------------------------------
// void transformer_forward(x0=token_id, x1=pos, x2=compute_logits)
// Stack locals (same layout as x86):
//   [sp+0]=pos [sp+8]=compute_logits [sp+16]=layer_idx
//   [sp+24]=in_norm [sp+32]=q_norm [sp+40]=k_norm [sp+48]=post_norm
//   [sp+56]=q_proj [sp+64]=k_proj [sp+72]=v_proj [sp+80]=o_proj
//   [sp+88]=gate_proj [sp+96]=up_proj [sp+104]=down_proj
//   [sp+112]=att_scale(f32) [sp+116]=gqa_ratio(u32) [sp+120]=layer_kv_base
// ----------------------------------------------------------------------------
.macro ALIGN64R reg
    add     \reg, \reg, #63
    and     \reg, \reg, #-64
.endm

.section .text
.global transformer_forward
.global gqa_attn_range

transformer_forward:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30, [sp, #48]
    sub     sp, sp, #128

    str     x1, [sp, #0]                // pos
    str     x2, [sp, #8]                // compute_logits
    mov     w24, w0                     // token_id (zero-extended)
    adr     x19, g_ctx

    // att_scale = 1.0f / sqrt(head_dim); gqa_ratio = n_heads / n_kv_heads
    ldr     x9, [x19, #CTX_HEAD_DIM]
    scvtf   s0, x9
    fsqrt   s0, s0
    ldr     s1, t_one
    fdiv    s1, s1, s0
    str     s1, [sp, #112]
    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_N_KV_HEADS]
    udiv    x9, x9, x10
    str     w9, [sp, #116]

    // 1. Embedding lookup: dequantize row token_id into buf_x
    ldr     x9, [x19, #CTX_DIM]
    ldr     w10, [x19, #CTX_SCALE_SHIFT]
    lsr     x11, x9, x10
    add     x11, x11, x9                // emb_row_stride = dim + (dim >> scale_shift)
    mul     x24, x24, x11
    ldr     x9, [x19, #CTX_EMB_PTR]
    add     x0, x24, x9
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_DIM]
    bl      dequant_row_q8_0

    // 2. RoPE cos/sin tables once for this position (reused by all layers)
    ldr     x0, [x19, #CTX_BUF_COS]
    ldr     x1, [x19, #CTX_BUF_SIN]
    ldr     x2, [x19, #CTX_BUF_INV_FREQ]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    lsr     x3, x3, #1                  // half_dim
    ldr     x4, [sp, #0]                // pos
    bl      compute_rope_cs

    // 3. Transformer layer loop
    str     xzr, [sp, #16]
.Ltf_layer_lp:
    ldr     x9, [sp, #16]
    ldr     x10, [x19, #CTX_N_LAYERS]
    cmp     x9, x10
    b.hs    .Ltf_layers_done

    ldr     x10, [x19, #CTX_LAYER_STRIDE]
    mul     x9, x9, x10
    ldr     x10, [x19, #CTX_LAYERS_PTR]
    add     x9, x9, x10                 // layer base

    str     x9, [sp, #24]               // in_norm
    ldr     x10, [x19, #CTX_DIM]
    lsl     x10, x10, #2
    add     x9, x9, x10
    str     x9, [sp, #32]               // q_norm
    ldr     x10, [x19, #CTX_HEAD_DIM]
    lsl     x10, x10, #2
    add     x9, x9, x10
    str     x9, [sp, #40]               // k_norm
    add     x9, x9, x10
    str     x9, [sp, #48]               // post_norm
    ldr     x10, [x19, #CTX_DIM]
    lsl     x10, x10, #2
    add     x9, x9, x10

    // row_stride(K) = K + (K >> scale_shift)
    ldr     w10, [x19, #CTX_SCALE_SHIFT]
    ldr     x20, [x19, #CTX_DIM]
    lsr     x11, x20, x10
    add     x20, x20, x11               // x20 = dim_stride

    ALIGN64R x9
    str     x9, [sp, #56]               // q_proj [q_dim, dim]
    ldr     x10, [x19, #CTX_Q_DIM]
    mul     x10, x10, x20
    add     x9, x9, x10

    ALIGN64R x9
    str     x9, [sp, #64]               // k_proj [kv_dim, dim]
    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x10, x10, x20
    add     x9, x9, x10

    ALIGN64R x9
    str     x9, [sp, #72]               // v_proj [kv_dim, dim]
    add     x9, x9, x10

    ALIGN64R x9
    str     x9, [sp, #80]               // o_proj [dim, q_dim]
    ldr     w10, [x19, #CTX_SCALE_SHIFT]
    ldr     x21, [x19, #CTX_Q_DIM]
    lsr     x11, x21, x10
    add     x21, x21, x11               // q_dim_stride
    ldr     x10, [x19, #CTX_DIM]
    mul     x21, x21, x10
    add     x9, x9, x21

    ALIGN64R x9
    str     x9, [sp, #88]               // gate_proj [hidden_dim, dim]
    ldr     x10, [x19, #CTX_HIDDEN_DIM]
    mul     x10, x10, x20
    add     x9, x9, x10

    ALIGN64R x9
    str     x9, [sp, #96]               // up_proj [hidden_dim, dim]
    add     x9, x9, x10

    ALIGN64R x9
    str     x9, [sp, #104]              // down_proj [dim, hidden_dim]

    // 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm)
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #24]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2

    // 3b. Fused Q+K+V projection in ONE parallel matmul
    ldr     x0, [sp, #56]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_Q]
    ldr     x3, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_KV_DIM]
    add     x3, x3, x9
    add     x3, x3, x9                  // M = q_dim + 2*kv_dim
    ldr     x4, [x19, #CTX_DIM]         // K = dim
    bl      tp_matmul_q8_0

    // 3c. Qwen3 QK-Norm (per head over head_dim, in-place)
    ldr     x20, [x19, #CTX_BUF_Q]
    ldr     x21, [x19, #CTX_N_HEADS]
    ldr     x22, [x19, #CTX_HEAD_DIM]
    lsl     x22, x22, #2                // head_bytes
.Ltf_qnorm_lp:
    mov     x0, x20
    mov     x1, x20
    ldr     x2, [sp, #32]               // q_norm
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2
    add     x20, x20, x22
    subs    x21, x21, #1
    b.ne    .Ltf_qnorm_lp

    ldr     x20, [x19, #CTX_BUF_K]
    ldr     x21, [x19, #CTX_N_KV_HEADS]
.Ltf_knorm_lp:
    mov     x0, x20
    mov     x1, x20
    ldr     x2, [sp, #40]               // k_norm
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2
    add     x20, x20, x22
    subs    x21, x21, #1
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

    // 3e. Store K, V at contiguous cache[l, kv_h, pos, head_dim]
    ldr     x9, [sp, #16]               // l
    ldr     x10, [x19, #CTX_MAX_SEQ]
    mul     x9, x9, x10
    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x9, x9, x10
    lsl     x9, x9, #2
    str     x9, [sp, #120]              // layer_kv_base_bytes

    ldr     x22, [x19, #CTX_HEAD_DIM]
    lsl     x22, x22, #2                // head_bytes
    ldr     x23, [x19, #CTX_MAX_SEQ]
    mul     x23, x23, x22               // kv_head_stride = max_seq * head_bytes
    ldr     x10, [sp, #0]               // pos
    mul     x10, x10, x22               // pos_off
    add     x9, x9, x10                 // layer_kv_base + pos_off

    ldr     x0, [x19, #CTX_BUF_K_CACHE]
    add     x0, x0, x9
    ldr     x2, [x19, #CTX_BUF_V_CACHE]
    add     x2, x2, x9
    ldr     x1, [x19, #CTX_BUF_K]
    ldr     x8, [x19, #CTX_BUF_V]
    ldr     x20, [x19, #CTX_N_KV_HEADS]
.Ltf_kv_head_lp:
    mov     x9, xzr
.Ltf_kv_copy_lp:
    cmp     x9, x22
    b.hs    .Ltf_kv_head_next
    ldr     q0, [x1, x9]
    ldr     q1, [x8, x9]
    str     q0, [x0, x9]
    str     q1, [x2, x9]
    add     x9, x9, #16
    b       .Ltf_kv_copy_lp
.Ltf_kv_head_next:
    add     x1, x1, x22
    add     x8, x8, x22
    add     x0, x0, x23
    add     x2, x2, x23
    subs    x20, x20, #1
    b.ne    .Ltf_kv_head_lp

    // 3f. Parallel GQA attention over heads h = 0 .. n_heads-1
    ldr     x0, [sp, #120]              // layer_kv_base
    ldr     x1, [sp, #0]                // pos
    ldr     w9, [sp, #116]              // gqa_ratio (upper 32 bits)
    lsl     x9, x9, #32
    ldr     w10, [sp, #112]             // att_scale float32 bits (lower 32)
    orr     x9, x9, x10
    mov     x2, x9
    ldr     x3, [x19, #CTX_N_HEADS]
    bl      tp_gqa_attn

    // 3g. Output projection + residual: buf_x += o_proj @ buf_att_out
    ldr     x0, [sp, #80]               // o_proj
    ldr     x1, [x19, #CTX_BUF_ATT_OUT]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_Q_DIM]
    bl      tp_matmul_q8_0

    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_avx2

    // 3h. Post-attention RMSNorm + SwiGLU MLP + residual
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #48]               // post_norm
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2

    // Fused gate_proj + up_proj in ONE parallel matmul
    ldr     x0, [sp, #88]               // gate_proj
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_GATE]
    ldr     x3, [x19, #CTX_HIDDEN_DIM]
    add     x3, x3, x3                  // M = 2 * hidden_dim
    ldr     x4, [x19, #CTX_DIM]         // K = dim
    bl      tp_matmul_q8_0

    // SwiGLU: buf_gate = silu(buf_gate) * buf_up
    ldr     x0, [x19, #CTX_BUF_GATE]
    ldr     x1, [x19, #CTX_BUF_UP]
    ldr     x2, [x19, #CTX_HIDDEN_DIM]
    bl      silu_mul_avx2

    // down_proj + residual
    ldr     x0, [sp, #104]              // down_proj
    ldr     x1, [x19, #CTX_BUF_GATE]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_HIDDEN_DIM]
    bl      tp_matmul_q8_0

    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_avx2

    ldr     x9, [sp, #16]
    add     x9, x9, #1
    str     x9, [sp, #16]
    b       .Ltf_layer_lp

.Ltf_layers_done:
    ldr     x9, [sp, #8]
    cbz     x9, .Ltf_done

    // 4. Final RMSNorm + tied LM-head projection -> buf_logits
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2

    ldr     x0, [x19, #CTX_EMB_PTR]     // tied embeddings!
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_BUF_LOGITS]
    ldr     x3, [x19, #CTX_VOCAB_SIZE]
    ldr     x4, [x19, #CTX_DIM]
    bl      tp_matmul_q8_0

.Ltf_done:
    add     sp, sp, #128
    ldr     x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ----------------------------------------------------------------------------
// void gqa_attn_range(x0=layer_kv_base, x1=pos, x2=scale_gqa_packed,
//                     x3=h0, x4=h1)
// x2 = (gqa_ratio << 32) | att_scale_bits
// Thread-safe parallel GQA attention over contiguous cache[l, kv_h, pos, hd].
// Locals: [sp+0]=layer_kv_base [sp+8]=pos [sp+16]=att_scale(f32)
//         [sp+20]=gqa_ratio(u32) [sp+24]=h1 [sp+32]=kv_head_stride
// ----------------------------------------------------------------------------
gqa_attn_range:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    str     x30, [sp, #64]
    sub     sp, sp, #48

    str     x0, [sp, #0]                // layer_kv_base
    str     x1, [sp, #8]                // pos
    str     w2, [sp, #16]               // att_scale bits
    lsr     x9, x2, #32
    str     w9, [sp, #20]               // gqa_ratio
    str     x4, [sp, #24]               // h1

    adr     x19, g_ctx
    ldr     x21, [x19, #CTX_HEAD_DIM]
    lsl     x21, x21, #2                // head_bytes (step per t, contiguous!)
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x9, x9, x21
    str     x9, [sp, #32]               // kv_head_stride

    mov     x20, x3                     // h = h0
.Lga_h_lp:
    ldr     x9, [sp, #24]
    cmp     x20, x9
    b.hs    .Lga_h_done

    // kv_h = h / gqa_ratio; x22 = layer_kv_base + kv_h * kv_head_stride
    ldr     w9, [sp, #20]
    udiv    x10, x20, x9
    ldr     x11, [sp, #32]
    mul     x10, x10, x11
    ldr     x11, [sp, #0]
    add     x22, x10, x11

    // q_head = buf_q + h * head_bytes
    mul     x10, x20, x21
    ldr     x23, [x19, #CTX_BUF_Q]
    add     x23, x23, x10

    // Private score buffer scr_h = buf_att_scr + h * max_seq * 4
    ldr     x10, [x19, #CTX_MAX_SEQ]
    mul     x10, x20, x10
    lsl     x10, x10, #2
    ldr     x26, [x19, #CTX_BUF_ATT_SCR]
    add     x26, x26, x10

    // Scores[0..pos]: dot(q_head, k_cache[l, kv_h, t]) * att_scale
    ldr     x24, [x19, #CTX_BUF_K_CACHE]
    add     x24, x24, x22
    mov     x25, xzr                    // t = 0
.Lga_sc_lp:
    ldr     x9, [sp, #8]
    cmp     x25, x9
    b.hi    .Lga_sc_done
    mov     x0, x23                     // q_head
    mov     x1, x24                     // k_vec
    ldr     x2, [x19, #CTX_HEAD_DIM]
    bl      dot_f32_avx2
    ldr     s1, [sp, #16]
    fmul    s0, s0, s1                  // * att_scale
    str     s0, [x26, x25, lsl #2]
    add     x24, x24, x21               // contiguous +head_bytes!
    add     x25, x25, #1
    b       .Lga_sc_lp

.Lga_sc_done:
    mov     x0, x26
    ldr     x1, [sp, #8]
    add     x1, x1, #1
    bl      softmax_avx2

    // Zero att_head = buf_att_out + h * head_bytes
    mul     x10, x20, x21
    ldr     x23, [x19, #CTX_BUF_ATT_OUT]
    add     x23, x23, x10
    movi    v0.4s, #0
    mov     x9, xzr
.Lga_z_lp:
    cmp     x9, x21
    b.hs    .Lga_v_acc
    str     q0, [x23, x9]
    add     x9, x9, #16
    b       .Lga_z_lp

.Lga_v_acc:
    // Weighted sum of V: att_head += probs[t] * v_cache[l, kv_h, t]
    ldr     x24, [x19, #CTX_BUF_V_CACHE]
    add     x24, x24, x22
    mov     x25, xzr
.Lga_v_lp:
    ldr     x9, [sp, #8]
    cmp     x25, x9
    b.hi    .Lga_h_next
    ldr     s0, [x26, x25, lsl #2]      // prob[t]
    mov     x0, x23                     // att_head
    mov     x1, x24                     // v_vec
    ldr     x2, [x19, #CTX_HEAD_DIM]
    bl      saxpy_f32_avx2
    add     x24, x24, x21               // contiguous +head_bytes!
    add     x25, x25, #1
    b       .Lga_v_lp

.Lga_h_next:
    add     x20, x20, #1
    b       .Lga_h_lp

.Lga_h_done:
    add     sp, sp, #48
    ldr     x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// ============================================================================
.section .rodata
.balign 4
t_one:  .word 0x3F800000                // 1.0f
