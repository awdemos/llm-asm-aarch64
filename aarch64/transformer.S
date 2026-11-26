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

.global g_ctx
.global model_init
.global model_free

.macro ALIGN64 reg
    add     \reg, \reg, #63
    bic     \reg, \reg, #63
.endm

# ALLOC_BUF offset-in-g_ctx, size-register
# x19 = &g_ctx, x25 = running arena offset, x26 = scratch
.macro ALLOC_BUF off, sz
    ALIGN64 x25
    add     x26, x19, #(\off)
    str     x25, [x26]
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

.ltorg

.section .rodata
.balign 8
.Lmsg_open:  .asciz "model_init: open/fstat failed\n"
.Lmsg_mmap:  .asciz "model_init: mmap failed\n"
.Lmsg_hdr:   .asciz "model_init: bad .asmbin header\n"
.Lmsg_arena: .asciz "model_init: arena mmap failed\n"

.section .bss
.balign 64
g_ctx:  .skip CTX_SIZE
