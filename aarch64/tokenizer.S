# ============================================================================
# tokenizer.S - Native AArch64 BPE encoder, UTF-8 decoder and Qwen3 chat template
# Ported one-for-one from shared/tokenizer.asm (zero libc, zero dynamic deps)
# ============================================================================

.include "constants.inc"

.extern g_ctx
.extern sys_write_all
.extern str_len

.section .text

.global tok_encode_bpe
.global tok_build_chat_prompt
.global tok_write_stdout

# ----------------------------------------------------------------------------
# uint64 tok_encode_bpe(const uint8 *text, uint64 len,
#                       uint32 *out_toks, uint64 max_toks)
# x0=text, x1=len, x2=out_toks, x3=max_toks -> x0=n_tokens
# ----------------------------------------------------------------------------
tok_encode_bpe:
    sub     sp, sp, #64
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30, [sp, #48]

    cmp     x1, x3
    b.ls    .Len_ok
    mov     x1, x3
.Len_ok:
    cbz     x1, .Lret_zero

    ldr     x9, =g_ctx
    ldr     x22, [x9, #CTX_B2T_PTR]     // uint32 byte_to_tok[256]
    ldr     x23, [x9, #CTX_HT_PTR]      // MergeEntry[524288]
    ldr     x24, [x9, #CTX_HT_MASK]     // 524287
    mov     x19, x0                     // text
    mov     x20, x1                     // n
    mov     x21, x2                     // out_toks

    // Step 1: map each raw UTF-8 byte -> single-byte base token ID
    mov     x9, #0
.Lmap_lp:
    cmp     x9, x20
    b.hs    .Lbpe_loop
    ldrb    w10, [x19, x9]
    ldr     w10, [x22, x10, lsl #2]
    str     w10, [x21, x9, lsl #2]
    add     x9, x9, #1
    b       .Lmap_lp

    // Step 2: greedy lowest-rank BPE merge loop
.Lbpe_loop:
    cmp     x20, #2
    b.lo    .Ldone

    mvn     w25, wzr                    // best_rank = 0xFFFFFFFF
    mov     x26, #-1                    // best_idx = -1
    mov     w27, #0                     // best_merged = 0
    sub     x28, x20, #1                // limit = n - 1
    mov     x9, #0                      // i = 0
    ldr     x18, =FIB_MULT_64
    ldr     w15, =HT_EMPTY_RANK
.Lscan_lp:
    cmp     x9, x28
    b.hs    .Lscan_done

    // key = ((uint64)toks[i] << 32) | toks[i + 1]
    add     x12, x21, x9, lsl #2
    ldr     w10, [x12]
    ldr     w11, [x12, #4]
    uxtw    x10, w10
    uxtw    x11, w11
    lsl     x10, x10, #32
    orr     x10, x10, x11               // x10 = key

    // slot = (key * FIB_MULT_64) >> 45
    mul     x13, x10, x18
    lsr     x13, x13, #HT_SHIFT
.Lprobe_lp:
    add     x12, x23, x13, lsl #4       // &ht[slot]
    ldr     w14, [x12, #HT_RANK]
    cmp     w14, w15                    // empty rank?
    b.eq    .Lscan_next
    ldr     x16, [x12, #HT_KEY]
    cmp     x16, x10
    b.eq    .Lfound_pair
    add     x13, x13, #1
    and     x13, x13, x24               // (slot + 1) & ht_mask
    b       .Lprobe_lp
.Lfound_pair:
    cmp     w14, w25                    // rank < best_rank?
    b.hs    .Lscan_next
    mov     w25, w14
    mov     x26, x9
    ldr     w27, [x12, #HT_MERGED]
.Lscan_next:
    add     x9, x9, #1
    b       .Lscan_lp
.Lscan_done:
    cmp     x26, #0
    b.lt    .Ldone

    // Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    add     x12, x21, x26, lsl #2
    str     w27, [x12]
    add     x9, x26, #1
    sub     x10, x20, #1
.Lshift_lp:
    cmp     x9, x10
    b.hs    .Lshift_done
    add     x12, x21, x9, lsl #2
    ldr     w11, [x12, #4]
    str     w11, [x12]
    add     x9, x9, #1
    b       .Lshift_lp
.Lshift_done:
    sub     x20, x20, #1
    b       .Lbpe_loop

.Lret_zero:
    mov     x0, #0
    b       .Lexit
.Ldone:
    mov     x0, x20
.Lexit:
    ldp     x19, x20, [sp, #0]
    ldp     x21, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldr     x30, [sp, #48]
    add     sp, sp, #64
    ret

# ----------------------------------------------------------------------------
# uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
#                              uint64 max_toks, int raw_mode, int think_mode)
# x0=prompt, x1=out_toks, x2=max_toks, x3=raw_mode, x4=think_mode -> x0=n
# ----------------------------------------------------------------------------
tok_build_chat_prompt:
    sub     sp, sp, #64
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]

    mov     x19, x0                     // prompt
    mov     x20, x1                     // out_toks
    mov     x21, x2                     // max_toks
    mov     x22, x3                     // raw_mode
    mov     x23, x4                     // think_mode

    mov     x0, x19
    bl      str_len                     // x0 = prompt byte length
    mov     x9, x0                      // saved length

    cbz     x22, .Lchat_mode

    // Raw mode: encode prompt directly without chat tags
    mov     x0, x19
    mov     x1, x9
    mov     x2, x20
    mov     x3, x21
    bl      tok_encode_bpe
    b       .Lchat_done

.Lchat_mode:
    // Prefix: <|im_start|> user \n (3 tokens)
    ldr     w10, =TOK_IM_START
    str     w10, [x20, #0]
    mov     w10, #TOK_USER
    str     w10, [x20, #4]
    mov     w10, #TOK_NL
    str     w10, [x20, #8]

    // Encode user message into out_toks + 3
    mov     x0, x19
    mov     x1, x9
    add     x2, x20, #12
    sub     x3, x21, #16
    csinc   x3, xzr, x3, lt              // clamp to 0 if max_toks < 16 (latent guard)
    bl      tok_encode_bpe
    add     x9, x0, #3                  // current count

    // Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
    add     x10, x20, x9, lsl #2
    ldr     w11, =TOK_IM_END
    str     w11, [x10, #0]
    mov     w11, #TOK_NL
    str     w11, [x10, #4]
    ldr     w11, =TOK_IM_START
    str     w11, [x10, #8]
    ldr     w11, =TOK_ASSISTANT
    str     w11, [x10, #12]
    mov     w11, #TOK_NL
    str     w11, [x10, #16]
    add     x9, x9, #5

    // If think_mode == 0, append empty think block: <think>\n\n</think>\n\n
    cbnz    x23, .Lret_cnt
    add     x10, x20, x9, lsl #2
    ldr     w11, =TOK_THINK_START
    str     w11, [x10, #0]
    mov     w11, #TOK_NL2
    str     w11, [x10, #4]
    ldr     w11, =TOK_THINK_END
    str     w11, [x10, #8]
    mov     w11, #TOK_NL2
    str     w11, [x10, #12]
    add     x9, x9, #4

.Lret_cnt:
    mov     x0, x9
.Lchat_done:
    ldp     x19, x20, [sp, #0]
    ldp     x21, x22, [sp, #16]
    ldp     x23, x30, [sp, #32]
    add     sp, sp, #64
    ret

# ----------------------------------------------------------------------------
# void tok_write_stdout(uint32 token_id)
# x0=token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1)
# ----------------------------------------------------------------------------
tok_write_stdout:
    ldr     x9, =g_ctx
    ldr     x10, [x9, #CTX_VOCAB_SIZE]
    cmp     x0, x10
    b.hs    .Lwr_ret
    ldr     x11, [x9, #CTX_TOK_OFFS_PTR]
    add     x12, x11, x0, lsl #2
    ldr     w13, [x12]                  // start offset
    ldr     w14, [x12, #4]              // end offset
    uxtw    x13, w13
    uxtw    x14, w14
    sub     x14, x14, x13               // byte length
    cbz     x14, .Lwr_ret
    ldr     x15, [x9, #CTX_TOK_BYTES_PTR]
    add     x1, x15, x13
    mov     x0, #1                      // stdout
    mov     x2, x14
    b       sys_write_all               // tail call
.Lwr_ret:
    ret
