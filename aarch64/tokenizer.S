// ============================================================================
// tokenizer.S — Pure AArch64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
// Port of shared/tokenizer.asm. Uses the pre-built Fibonacci-hashed
// open-addressing merge table directly from the mmap'd .asmbin file.
// ============================================================================

.include "constants.inc"

.extern g_ctx
.extern sys_write_all
.extern str_len

// Load a 32-bit immediate that may need movz+movk
.macro LDIMM32 reg, val
    movz    \reg, #((\val) & 0xFFFF)
    .if ((\val) >> 16) != 0
    movk    \reg, #(((\val) >> 16) & 0xFFFF), lsl #16
    .endif
.endm

.section .text

.global tok_encode_bpe
.global tok_build_chat_prompt
.global tok_write_stdout

// ----------------------------------------------------------------------------
// uint64 tok_encode_bpe(x0=text, x1=len, x2=out_toks, x3=max_toks) -> x0
// ----------------------------------------------------------------------------
tok_encode_bpe:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]

    cmp     x1, x3
    b.ls    .Lte_len_ok
    mov     x1, x3
.Lte_len_ok:
    cbz     x1, .Lte_ret_zero

    adr     x9, g_ctx
    ldr     x21, [x9, #CTX_B2T_PTR]     // uint32 byte_to_tok[256]
    ldr     x22, [x9, #CTX_HT_PTR]      // MergeEntry[524288]
    ldr     x23, [x9, #CTX_HT_MASK]     // 524287
    mov     x19, x2                     // out_toks
    mov     x20, x1                     // n = len
    mov     x24, x0                     // text

    // Step 1: map each raw UTF-8 byte -> single-byte base token ID
    mov     x8, xzr
.Lte_map_lp:
    cmp     x8, x20
    b.hs    .Lte_bpe_loop
    ldrb    w9, [x24, x8]
    ldr     w9, [x21, w9, uxtw #2]
    str     w9, [x19, x8, lsl #2]
    add     x8, x8, #1
    b       .Lte_map_lp

    // Step 2: Greedy lowest-rank BPE merge loop
.Lte_bpe_loop:
    cmp     x20, #2
    b.lo    .Lte_done

    mov     w25, #-1                    // best_rank = 0xFFFFFFFF
    mov     x26, #-1                    // best_idx = -1
    mov     w27, wzr                    // best_merged = 0

    sub     x11, x20, #1                // limit = n - 1
    mov     x8, xzr                     // i = 0
    movz    x10, #0x7C15
    movk    x10, #0x7F4A, lsl #16
    movk    x10, #0x79B9, lsl #32
    movk    x10, #0x9E37, lsl #48       // FIB_MULT_64
.Lte_scan_lp:
    cmp     x8, x11
    b.hs    .Lte_scan_done

    // key = ((uint64)toks[i] << 32) | toks[i + 1]
    add     x14, x19, x8, lsl #2
    ldr     w12, [x14]
    ldr     w13, [x14, #4]
    orr     x12, x13, x12, lsl #32      // x12 = key

    // slot = (key * FIB_MULT_64) >> 45
    mul     x13, x12, x10
    lsr     x13, x13, #HT_SHIFT

.Lte_probe_lp:
    add     x14, x22, x13, lsl #4       // &ht[slot]
    ldr     w15, [x14, #HT_RANK]
    cmp     w15, #-1                    // HT_EMPTY_RANK
    b.eq    .Lte_scan_next              // empty slot -> pair not in merge table
    ldr     x16, [x14, #HT_KEY]
    cmp     x16, x12
    b.eq    .Lte_found_pair
    add     x13, x13, #1
    and     x13, x13, x23               // (slot + 1) & ht_mask
    b       .Lte_probe_lp

.Lte_found_pair:
    cmp     w15, w25                    // rank < best_rank?
    b.hs    .Lte_scan_next
    mov     w25, w15
    mov     x26, x8
    ldr     w27, [x14, #HT_MERGED]

.Lte_scan_next:
    add     x8, x8, #1
    b       .Lte_scan_lp

.Lte_scan_done:
    cmp     x26, #0
    b.lt    .Lte_done                   // no mergeable pair found!

    // Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    str     w27, [x19, x26, lsl #2]
    add     x8, x26, #1
    sub     x9, x20, #1
.Lte_shift_lp:
    cmp     x8, x9
    b.hs    .Lte_shift_done
    add     x14, x19, x8, lsl #2
    ldr     w12, [x14, #4]
    str     w12, [x14]
    add     x8, x8, #1
    b       .Lte_shift_lp
.Lte_shift_done:
    sub     x20, x20, #1
    b       .Lte_bpe_loop

.Lte_ret_zero:
    mov     x0, xzr
    b       .Lte_exit
.Lte_done:
    mov     x0, x20
.Lte_exit:
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// uint64 tok_build_chat_prompt(x0=prompt, x1=out_toks, x2=max_toks,
//                              x3=raw_mode, x4=think_mode) -> x0 = n_tokens
// ----------------------------------------------------------------------------
tok_build_chat_prompt:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]

    mov     x19, x0                     // prompt
    mov     x20, x1                     // out_toks
    mov     x21, x2                     // max_toks
    mov     x22, x3                     // raw_mode
    mov     x23, x4                     // think_mode

    mov     x0, x19
    bl      str_len                     // x0 = prompt byte length

    cbnz    x22, .Ltb_raw

    // Prefix: <|im_start|> user \n  (3 tokens)
    LDIMM32 w9, TOK_IM_START
    str     w9, [x20]
    LDIMM32 w9, TOK_USER
    str     w9, [x20, #4]
    LDIMM32 w9, TOK_NL
    str     w9, [x20, #8]

    // Encode user message into out_toks + 3
    mov     x1, x0                      // len
    mov     x0, x19
    add     x2, x20, #12
    sub     x3, x21, #16
    bl      tok_encode_bpe
    add     x8, x0, #3                  // current count

    // Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
    add     x10, x20, x8, lsl #2
    LDIMM32 w9, TOK_IM_END
    str     w9, [x10]
    LDIMM32 w9, TOK_NL
    str     w9, [x10, #4]
    LDIMM32 w9, TOK_IM_START
    str     w9, [x10, #8]
    LDIMM32 w9, TOK_ASSISTANT
    str     w9, [x10, #12]
    LDIMM32 w9, TOK_NL
    str     w9, [x10, #16]
    add     x8, x8, #5

    // If think_mode == 0, append empty think block (4 tokens)
    cbnz    x23, .Ltb_ret_cnt
    LDIMM32 w9, TOK_THINK_START
    str     w9, [x10, #20]
    LDIMM32 w9, TOK_NL2
    str     w9, [x10, #24]
    LDIMM32 w9, TOK_THINK_END
    str     w9, [x10, #28]
    LDIMM32 w9, TOK_NL2
    str     w9, [x10, #32]
    add     x8, x8, #4

.Ltb_ret_cnt:
    mov     x0, x8
    b       .Ltb_done

.Ltb_raw:
    // Raw mode: encode prompt directly without chat tags
    mov     x1, x0                      // len
    mov     x0, x19
    mov     x2, x20
    mov     x3, x21
    bl      tok_encode_bpe

.Ltb_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// void tok_write_stdout(x0 = token_id)
// Writes raw UTF-8 token bytes directly to stdout (fd=1).
// ----------------------------------------------------------------------------
tok_write_stdout:
    adr     x9, g_ctx
    ldr     x10, [x9, #CTX_VOCAB_SIZE]
    cmp     x0, x10
    b.hs    .Ltw_ret
    ldr     x10, [x9, #CTX_TOK_OFFS_PTR]
    add     x10, x10, x0, lsl #2
    ldr     w11, [x10]                  // start offset
    ldr     w12, [x10, #4]              // end offset
    sub     x12, x12, x11               // byte length
    cbz     x12, .Ltw_ret
    ldr     x10, [x9, #CTX_TOK_BYTES_PTR]
    add     x1, x10, x11                // buf ptr
    mov     x0, #1                      // stdout
    mov     x2, x12                     // len
    b       sys_write_all               // tail call!
.Ltw_ret:
    ret
