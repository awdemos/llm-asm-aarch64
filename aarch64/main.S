// ============================================================================
// main.S — Pure AArch64 Linux ELF entrypoint (_start), CLI & Generation Loop
// Port of 01-qwen3-inference/main.asm. Zero libc, zero libm, zero dyn libs.
// ============================================================================

.include "constants.inc"

.extern g_ctx
.extern sys_openat_wr
.extern sys_close
.extern sys_write_all
.extern sys_clock_ns
.extern sys_exit_group
.extern str_len
.extern str_eq
.extern parse_u64
.extern parse_f32
.extern write_cstr
.extern write_u64
.extern write_f64_2dp

.extern argmax_f32
.extern sample_top_p
.extern tp_init
.extern tp_shutdown
.extern tok_build_chat_prompt
.extern tok_write_stdout
.extern model_init
.extern model_free
.extern transformer_forward

.section .text

.global _start

_start:
    // Linux AArch64 initial stack: [sp] = argc, [sp+8] = argv[0], ...
    ldr     x19, [sp]                   // argc
    add     x20, sp, #8                 // argv

    // Initialize default CLI options
    adr     x9, opt_model
    str     xzr, [x9]
    adr     x9, opt_prompt
    adr     x10, def_prompt
    str     x10, [x9]
    adr     x9, opt_max_tok
    mov     x10, #128
    str     x10, [x9]
    adr     x9, opt_threads
    mov     x10, #32
    str     x10, [x9]
    adr     x9, opt_ctx_len
    mov     x10, #2048
    str     x10, [x9]
    adr     x9, opt_think
    str     wzr, [x9]
    adr     x9, opt_raw
    str     wzr, [x9]
    adr     x9, opt_chat
    str     wzr, [x9]
    adr     x9, opt_has_prompt
    str     wzr, [x9]
    adr     x9, opt_print_toks
    str     wzr, [x9]
    adr     x9, g_chat_pos
    str     xzr, [x9]
    adr     x9, opt_tokens_csv
    str     xzr, [x9]
    adr     x9, opt_dump_logits
    str     xzr, [x9]
    adr     x9, opt_temp
    str     wzr, [x9]                   // 0.0f = greedy argmax
    movz    w10, #0x3333
    movk    w10, #0x3F73, lsl #16       // 0.95f
    adr     x9, opt_topp
    str     w10, [x9]
    adr     x9, opt_rng
    mov     x10, #42
    str     x10, [x9]

    // Parse argv[1 .. argc-1]
    mov     x21, #1
.Larg_lp:
    cmp     x21, x19
    b.hs    .Largs_done

    ldr     x22, [x20, x21, lsl #3]     // arg = argv[rbx]

    // -m <model_path>
    mov     x0, x22
    adr     x1, flg_m
    bl      str_eq
    cbz     w0, .Lchk_p
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x9, [x20, x21, lsl #3]
    adr     x10, opt_model
    str     x9, [x10]
    b       .Larg_next

.Lchk_p:
    mov     x0, x22
    adr     x1, flg_p
    bl      str_eq
    cbz     w0, .Lchk_n
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x9, [x20, x21, lsl #3]
    adr     x10, opt_prompt
    str     x9, [x10]
    mov     w9, #1
    adr     x10, opt_has_prompt
    str     w9, [x10]
    b       .Larg_next

.Lchk_n:
    mov     x0, x22
    adr     x1, flg_n
    bl      str_eq
    cbz     w0, .Lchk_t
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_u64
    adr     x9, opt_max_tok
    str     x0, [x9]
    b       .Larg_next

.Lchk_t:
    mov     x0, x22
    adr     x1, flg_t
    bl      str_eq
    cbz     w0, .Lchk_c
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_u64
    adr     x9, opt_threads
    str     x0, [x9]
    b       .Larg_next

.Lchk_c:
    mov     x0, x22
    adr     x1, flg_c
    bl      str_eq
    cbz     w0, .Lchk_think
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_u64
    adr     x9, opt_ctx_len
    str     x0, [x9]
    b       .Larg_next

.Lchk_think:
    mov     x0, x22
    adr     x1, flg_think
    bl      str_eq
    cbz     w0, .Lchk_raw
    mov     w9, #1
    adr     x10, opt_think
    str     w9, [x10]
    b       .Larg_next

.Lchk_raw:
    mov     x0, x22
    adr     x1, flg_raw
    bl      str_eq
    cbz     w0, .Lchk_tokens
    mov     w9, #1
    adr     x10, opt_raw
    str     w9, [x10]
    b       .Larg_next

.Lchk_tokens:
    mov     x0, x22
    adr     x1, flg_tokens
    bl      str_eq
    cbz     w0, .Lchk_temp
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x9, [x20, x21, lsl #3]
    adr     x10, opt_tokens_csv
    str     x9, [x10]
    b       .Larg_next

.Lchk_temp:
    mov     x0, x22
    adr     x1, flg_temp
    bl      str_eq
    cbz     w0, .Lchk_topp
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_f32
    adr     x9, opt_temp
    str     s0, [x9]
    b       .Larg_next

.Lchk_topp:
    mov     x0, x22
    adr     x1, flg_topp
    bl      str_eq
    cbz     w0, .Lchk_seed
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_f32
    adr     x9, opt_topp
    str     s0, [x9]
    b       .Larg_next

.Lchk_seed:
    mov     x0, x22
    adr     x1, flg_seed
    bl      str_eq
    cbz     w0, .Lchk_dump
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_u64
    cbnz    x0, .Lstore_seed
    mov     x0, #1                      // xorshift64* state must be non-zero
.Lstore_seed:
    adr     x9, opt_rng
    str     x0, [x9]
    b       .Larg_next

.Lchk_dump:
    mov     x0, x22
    adr     x1, flg_dump
    bl      str_eq
    cbz     w0, .Lchk_ptoks
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x9, [x20, x21, lsl #3]
    adr     x10, opt_dump_logits
    str     x9, [x10]
    b       .Larg_next

.Lchk_ptoks:
    mov     x0, x22
    adr     x1, flg_ptoks
    bl      str_eq
    cbz     w0, .Lchk_chat
    mov     w9, #1
    adr     x10, opt_print_toks
    str     w9, [x10]
    b       .Larg_next

.Lchk_chat:
    mov     x0, x22
    adr     x1, flg_chat
    bl      str_eq
    cbz     w0, .Lchk_help
    mov     w9, #1
    adr     x10, opt_chat
    str     w9, [x10]
    b       .Larg_next

.Lchk_help:
    mov     x0, x22
    adr     x1, flg_h
    bl      str_eq
    cbnz    w0, .Lusage
    mov     x0, x22
    adr     x1, flg_help
    bl      str_eq
    cbnz    w0, .Lusage

.Larg_next:
    add     x21, x21, #1
    b       .Larg_lp

.Largs_done:
    adr     x9, opt_model
    ldr     x0, [x9]
    cbz     x0, .Lusage

    // Load & mmap model
    adr     x9, opt_ctx_len
    ldr     x1, [x9]
    bl      model_init
    tst     x0, x0
    b.mi    .Lerr_model

    // Start thread pool
    adr     x9, opt_threads
    ldr     x0, [x9]
    bl      tp_init

    adr     x24, g_ctx
    adr     x9, opt_chat
    ldr     w9, [x9]
    cbnz    w9, .Lenter_chat

    // ========================================================================
    // SINGLE-SHOT MODE
    // ========================================================================
    adr     x9, opt_tokens_csv
    ldr     x9, [x9]
    cbnz    x9, .Lparse_csv_toks

    adr     x9, opt_prompt
    ldr     x0, [x9]
    ldr     x1, [x24, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    adr     x9, opt_raw
    ldr     w3, [x9]
    adr     x9, opt_think
    ldr     w4, [x9]
    bl      tok_build_chat_prompt
    mov     x19, x0                     // x19 = n_prompt
    b       .Lhave_prompt

.Lparse_csv_toks:
    mov     x1, x9                      // csv string ptr
    ldr     x2, [x24, #CTX_BUF_PROMPT]  // out
    mov     x12, xzr                    // count
.Lcsv_lp:
    ldrb    w9, [x1]
    cbz     w9, .Lhave_prompt_csv
    cmp     x12, #MAX_PROMPT_TOKENS
    b.hs    .Lhave_prompt_csv
    mov     x8, xzr
.Lcsv_num:
    ldrb    w10, [x1]
    sub     w10, w10, #'0'
    cmp     w10, #9
    b.hi    .Lcsv_sep
    mov     x11, #10
    mul     x8, x8, x11
    add     x8, x8, x10
    add     x1, x1, #1
    b       .Lcsv_num
.Lcsv_sep:
    str     w8, [x2, x12, lsl #2]
    add     x12, x12, #1
    ldrb    w9, [x1]
    cmp     w9, #','
    b.ne    .Lcsv_chk_end
    add     x1, x1, #1
    b       .Lcsv_lp
.Lcsv_chk_end:
    ldrb    w9, [x1]
    cbz     w9, .Lhave_prompt_csv
    add     x1, x1, #1
    b       .Lcsv_lp
.Lhave_prompt_csv:
    mov     x19, x12

.Lhave_prompt:
    cbz     x19, .Lerr_prompt
    mov     x0, x19
    bl      run_tokens
    b       .Lshutdown

    // ========================================================================
    // INTERACTIVE MULTI-TURN CHAT MODE (--chat)
    // ========================================================================
.Lenter_chat:
    mov     x0, #2
    adr     x1, msg_chat_help
    bl      write_cstr

    // If user also passed -p "...", run it as Turn 1 and keep its KV-cache
    adr     x9, opt_has_prompt
    ldr     w9, [x9]
    cbz     w9, .Lchat_loop
    adr     x9, opt_prompt
    ldr     x0, [x9]
    ldr     x1, [x24, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    adr     x9, opt_raw
    ldr     w3, [x9]
    adr     x9, opt_think
    ldr     w4, [x9]
    bl      tok_build_chat_prompt
    cbz     x0, .Lchat_loop
    mov     x19, x0
    bl      run_tokens

.Lchat_loop:
    mov     x0, #2
    adr     x1, msg_chat_prompt
    bl      write_cstr

    adr     x0, g_line_buf
    mov     x1, #4096
    bl      read_stdin_line
    tst     x0, x0
    b.mi    .Lshutdown                  // EOF / Ctrl-D

    // Trim leading spaces/tabs
    adr     x25, g_line_buf
.Ltrim_lead:
    ldrb    w9, [x25]
    cmp     w9, #' '
    b.eq    .Ladv_lead
    cmp     w9, #9
    b.eq    .Ladv_lead
    b       .Ltrim_tail
.Ladv_lead:
    add     x25, x25, #1
    b       .Ltrim_lead

.Ltrim_tail:
    mov     x0, x25
    bl      str_len
    cbz     x0, .Lchat_loop             // empty line
    add     x9, x25, x0
    sub     x9, x9, #1                  // rcx = end
.Ltt_lp:
    cmp     x9, x25
    b.lo    .Lchk_chat_cmd
    ldrb    w10, [x9]
    cmp     w10, #' '
    b.eq    .Ltt_chop
    cmp     w10, #9
    b.eq    .Ltt_chop
    b       .Lchk_chat_cmd
.Ltt_chop:
    strb    wzr, [x9]
    sub     x9, x9, #1
    b       .Ltt_lp

.Lchk_chat_cmd:
    // /quit, /exit, exit
    mov     x0, x25
    adr     x1, cmd_quit
    bl      str_eq
    cbnz    w0, .Lshutdown

    mov     x0, x25
    adr     x1, cmd_exit_slash
    bl      str_eq
    cbnz    w0, .Lshutdown

    mov     x0, x25
    adr     x1, cmd_exit
    bl      str_eq
    cbnz    w0, .Lshutdown

    // /clear, /new, /reset
    mov     x0, x25
    adr     x1, cmd_clear
    bl      str_eq
    cbnz    w0, .Ldo_clear

    mov     x0, x25
    adr     x1, cmd_new
    bl      str_eq
    cbnz    w0, .Ldo_clear

    mov     x0, x25
    adr     x1, cmd_reset
    bl      str_eq
    cbnz    w0, .Ldo_clear

    // /think
    mov     x0, x25
    adr     x1, cmd_think
    bl      str_eq
    cbz     w0, .Lchk_cmd_nothink
    mov     w9, #1
    adr     x10, opt_think
    str     w9, [x10]
    mov     x0, #2
    adr     x1, msg_think_on
    bl      write_cstr
    b       .Lchat_loop

.Lchk_cmd_nothink:
    mov     x0, x25
    adr     x1, cmd_nothink
    bl      str_eq
    cbz     w0, .Lchat_infer
    mov     w9, #0
    adr     x10, opt_think
    str     w9, [x10]
    mov     x0, #2
    adr     x1, msg_think_off
    bl      write_cstr
    b       .Lchat_loop

.Ldo_clear:
    adr     x9, g_chat_pos
    str     xzr, [x9]
    mov     x0, #2
    adr     x1, msg_chat_cleared
    bl      write_cstr
    mov     x0, #2
    ldr     x1, [x24, #CTX_MAX_SEQ]
    bl      write_u64
    mov     x0, #2
    adr     x1, msg_close_nl
    bl      write_cstr
    b       .Lchat_loop

.Lchat_infer:
    mov     x0, x25
    ldr     x1, [x24, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    adr     x9, opt_raw
    ldr     w3, [x9]
    adr     x9, opt_think
    ldr     w4, [x9]
    bl      tok_build_chat_prompt
    cbz     x0, .Lchat_loop
    bl      run_tokens
    b       .Lchat_loop

.Lshutdown:
    bl      tp_shutdown
    bl      model_free
    mov     x0, xzr
    bl      sys_exit_group

.Lusage:
    mov     x0, #2
    adr     x1, msg_usage
    bl      write_cstr
    mov     x0, #1
    bl      sys_exit_group

.Lerr_model:
    mov     x0, #2
    adr     x1, msg_err_model
    bl      write_cstr
    mov     x0, #2
    bl      sys_exit_group

.Lerr_prompt:
    mov     x0, #2
    adr     x1, msg_err_prompt
    bl      write_cstr
    mov     x0, #3
    bl      sys_exit_group

// ============================================================================
// void run_tokens(x0 = n_prompt)
// Runs prefill (from g_chat_pos) + streaming decode + optional KV-cache close
// x19 = n_prompt, x20 = i, x21 = pos, x22 = next_tok, x23 = n_gen, x24 = g_ctx
// ============================================================================
run_tokens:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    sub     sp, sp, #16                 // [sp] = last_tok_unfed (dword)

    mov     x19, x0                     // n_prompt
    adr     x24, g_ctx

    // Multi-turn KV-cache bounds check (chat mode only)
    adr     x9, opt_chat
    ldr     w9, [x9]
    cbz     w9, .Lctx_room_ok
    adr     x9, g_chat_pos
    ldr     x9, [x9]
    cbz     x9, .Lctx_room_ok
    add     x10, x9, x19
    add     x10, x10, #64
    ldr     x11, [x24, #CTX_MAX_SEQ]
    cmp     x10, x11
    b.lo    .Lctx_room_ok
    adr     x9, g_chat_pos
    str     xzr, [x9]
    mov     x0, #2
    adr     x1, msg_ctx_full
    bl      write_cstr
.Lctx_room_ok:
    ldr     x9, [x24, #CTX_MAX_SEQ]
    cmp     x19, x9
    b.ls    .Lprompt_len_ok
    mov     x19, x9
.Lprompt_len_ok:

    // Print PROMPT_TOKENS if requested
    adr     x9, opt_print_toks
    ldr     w9, [x9]
    cbz     w9, .Ldo_prefill
    mov     x0, #2
    adr     x1, msg_ptoks
    bl      write_cstr
    ldr     x0, [x24, #CTX_BUF_PROMPT]
    mov     x1, x19
    bl      write_tok_csv_stderr

    // ========================================================================
    // PREFILL PHASE
    // ========================================================================
.Ldo_prefill:
    bl      sys_clock_ns
    adr     x9, tm_prefill_start
    str     x0, [x9]

    adr     x9, g_chat_pos
    ldr     x21, [x9]                   // pos = g_chat_pos
    mov     x20, xzr                    // i = 0
    ldr     x22, [x24, #CTX_BUF_PROMPT]
.Lprefill_lp:
    cmp     x20, x19
    b.hs    .Lprefill_done
    ldr     w0, [x22, x20, lsl #2]      // token_id
    mov     x1, x21                     // pos
    add     x9, x20, #1
    cmp     x9, x19
    cset    w2, eq                      // compute_logits = (i == n_prompt - 1)
    bl      transformer_forward
    add     x20, x20, #1
    add     x21, x21, #1
    b       .Lprefill_lp

.Lprefill_done:
    bl      sys_clock_ns
    adr     x9, tm_prefill_end
    str     x0, [x9]

    // Optional: dump raw float32 logits after prefill
    adr     x9, opt_dump_logits
    ldr     x0, [x9]
    cbz     x0, .Lsample_first
    bl      sys_openat_wr
    tst     x0, x0
    b.mi    .Lsample_first
    mov     x25, x0                     // dump fd
    mov     w0, w25
    ldr     x1, [x24, #CTX_BUF_LOGITS]
    ldr     x2, [x24, #CTX_VOCAB_SIZE]
    lsl     x2, x2, #2
    bl      sys_write_all
    mov     x0, x25
    bl      sys_close

    // Sample first generated token from prefill logits
.Lsample_first:
    bl      pick_next_token
    mov     x22, x0                     // x22 = next_tok

    // ========================================================================
    // DECODE PHASE
    // ========================================================================
    bl      sys_clock_ns
    adr     x9, tm_decode_start
    str     x0, [x9]

    str     wzr, [sp]                   // last_tok_unfed = 0
    mov     x23, xzr                    // n_gen = 0
    adr     x9, opt_max_tok
    ldr     x20, [x9]                   // max_tok
.Ldecode_lp:
    cmp     x23, x20
    b.hs    .Ldecode_done
    // Stop on EOS (<|im_end|> or <|endoftext|>)
    ldr     x9, [x24, #CTX_EOS_1]
    cmp     x22, x9
    b.eq    .Ldecode_done
    ldr     x9, [x24, #CTX_EOS_2]
    cmp     x22, x9
    b.eq    .Ldecode_done

    // Record & stream token to stdout immediately
    ldr     x9, [x24, #CTX_BUF_GEN]
    str     w22, [x9, x23, lsl #2]
    add     x23, x23, #1

    mov     x0, x22
    bl      tok_write_stdout

    // Check if we reached max_tok or max_seq
    cmp     x23, x20
    b.hs    .Ldecode_done_unfed
    ldr     x9, [x24, #CTX_MAX_SEQ]
    cmp     x21, x9
    b.hs    .Ldecode_done

    // Forward pass for generated token at position x21
    mov     x0, x22
    mov     x1, x21
    mov     x2, #1                      // compute_logits = 1
    bl      transformer_forward
    add     x21, x21, #1

    bl      pick_next_token
    mov     x22, x0
    b       .Ldecode_lp

.Ldecode_done_unfed:
    mov     w9, #1
    str     w9, [sp]
.Ldecode_done:
    bl      sys_clock_ns
    adr     x9, tm_decode_end
    str     x0, [x9]

    // Trailing newline on stdout
    mov     x0, #1
    adr     x1, msg_nl
    mov     x2, #1
    bl      sys_write_all

    // In --chat mode, close assistant turn in KV-cache with <|im_end|> + \n
    adr     x9, opt_chat
    ldr     w9, [x9]
    cbz     w9, .Lafter_kv_close

    ldr     w9, [sp]
    cbz     w9, .Lclose_eot
    ldr     x9, [x24, #CTX_MAX_SEQ]
    cmp     x21, x9
    b.hs    .Lsave_chat_pos
    mov     x0, x22
    mov     x1, x21
    mov     x2, xzr
    bl      transformer_forward
    add     x21, x21, #1

.Lclose_eot:
    adr     x9, opt_raw
    ldr     w9, [x9]
    cbnz    w9, .Lsave_chat_pos
    add     x9, x21, #2
    ldr     x10, [x24, #CTX_MAX_SEQ]
    cmp     x9, x10
    b.hs    .Lsave_chat_pos
    LDIMM32 w0, TOK_IM_END
    mov     x1, x21
    mov     x2, xzr
    bl      transformer_forward
    add     x21, x21, #1
    LDIMM32 w0, TOK_NL
    mov     x1, x21
    mov     x2, xzr
    bl      transformer_forward
    add     x21, x21, #1
.Lsave_chat_pos:
    adr     x9, g_chat_pos
    str     x21, [x9]
.Lafter_kv_close:

    // Print GEN_TOKENS if requested
    adr     x9, opt_print_toks
    ldr     w9, [x9]
    cbz     w9, .Lprint_stats
    mov     x0, #2
    adr     x1, msg_gtoks
    bl      write_cstr
    ldr     x0, [x24, #CTX_BUF_GEN]
    mov     x1, x23
    bl      write_tok_csv_stderr

    // Print performance summary to stderr
.Lprint_stats:
    // Prefill stats
    mov     x0, #2
    adr     x1, msg_prefill
    bl      write_cstr
    mov     x0, #2
    mov     x1, x19
    bl      write_u64
    mov     x0, #2
    adr     x1, msg_in
    bl      write_cstr

    adr     x9, tm_prefill_end
    ldr     x9, [x9]
    adr     x10, tm_prefill_start
    ldr     x10, [x10]
    sub     x9, x9, x10
    cbnz    x9, .Lpf_nz
    mov     x9, #1
.Lpf_nz:
    scvtf   d0, x9                      // dt_ns
    adr     x10, d_1e6
    ldr     d1, [x10]
    fdiv    d1, d0, d1                  // ms
    adr     x10, tm_tmp
    str     d0, [x10]
    mov     x0, #2
    fmov    d0, d1
    bl      write_f64_2dp
    mov     x0, #2
    adr     x1, msg_ms_open
    bl      write_cstr
    scvtf   d0, x19
    adr     x10, d_1e9
    ldr     d1, [x10]
    fmul    d0, d0, d1
    adr     x10, tm_tmp
    ldr     d1, [x10]
    fdiv    d0, d0, d1                  // tok/s
    mov     x0, #2
    bl      write_f64_2dp
    mov     x0, #2
    adr     x1, msg_tps_end
    bl      write_cstr

    // Decode stats
    mov     x0, #2
    adr     x1, msg_decode
    bl      write_cstr
    mov     x0, #2
    mov     x1, x23
    bl      write_u64
    mov     x0, #2
    adr     x1, msg_in
    bl      write_cstr

    adr     x9, tm_decode_end
    ldr     x9, [x9]
    adr     x10, tm_decode_start
    ldr     x10, [x10]
    sub     x9, x9, x10
    cbnz    x9, .Ldec_nz
    mov     x9, #1
.Ldec_nz:
    scvtf   d0, x9                      // dt_ns
    adr     x10, tm_tmp
    str     d0, [x10]
    adr     x10, d_1e6
    ldr     d1, [x10]
    fdiv    d0, d0, d1                  // ms
    mov     x0, #2
    bl      write_f64_2dp
    mov     x0, #2
    adr     x1, msg_ms_open
    bl      write_cstr
    mov     x9, x23
    cmp     x9, #1
    b.ls    .Ldec_cnt_ok
    sub     x9, x9, #1                  // exact number of decode forward passes
.Ldec_cnt_ok:
    scvtf   d0, x9
    adr     x10, d_1e9
    ldr     d1, [x10]
    fmul    d0, d0, d1
    adr     x10, tm_tmp
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #2
    bl      write_f64_2dp
    mov     x0, #2
    adr     x1, msg_tps_thr
    bl      write_cstr
    mov     x0, #2
    adr     x9, opt_threads
    ldr     x1, [x9]
    bl      write_u64

    adr     x9, opt_chat
    ldr     w9, [x9]
    cbz     w9, .Lstats_close_single
    mov     x0, #2
    adr     x1, msg_ctx_lbl
    bl      write_cstr
    mov     x0, #2
    mov     x1, x21
    bl      write_u64
    mov     x0, #2
    adr     x1, msg_slash
    bl      write_cstr
    mov     x0, #2
    ldr     x1, [x24, #CTX_MAX_SEQ]
    bl      write_u64
    mov     x0, #2
    adr     x1, msg_nl
    mov     x2, #1
    bl      sys_write_all
    b       .Lrt_done

.Lstats_close_single:
    mov     x0, #2
    adr     x1, msg_close_nl
    bl      write_cstr

.Lrt_done:
    add     sp, sp, #16
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ----------------------------------------------------------------------------
// int64 read_stdin_line(x0=buf, x1=max_len) -> x0 = len >= 0, or -1 on EOF
// ----------------------------------------------------------------------------
read_stdin_line:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x30, [sp, #16]
    sub     sp, sp, #16
    mov     x19, x0                     // buf
    sub     x20, x1, #1                 // max_len - 1
    mov     x21, xzr                    // len
.Lrd_lp:
    mov     x0, xzr                     // fd = 0 (stdin)
    mov     x1, sp
    mov     x2, #1
    mov     x8, #SYS_read
    svc     #0
    cmn     x0, #4                      // EINTR
    b.eq    .Lrd_lp
    cmp     x0, #0
    b.le    .Lrd_eof
    ldrb    w9, [sp]
    cmp     w9, #10                     // '\n'
    b.eq    .Lrd_done
    cmp     w9, #13                     // '\r'
    b.eq    .Lrd_lp
    cmp     x21, x20
    b.hs    .Lrd_lp
    strb    w9, [x19, x21]
    add     x21, x21, #1
    b       .Lrd_lp
.Lrd_eof:
    cbnz    x21, .Lrd_done
    mov     x0, #-1
    b       .Lrd_ret
.Lrd_done:
    strb    wzr, [x19, x21]
    mov     x0, x21
.Lrd_ret:
    add     sp, sp, #16
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// uint64 pick_next_token(void) -> x0
// Greedy argmax when opt_temp <= 0.0f, else temperature + top-p sampling.
// ----------------------------------------------------------------------------
pick_next_token:
    adr     x9, g_ctx
    adr     x10, opt_temp
    ldr     s0, [x10]
    fmov    s1, wzr
    fcmp    s0, s1
    b.gt    .Lpn_sample
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_VOCAB_SIZE]
    b       argmax_f32
.Lpn_sample:
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_BUF_PROBS]
    ldr     x2, [x9, #CTX_VOCAB_SIZE]
    adr     x10, opt_topp
    ldr     s1, [x10]
    adr     x3, opt_rng
    b       sample_top_p

// ----------------------------------------------------------------------------
// void write_tok_csv_stderr(x0=toks, x1=count)
// ----------------------------------------------------------------------------
write_tok_csv_stderr:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0                     // toks
    mov     x20, x1                     // count
    mov     x21, xzr                    // i
.Lwt_lp:
    cmp     x21, x20
    b.hs    .Lwt_done
    cbz     x21, .Lwt_num
    mov     x0, #2
    adr     x1, msg_comma
    mov     x2, #1
    bl      sys_write_all
.Lwt_num:
    mov     x0, #2
    ldr     w1, [x19, x21, lsl #2]
    bl      write_u64
    add     x21, x21, #1
    b       .Lwt_lp
.Lwt_done:
    mov     x0, #2
    adr     x1, msg_nl
    mov     x2, #1
    bl      sys_write_all
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
.section .rodata
.balign 8
d_1e6:          .xword 0x412E848000000000   // 1000000.0
d_1e9:          .xword 0x41CDCD6500000000   // 1000000000.0

flg_m:          .asciz "-m"
flg_p:          .asciz "-p"
flg_n:          .asciz "-n"
flg_t:          .asciz "-t"
flg_c:          .asciz "-c"
flg_think:      .asciz "--think"
flg_raw:        .asciz "--raw"
flg_tokens:     .asciz "--tokens"
flg_temp:       .asciz "--temp"
flg_topp:       .asciz "--topp"
flg_seed:       .asciz "--seed"
flg_dump:       .asciz "--dump-logits"
flg_ptoks:      .asciz "--print-tokens"
flg_chat:       .asciz "--chat"
flg_h:          .asciz "-h"
flg_help:       .asciz "--help"

cmd_quit:       .asciz "/quit"
cmd_exit_slash: .asciz "/exit"
cmd_exit:       .asciz "exit"
cmd_clear:      .asciz "/clear"
cmd_new:        .asciz "/new"
cmd_reset:      .asciz "/reset"
cmd_think:      .asciz "/think"
cmd_nothink:    .asciz "/nothink"

def_prompt:     .asciz "Hello!"
msg_nl:         .byte 10
msg_comma:      .byte 44
msg_slash:      .asciz "/"
msg_ptoks:      .asciz "PROMPT_TOKENS:"
msg_gtoks:      .asciz "GEN_TOKENS:"
msg_prefill:    .asciz "[asm-llm] prefill: "
msg_decode:     .asciz "[asm-llm] decode : "
msg_in:         .asciz " tok in "
msg_ms_open:    .asciz " ms ("
msg_tps_end:    .ascii " tok/s)\n"
                .byte 0
msg_tps_thr:    .asciz " tok/s, threads="
msg_ctx_lbl:    .asciz ") ctx="
msg_close_nl:   .ascii ")\n"
                .byte 0
msg_chat_help:  .ascii "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)\n"
                .byte 0
msg_chat_prompt: .ascii "\nasm-llm> "
                .byte 0
msg_chat_cleared: .asciz "[chat] history cleared (ctx=0/"
msg_ctx_full:   .ascii "[chat] context full, resetting KV-cache\n"
                .byte 0
msg_think_on:   .ascii "[mode] think=1\n"
                .byte 0
msg_think_off:  .ascii "[mode] think=0\n"
                .byte 0
msg_err_model:  .ascii "error: failed to load .asmbin model\n"
                .byte 0
msg_err_prompt: .ascii "error: empty prompt\n"
                .byte 0
msg_usage:
    .ascii "asm-llm-aarch64 (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)\n"
    .ascii "Usage: asm-llm -m <model.asmbin> [options]\n"
    .ascii "  -m <path>            Path to .asmbin model (required)\n"
    .ascii "  -p <prompt>          Prompt text (default: Hello!)\n"
    .ascii "  -n <max_tokens>      Max generated tokens (default: 128)\n"
    .ascii "  -t <threads>         Thread count (default: 32)\n"
    .ascii "  -c <ctx_len>         Max context / KV cache length (default: 2048)\n"
    .ascii "  --chat               Interactive multi-turn chat (preserves KV-cache)\n"
    .ascii "  --think              Enable Qwen3 <think> reasoning mode\n"
    .ascii "  --raw                Do not wrap prompt in Qwen3 chat template\n"
    .ascii "  --tokens <csv>       Pass exact comma-separated token IDs\n"
    .ascii "  --temp <float>       Temperature (0.0 = greedy, default: 0.0)\n"
    .ascii "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)\n"
    .ascii "  --seed <uint>        PRNG seed for sampling (default: 42)\n"
    .ascii "  --dump-logits <path> Dump float32 prefill logits to file\n"
    .ascii "  --print-tokens       Print prompt & generated token IDs to stderr\n"
    .byte 0

.section .bss
.balign 8
opt_model:        .skip 8
opt_prompt:       .skip 8
opt_max_tok:      .skip 8
opt_threads:      .skip 8
opt_ctx_len:      .skip 8
opt_tokens_csv:   .skip 8
opt_dump_logits:  .skip 8
opt_rng:          .skip 8
g_chat_pos:       .skip 8
opt_temp:         .skip 4
opt_topp:         .skip 4
opt_think:        .skip 4
opt_raw:          .skip 4
opt_chat:         .skip 4
opt_has_prompt:   .skip 4
opt_print_toks:   .skip 4
tm_prefill_start: .skip 8
tm_prefill_end:   .skip 8
tm_decode_start:  .skip 8
tm_decode_end:    .skip 8
tm_tmp:           .skip 8
g_line_buf:       .skip 4096
