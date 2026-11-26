# ============================================================================
# main.S - Native AArch64 NEON Linux ELF entrypoint (_start), CLI & generation
# Zero libc, zero libm, zero dynamic libraries.
# Ported from 01-qwen3-inference/main.asm (FAST_Q8=1).
# ============================================================================

.include "constants.inc"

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

.global _start

# x22 = current argument, x19 = argc, x20 = argv, x21 = index
.macro TRY_FLAG target, flag
    mov     x0, x22
    ldr     x1, =\flag
    bl      str_eq
    cbz     w0, \target
.endm

.macro NEXT_ARG
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .usage
    ldr     x0, [x20, x21, lsl #3]
.endm

.section .text

_start:
    // AArch64 process entry: [sp]=argc, [sp+8]=argv[0], ...
    ldr     x19, [sp]
    add     x20, sp, #8                 // argv array
    mov     x21, #1                     // argv index

    // Defaults
    ldr     x9, =opt_model
    str     xzr, [x9]
    ldr     x9, =def_prompt
    ldr     x10, =opt_prompt
    str     x9, [x10]
    ldr     x9, =opt_max_tok
    mov     x10, #128
    str     x10, [x9]
    ldr     x9, =opt_threads
    mov     x10, #32
    str     x10, [x9]
    ldr     x9, =opt_ctx_len
    mov     x10, #2048
    str     x10, [x9]
    ldr     x9, =opt_think
    str     wzr, [x9]
    ldr     x9, =opt_raw
    str     wzr, [x9]
    ldr     x9, =opt_chat
    str     wzr, [x9]
    ldr     x9, =opt_has_prompt
    str     wzr, [x9]
    ldr     x9, =opt_print_toks
    str     wzr, [x9]
    ldr     x9, =g_chat_pos
    str     xzr, [x9]
    ldr     x9, =opt_tokens_csv
    str     xzr, [x9]
    ldr     x9, =opt_dump_logits
    str     xzr, [x9]
    ldr     x9, =opt_temp
    str     wzr, [x9]
    ldr     x9, =opt_topp
    ldr     w10, =0x3F733333             // 0.95f
    str     w10, [x9]
    ldr     x9, =opt_rng
    mov     x10, #42
    str     x10, [x9]

.arg_lp:
    cmp     x21, x19
    b.hs    .args_done
    ldr     x22, [x20, x21, lsl #3]

    TRY_FLAG .chk_p, flg_m
    NEXT_ARG
    ldr     x9, =opt_model
    str     x0, [x9]
    b       .arg_next
.chk_p:
    TRY_FLAG .chk_n, flg_p
    NEXT_ARG
    ldr     x9, =opt_prompt
    str     x0, [x9]
    ldr     x9, =opt_has_prompt
    mov     w10, #1
    str     w10, [x9]
    b       .arg_next
.chk_n:
    TRY_FLAG .chk_t, flg_n
    NEXT_ARG
    bl      parse_u64
    ldr     x9, =opt_max_tok
    str     x0, [x9]
    b       .arg_next
.chk_t:
    TRY_FLAG .chk_c, flg_t
    NEXT_ARG
    bl      parse_u64
    ldr     x9, =opt_threads
    str     x0, [x9]
    b       .arg_next
.chk_c:
    TRY_FLAG .chk_think, flg_c
    NEXT_ARG
    bl      parse_u64
    ldr     x9, =opt_ctx_len
    str     x0, [x9]
    b       .arg_next
.chk_think:
    TRY_FLAG .chk_raw, flg_think
    ldr     x9, =opt_think
    mov     w10, #1
    str     w10, [x9]
    b       .arg_next
.chk_raw:
    TRY_FLAG .chk_tokens, flg_raw
    ldr     x9, =opt_raw
    mov     w10, #1
    str     w10, [x9]
    b       .arg_next
.chk_tokens:
    TRY_FLAG .chk_temp, flg_tokens
    NEXT_ARG
    ldr     x9, =opt_tokens_csv
    str     x0, [x9]
    b       .arg_next
.chk_temp:
    TRY_FLAG .chk_topp, flg_temp
    NEXT_ARG
    bl      parse_f32
    ldr     x9, =opt_temp
    str     s0, [x9]
    b       .arg_next
.chk_topp:
    TRY_FLAG .chk_seed, flg_topp
    NEXT_ARG
    bl      parse_f32
    ldr     x9, =opt_topp
    str     s0, [x9]
    b       .arg_next
.chk_seed:
    TRY_FLAG .chk_dump, flg_seed
    NEXT_ARG
    bl      parse_u64
    cbnz    x0, .store_seed
    mov     x0, #1                      // xorshift64* state must be non-zero
.store_seed:
    ldr     x9, =opt_rng
    str     x0, [x9]
    b       .arg_next
.chk_dump:
    TRY_FLAG .chk_ptoks, flg_dump
    NEXT_ARG
    ldr     x9, =opt_dump_logits
    str     x0, [x9]
    b       .arg_next
.chk_ptoks:
    TRY_FLAG .chk_chat, flg_ptoks
    ldr     x9, =opt_print_toks
    mov     w10, #1
    str     w10, [x9]
    b       .arg_next
.chk_chat:
    TRY_FLAG .chk_help, flg_chat
    ldr     x9, =opt_chat
    mov     w10, #1
    str     w10, [x9]
    b       .arg_next
.chk_help:
    TRY_FLAG .unknown_arg, flg_h
    b       .usage
.unknown_arg:
    TRY_FLAG .arg_next, flg_help
    b       .usage

.arg_next:
    add     x21, x21, #1
    b       .arg_lp

.args_done:
    ldr     x9, =opt_model
    ldr     x0, [x9]
    cbz     x0, .usage
    ldr     x9, =opt_ctx_len
    ldr     x1, [x9]
    bl      model_init
    cmp     x0, #0
    b.lt    .err_model
    ldr     x19, =g_ctx
    ldr     x9, =opt_threads
    ldr     x0, [x9]
    bl      tp_init

    ldr     x9, =opt_chat
    ldr     w9, [x9]
    cbnz    w9, .enter_chat

    // --------------------------- single-shot ---------------------------
    ldr     x9, =opt_tokens_csv
    ldr     x9, [x9]
    cbnz    x9, .parse_csv_toks
    ldr     x9, =opt_prompt
    ldr     x0, [x9]
    ldr     x1, [x19, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    ldr     x9, =opt_raw
    ldr     w3, [x9]
    ldr     x9, =opt_think
    ldr     w4, [x9]
    bl      tok_build_chat_prompt
    mov     x11, x0
    b       .have_prompt

.parse_csv_toks:
    mov     x9, x19
    ldr     x10, [x19, #CTX_BUF_PROMPT]
    mov     x11, #0
.csv_lp:
    ldrb    w12, [x9]
    cbz     w12, .have_prompt
    cmp     x11, #MAX_PROMPT_TOKENS
    b.hs    .have_prompt
    mov     x13, #0
.csv_num:
    ldrb    w12, [x9]
    sub     w12, w12, #48
    cmp     w12, #9
    b.hi    .csv_sep
    mov     x14, #10
    mul     x13, x13, x14
    add     x13, x13, x12
    add     x9, x9, #1
    b       .csv_num
.csv_sep:
    str     w13, [x10, x11, lsl #2]
    add     x11, x11, #1
    ldrb    w12, [x9]
    cmp     w12, #44
    b.ne    .csv_chk_end
    add     x9, x9, #1
    b       .csv_lp
.csv_chk_end:
    cbnz    w12, .csv_skip
    b       .have_prompt
.csv_skip:
    add     x9, x9, #1
    b       .csv_lp

.have_prompt:
    cbz     x11, .err_prompt
    mov     x0, x11
    bl      run_tokens
    b       .shutdown

    // --------------------------- chat mode ---------------------------
.enter_chat:
    mov     x0, #2
    ldr     x1, =msg_chat_help
    bl      write_cstr
    ldr     x9, =opt_has_prompt
    ldr     w9, [x9]
    cbz     w9, .chat_loop
    ldr     x9, =opt_prompt
    ldr     x0, [x9]
    ldr     x1, [x19, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    ldr     x9, =opt_raw
    ldr     w3, [x9]
    ldr     x9, =opt_think
    ldr     w4, [x9]
    bl      tok_build_chat_prompt
    cbz     x0, .chat_loop
    bl      run_tokens

.chat_loop:
    mov     x0, #2
    ldr     x1, =msg_chat_prompt
    bl      write_cstr
    ldr     x0, =g_line_buf
    mov     x1, #4096
    bl      read_stdin_line
    cmp     x0, #0
    b.lt    .shutdown

    ldr     x22, =g_line_buf
.trim_lead:
    ldrb    w9, [x22]
    cmp     w9, #32
    b.eq    .adv_lead
    cmp     w9, #9
    b.eq    .adv_lead
    b       .trim_tail
.adv_lead:
    add     x22, x22, #1
    b       .trim_lead
.trim_tail:
    mov     x0, x22
    bl      str_len
    cbz     x0, .chat_loop
    add     x13, x22, x0
    sub     x13, x13, #1
.tt_lp:
    cmp     x13, x22
    b.lo    .chk_chat_cmd
    ldrb    w9, [x13]
    cmp     w9, #32
    b.eq    .tt_chop
    cmp     w9, #9
    b.eq    .tt_chop
    b       .chk_chat_cmd
.tt_chop:
    strb    wzr, [x13]
    sub     x13, x13, #1
    b       .tt_lp

.chk_chat_cmd:
    mov     x0, x22
    ldr     x1, =cmd_quit
    bl      str_eq
    cbnz    w0, .shutdown
    mov     x0, x22
    ldr     x1, =cmd_exit_slash
    bl      str_eq
    cbnz    w0, .shutdown
    mov     x0, x22
    ldr     x1, =cmd_exit
    bl      str_eq
    cbnz    w0, .shutdown
    mov     x0, x22
    ldr     x1, =cmd_clear
    bl      str_eq
    cbnz    w0, .do_clear
    mov     x0, x22
    ldr     x1, =cmd_new
    bl      str_eq
    cbnz    w0, .do_clear
    mov     x0, x22
    ldr     x1, =cmd_reset
    bl      str_eq
    cbnz    w0, .do_clear
    mov     x0, x22
    ldr     x1, =cmd_think
    bl      str_eq
    cbz     w0, .chk_cmd_nothink
    ldr     x9, =opt_think
    mov     w10, #1
    str     w10, [x9]
    mov     x0, #2
    ldr     x1, =msg_think_on
    bl      write_cstr
    b       .chat_loop
.chk_cmd_nothink:
    mov     x0, x22
    ldr     x1, =cmd_nothink
    bl      str_eq
    cbz     w0, .chk_unknown_slash
    ldr     x9, =opt_think
    str     wzr, [x9]
    mov     x0, #2
    ldr     x1, =msg_think_off
    bl      write_cstr
    b       .chat_loop
.chk_unknown_slash:
    ldrb    w10, [x22]
    cmp     w10, #47                       // '/'
    b.ne     .chat_infer
    mov     x0, #2
    ldr     x1, =msg_unknown_cmd
    bl      write_cstr
    b       .chat_loop
.do_clear:
    ldr     x9, =g_chat_pos
    str     xzr, [x9]
    mov     x0, #2
    ldr     x1, =msg_chat_cleared
    bl      write_cstr
    mov     x0, #2
    ldr     x1, [x19, #CTX_MAX_SEQ]
    bl      write_u64
    mov     x0, #2
    ldr     x1, =msg_close_nl
    bl      write_cstr
    b       .chat_loop
.chat_infer:
    mov     x0, x22
    ldr     x1, [x19, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    ldr     x9, =opt_raw
    ldr     w3, [x9]
    ldr     x9, =opt_think
    ldr     w4, [x9]
    bl      tok_build_chat_prompt
    cbz     x0, .chat_loop
    bl      run_tokens
    b       .chat_loop

.shutdown:
    bl      tp_shutdown
    bl      model_free
    mov     x0, #0
    bl      sys_exit_group

.usage:
    mov     x0, #2
    ldr     x1, =msg_usage
    bl      write_cstr
    mov     x0, #1
    bl      sys_exit_group

.err_model:
    mov     x0, #2
    ldr     x1, =msg_err_model
    bl      write_cstr
    mov     x0, #2
    bl      sys_exit_group

.err_prompt:
    mov     x0, #2
    ldr     x1, =msg_err_prompt
    bl      write_cstr
    mov     x0, #3
    bl      sys_exit_group

# ----------------------------------------------------------------------------
# void run_tokens(uint64 n_prompt)
# x0 = n_prompt
# ----------------------------------------------------------------------------
run_tokens:
    sub     sp, sp, #112
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]

    mov     x20, x0                     // n_prompt
    ldr     x19, =g_ctx

    // Multi-turn KV-cache bounds check
    ldr     x9, =opt_chat
    ldr     w9, [x9]
    cbz     w9, .ctx_room_ok
    ldr     x10, =g_chat_pos
    ldr     x9, [x10]
    cbz     x9, .ctx_room_ok
    add     x11, x9, x20
    add     x11, x11, #64
    ldr     x12, [x19, #CTX_MAX_SEQ]
    cmp     x11, x12
    b.lo    .ctx_room_ok
    str     xzr, [x10]
    mov     x0, #2
    ldr     x1, =msg_ctx_full
    bl      write_cstr
.ctx_room_ok:
    ldr     x9, [x19, #CTX_MAX_SEQ]
    cmp     x20, x9
    b.ls    .prompt_len_ok
    mov     x20, x9
.prompt_len_ok:

    ldr     x9, =opt_print_toks
    ldr     w9, [x9]
    cbz     w9, .do_prefill
    mov     x0, #2
    ldr     x1, =msg_ptoks
    bl      write_cstr
    ldr     x0, [x19, #CTX_BUF_PROMPT]
    mov     x1, x20
    bl      write_tok_csv_stderr

.do_prefill:
    bl      sys_clock_ns
    ldr     x9, =tm_prefill_start
    str     x0, [x9]
    ldr     x10, =g_chat_pos
    ldr     x21, [x10]                  // pos
    mov     x22, #0                     // i
    ldr     x23, [x19, #CTX_BUF_PROMPT]
.prefill_lp:
    cmp     x22, x20
    b.hs    .prefill_done
    ldr     w0, [x23, x22, lsl #2]
    mov     x1, x21
    add     x9, x22, #1
    mov     w2, #0
    cmp     x9, x20
    cset    w2, eq
    bl      transformer_forward
    add     x22, x22, #1
    add     x21, x21, #1
    b       .prefill_lp
.prefill_done:
    bl      sys_clock_ns
    ldr     x9, =tm_prefill_end
    str     x0, [x9]

    ldr     x9, =opt_dump_logits
    ldr     x9, [x9]
    cbz     x9, .sample_first
    mov     x0, x9
    bl      sys_openat_wr
    cmp     x0, #0
    b.lt    .sample_first
    mov     x24, x0
    mov     x0, x24
    ldr     x1, [x19, #CTX_BUF_LOGITS]
    ldr     x2, [x19, #CTX_VOCAB_SIZE]
    lsl     x2, x2, #2
    bl      sys_write_all
    mov     x0, x24
    bl      sys_close

.sample_first:
    bl      pick_next_token
    mov     x23, x0                     // next_tok

    bl      sys_clock_ns
    ldr     x9, =tm_decode_start
    str     x0, [x9]

    mov     x26, #0                     // last_tok_unfed
    mov     x24, #0                     // n_gen
    ldr     x9, =opt_max_tok
    ldr     x25, [x9]
.decode_lp:
    cmp     x24, x25
    b.hs    .decode_done
    ldr     x9, [x19, #CTX_EOS_1]
    cmp     x23, x9
    b.eq    .decode_done
    ldr     x9, [x19, #CTX_EOS_2]
    cmp     x23, x9
    b.eq    .decode_done

    ldr     x9, [x19, #CTX_BUF_GEN]
    str     w23, [x9, x24, lsl #2]
    add     x24, x24, #1
    mov     x0, x23
    bl      tok_write_stdout

    cmp     x24, x25
    b.hs    .decode_done_unfed
    ldr     x9, [x19, #CTX_MAX_SEQ]
    cmp     x21, x9
    b.hs    .decode_done
    mov     x0, x23
    mov     x1, x21
    mov     x2, #1
    bl      transformer_forward
    add     x21, x21, #1
    bl      pick_next_token
    mov     x23, x0
    b       .decode_lp
.decode_done_unfed:
    mov     x26, #1
.decode_done:
    bl      sys_clock_ns
    ldr     x9, =tm_decode_end
    str     x0, [x9]

    mov     x0, #1
    ldr     x1, =msg_nl
    mov     x2, #1
    bl      sys_write_all

    ldr     x9, =opt_chat
    ldr     w9, [x9]
    cbz     w9, .after_kv_close
    cbnz    x26, .close_eot
    ldr     x9, [x19, #CTX_MAX_SEQ]
    cmp     x21, x9
    b.hs    .save_chat_pos
    mov     x0, x23
    mov     x1, x21
    mov     x2, #0
    bl      transformer_forward
    add     x21, x21, #1
.close_eot:
    ldr     x9, =opt_raw
    ldr     w9, [x9]
    cbnz    w9, .save_chat_pos
    add     x9, x21, #2
    ldr     x10, [x19, #CTX_MAX_SEQ]
    cmp     x9, x10
    b.hs    .save_chat_pos
    ldr     w0, =TOK_IM_END
    mov     x1, x21
    mov     x2, #0
    bl      transformer_forward
    add     x21, x21, #1
    mov     x0, #TOK_NL
    mov     x1, x21
    mov     x2, #0
    bl      transformer_forward
    add     x21, x21, #1
.save_chat_pos:
    ldr     x9, =g_chat_pos
    str     x21, [x9]
.after_kv_close:

    ldr     x9, =opt_print_toks
    ldr     w9, [x9]
    cbz     w9, .print_stats
    mov     x0, #2
    ldr     x1, =msg_gtoks
    bl      write_cstr
    ldr     x0, [x19, #CTX_BUF_GEN]
    mov     x1, x24
    bl      write_tok_csv_stderr

.print_stats:
    mov     x0, #2
    ldr     x1, =msg_prefill
    bl      write_cstr
    mov     x0, #2
    mov     x1, x20
    bl      write_u64
    mov     x0, #2
    ldr     x1, =msg_in
    bl      write_cstr
    ldr     x9, =tm_prefill_end
    ldr     x9, [x9]
    ldr     x10, =tm_prefill_start
    ldr     x10, [x10]
    sub     x9, x9, x10
    cbnz    x9, .pf_nz
    mov     x9, #1
.pf_nz:
    scvtf   d0, x9
    ldr     x10, =d_1e6
    ldr     d1, [x10]
    fdiv    d1, d0, d1
    ldr     x10, =tm_tmp
    str     d0, [x10]
    mov     x0, #2
    fmov    d0, d1
    bl      write_f64_2dp
    mov     x0, #2
    ldr     x1, =msg_ms_open
    bl      write_cstr
    scvtf   d0, x20
    ldr     x10, =d_1e9
    ldr     d1, [x10]
    fmul    d0, d0, d1
    ldr     x10, =tm_tmp
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #2
    bl      write_f64_2dp
    mov     x0, #2
    ldr     x1, =msg_tps_end
    bl      write_cstr

    mov     x0, #2
    ldr     x1, =msg_decode
    bl      write_cstr
    mov     x0, #2
    mov     x1, x24
    bl      write_u64
    mov     x0, #2
    ldr     x1, =msg_in
    bl      write_cstr
    ldr     x9, =tm_decode_end
    ldr     x9, [x9]
    ldr     x10, =tm_decode_start
    ldr     x10, [x10]
    sub     x9, x9, x10
    cbnz    x9, .dec_nz
    mov     x9, #1
.dec_nz:
    scvtf   d0, x9
    ldr     x10, =tm_tmp
    str     d0, [x10]
    ldr     x10, =d_1e6
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #2
    bl      write_f64_2dp
    mov     x0, #2
    ldr     x1, =msg_ms_open
    bl      write_cstr
    mov     x9, x24
    cmp     x9, #1
    b.ls    .dec_cnt_ok
    sub     x9, x9, #1
.dec_cnt_ok:
    scvtf   d0, x9
    ldr     x10, =d_1e9
    ldr     d1, [x10]
    fmul    d0, d0, d1
    ldr     x10, =tm_tmp
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #2
    bl      write_f64_2dp
    mov     x0, #2
    ldr     x1, =msg_tps_thr
    bl      write_cstr
    mov     x0, #2
    ldr     x9, =opt_threads
    ldr     x1, [x9]
    bl      write_u64

    ldr     x9, =opt_chat
    ldr     w9, [x9]
    cbz     w9, .stats_close_single
    mov     x0, #2
    ldr     x1, =msg_ctx_lbl
    bl      write_cstr
    mov     x0, #2
    mov     x1, x21
    bl      write_u64
    mov     x0, #2
    ldr     x1, =msg_slash
    bl      write_cstr
    mov     x0, #2
    ldr     x1, [x19, #CTX_MAX_SEQ]
    bl      write_u64
    mov     x0, #2
    ldr     x1, =msg_nl
    mov     x2, #1
    bl      sys_write_all
    b       .rt_done
.stats_close_single:
    mov     x0, #2
    ldr     x1, =msg_close_nl
    bl      write_cstr

.rt_done:
    ldp     x19, x20, [sp, #0]
    ldp     x21, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldp     x25, x26, [sp, #48]
    ldp     x27, x28, [sp, #64]
    ldr     x30, [sp, #80]
    add     sp, sp, #112
    ret

# ----------------------------------------------------------------------------
# int64 read_stdin_line(char *buf, uint64 max_len)
# ----------------------------------------------------------------------------
read_stdin_line:
    stp     x19, x20, [sp, #-48]!
    str     x21, [sp, #16]
    str     x30, [sp, #24]
    mov     x19, x0
    sub     x20, x1, #1
    mov     x21, #0
    mov     w10, #1
    strb    w10, [sp, #40]                  // warn-once flag (1 = not yet warned)
.rd_lp:
    mov     x0, #0
    add     x1, sp, #32
    mov     x2, #1
    mov     x8, #SYS_read
    svc     #0
    cmp     x0, #-4                     // EINTR
    b.eq    .rd_lp
    cmp     x0, #0
    b.le    .rd_eof
    ldrb    w9, [sp, #32]
    cmp     w9, #10
    b.eq    .rd_done
    cmp     w9, #13
    b.eq    .rd_lp
    cmp     x21, x20
    b.lo    .rd_store
    // line truncated at the cap: warn once, then keep discarding until LF/EOF
    ldrb    w10, [sp, #40]
    cbz     w10, .rd_skip_warn
    strb    wzr, [sp, #40]
    mov     x0, #2
    ldr     x1, =.Ll_too_long
    bl      write_cstr
.rd_skip_warn:
    b       .rd_lp
.rd_store:
    strb    w9, [x19, x21]
    add     x21, x21, #1
    b       .rd_lp
.rd_eof:
    cbnz    x21, .rd_done
    mov     x0, #-1
    b       .rd_ret
.rd_done:
    strb    wzr, [x19, x21]
    mov     x0, x21
.rd_ret:
    ldr     x21, [sp, #16]
    ldr     x30, [sp, #24]
    ldp     x19, x20, [sp], #48
    ret

# ----------------------------------------------------------------------------
# uint64 pick_next_token(void)
# ----------------------------------------------------------------------------
pick_next_token:
    ldr     x9, =g_ctx
    ldr     x10, =opt_temp
    ldr     s0, [x10]
    movi    v1.4s, #0
    fcmp    s0, s1
    b.gt    .sample
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_VOCAB_SIZE]
    b       argmax_f32
.sample:
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_BUF_PROBS]
    ldr     x2, [x9, #CTX_VOCAB_SIZE]
    ldr     x10, =opt_topp
    ldr     s1, [x10]
    ldr     x3, =opt_rng
    b       sample_top_p

# ----------------------------------------------------------------------------
# void write_tok_csv_stderr(const uint32 *toks, uint64 count)
# ----------------------------------------------------------------------------
write_tok_csv_stderr:
    stp     x19, x20, [sp, #-48]!
    str     x21, [sp, #16]
    str     x30, [sp, #24]
    mov     x19, x0
    mov     x20, x1
    mov     x21, #0
.wcsv_lp:
    cmp     x21, x20
    b.hs    .wcsv_done
    cbz     x21, .wcsv_num
    mov     x0, #2
    ldr     x1, =msg_comma
    mov     x2, #1
    bl      sys_write_all
.wcsv_num:
    ldr     w1, [x19, x21, lsl #2]
    mov     x0, #2
    bl      write_u64
    add     x21, x21, #1
    b       .wcsv_lp
.wcsv_done:
    mov     x0, #2
    ldr     x1, =msg_nl
    mov     x2, #1
    bl      sys_write_all
    ldr     x21, [sp, #16]
    ldr     x30, [sp, #24]
    ldp     x19, x20, [sp], #48
    ret

.ltorg

.section .rodata
.balign 8
d_1e6:          .double 1000000.0
d_1e9:          .double 1000000000.0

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
.balign 8
msg_slash:      .asciz "/"
msg_ptoks:      .asciz "PROMPT_TOKENS:"
msg_gtoks:      .asciz "GEN_TOKENS:"
msg_prefill:    .asciz "[asm-llm] prefill: "
msg_decode:     .asciz "[asm-llm] decode : "
msg_in:         .asciz " tok in "
msg_ms_open:    .asciz " ms ("
msg_tps_end:    .asciz " tok/s)\n"
msg_tps_thr:    .asciz " tok/s, threads="
msg_ctx_lbl:    .asciz ") ctx="
msg_close_nl:   .asciz ")\n"
.Ll_too_long:      .asciz "[asm-llm] warning: input line too long; truncated (max 4095 bytes)\n"

msg_chat_help:  .asciz "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)\n"
msg_chat_prompt:.asciz "\nasm-llm> "
msg_unknown_cmd:.asciz "[asm-llm] unknown command (try /clear, /think, /nothink, /quit)\n"
msg_chat_cleared:.asciz "[chat] history cleared (ctx=0/"
msg_ctx_full:   .asciz "[chat] context full, resetting KV-cache\n"
msg_think_on:   .asciz "[mode] think=1\n"
msg_think_off:  .asciz "[mode] think=0\n"
msg_err_model:  .asciz "error: failed to load .asmbin model\n"
msg_err_prompt: .asciz "error: empty prompt\n"
msg_usage:
    .ascii "asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)\n"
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
.balign 16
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
