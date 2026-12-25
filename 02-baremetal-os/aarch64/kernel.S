// ============================================================================
// kernel.S — Bare-metal AArch64 LLM OS kernel: banner, cmdline, chat REPL
// ============================================================================

.include "constants.inc"
.include "os_constants.inc"

.extern serial_init
.extern console_readline
.extern console_write
.extern timer_init
.extern timer_ns
.extern qemu_shutdown

.extern mem_init
.extern sys_write_all
.extern str_len
.extern str_eq
.extern parse_u64
.extern parse_f32
.extern write_cstr
.extern write_f64_2dp

.extern write_u64

.extern fs_mount_default
.extern fs_open
.extern fs_handle
.extern ck_init
.extern ck_save
.extern ck_load
.extern ck_list
.extern cmdline_buf

.extern g_ctx
.extern model_init
.extern model_free
.extern transformer_forward
.extern tp_init
.extern tp_shutdown
.extern tok_build_chat_prompt
.extern tok_write_stdout
.extern argmax_f32
.extern sample_top_p

.section .text
.global kernel_main

// ----------------------------------------------------------------------------
// kernel_main(x0 = dtb)
// ----------------------------------------------------------------------------
kernel_main:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]

    bl      serial_init
    bl      timer_init
    bl      mem_init

    // Boot banner
    mov     x0, #1
    adr     x1, msg_banner
    bl      write_cstr

    // Defaults
    adr     x9, opt_ctx
    mov     x10, #2048
    str     x10, [x9]
    adr     x9, opt_max_tok
    mov     x10, #128
    str     x10, [x9]
    adr     x9, opt_think
    str     wzr, [x9]
    adr     x9, opt_raw
    str     wzr, [x9]
    adr     x9, opt_bench
    str     wzr, [x9]
    adr     x9, opt_prompt
    str     xzr, [x9]
    adr     x9, g_chat_pos
    str     xzr, [x9]
    adr     x9, opt_temp
    str     wzr, [x9]
    movz    w10, #0x3333
    movk    w10, #0x3F73, lsl #16       // 0.95f
    adr     x9, opt_topp
    str     w10, [x9]
    adr     x9, opt_rng
    mov     x10, #42
    str     x10, [x9]

    bl      parse_cmdline

    // Load model through the FS-neutral interface (v1: default initrd backend)
    bl      fs_mount_default
    bl      fs_open
    tst     x0, x0
    b.ne    .Lkm_model_err
    adr     x9, fs_handle
    ldr     x0, [x9, #0]
    ldr     x1, [x9, #8]
    adr     x9, opt_ctx
    ldr     x2, [x9]
    bl      model_init
    tst     x0, x0
    b.mi    .Lkm_model_err

    // Single-core thread pool
    mov     x0, #1
    bl      tp_init

    adr     x24, g_ctx

    // Checkpoint self-test (cmdline "selftest")
    adr     x9, opt_selftest
    ldr     w9, [x9]
    cbz     w9, .Lno_selftest
    bl      run_checkpoint_selftest
    bl      tp_shutdown
    bl      qemu_shutdown
.Lno_selftest:

    // Print model info
    mov     x0, #1
    adr     x1, msg_model_ok
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x24, #CTX_N_LAYERS]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_layers
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x24, #CTX_DIM]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_dim
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x24, #CTX_VOCAB_SIZE]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_vocab
    bl      write_cstr

    // bench mode: run fixed benchmark and shut down
    adr     x9, opt_bench
    ldr     w9, [x9]
    cbz     w9, .Lkm_no_bench
    bl      run_bench
    bl      tp_shutdown
    bl      qemu_shutdown
.Lkm_no_bench:

    // If a boot prompt was given, run it as turn 1
    adr     x9, opt_prompt
    ldr     x0, [x9]
    cbz     x0, .Lrepl
    adr     x1, g_prompt_toks
    mov     x2, #MAX_PROMPT_TOKENS
    adr     x9, opt_raw
    ldr     w3, [x9]
    adr     x9, opt_think
    ldr     w4, [x9]
    bl      tok_build_chat_prompt
    cbz     x0, .Lrepl
    bl      run_inference

    // ========================================================================
    // Interactive chat REPL over serial
    // ========================================================================
.Lrepl:
    mov     x0, #1
    adr     x1, msg_help
    bl      write_cstr

.Lrepl_loop:
    mov     x0, #1
    adr     x1, msg_prompt
    bl      write_cstr

    adr     x0, g_line_buf
    mov     x1, #LINE_BUF_SIZE
    bl      console_readline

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
    cbz     x0, .Lrepl_loop             // empty line
    add     x9, x25, x0
    sub     x9, x9, #1
.Ltt_lp:
    cmp     x9, x25
    b.lo    .Lchk_cmd
    ldrb    w10, [x9]
    cmp     w10, #' '
    b.eq    .Ltt_chop
    cmp     w10, #9
    b.eq    .Ltt_chop
    b       .Lchk_cmd
.Ltt_chop:
    strb    wzr, [x9]
    sub     x9, x9, #1
    b       .Ltt_lp

.Lchk_cmd:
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
    cbz     w0, .Lchk_nothink
    mov     w9, #1
    adr     x10, opt_think
    str     w9, [x10]
    mov     x0, #1
    adr     x1, msg_think_on
    bl      write_cstr
    b       .Lrepl_loop
.Lchk_nothink:
    mov     x0, x25
    adr     x1, cmd_nothink
    bl      str_eq
    cbz     w0, .Lchk_bench
    mov     w9, #0
    adr     x10, opt_think
    str     w9, [x10]
    mov     x0, #1
    adr     x1, msg_think_off
    bl      write_cstr
    b       .Lrepl_loop
.Lchk_bench:
    mov     x0, x25
    adr     x1, cmd_bench
    bl      str_eq
    cbz     w0, .Lchk_help
    bl      run_bench
    b       .Lrepl_loop
.Lchk_help:
    mov     x0, x25
    adr     x1, cmd_help
    bl      str_eq
    cbz     w0, .Ldo_infer
    mov     x0, #1
    adr     x1, msg_help
    bl      write_cstr
    b       .Lrepl_loop

.Ldo_clear:
    adr     x9, g_chat_pos
    str     xzr, [x9]
    mov     x0, #1
    adr     x1, msg_cleared
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x24, #CTX_MAX_SEQ]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_close_nl
    bl      write_cstr
    b       .Lrepl_loop

.Ldo_infer:
    mov     x0, x25
    adr     x1, g_prompt_toks
    mov     x2, #MAX_PROMPT_TOKENS
    adr     x9, opt_raw
    ldr     w3, [x9]
    adr     x9, opt_think
    ldr     w4, [x9]
    bl      tok_build_chat_prompt
    cbz     x0, .Lrepl_loop
    bl      run_inference
    b       .Lrepl_loop

.Lshutdown:
    bl      tp_shutdown
    mov     x0, #1
    adr     x1, msg_bye
    bl      write_cstr
    bl      qemu_shutdown

.Lkm_model_err:
    mov     x0, #1
    adr     x1, msg_err_model
    bl      write_cstr
    bl      qemu_shutdown

// ----------------------------------------------------------------------------
// parse_cmdline: scan cmdline_buf for ctx=N maxtok=N think raw bench prompt=..
// ----------------------------------------------------------------------------
parse_cmdline:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    adr     x19, cmdline_buf
.Lpc_lp:
    ldrb    w9, [x19]
    cbz     w9, .Lpc_done
    cmp     w9, #' '
    b.ne    .Lpc_token
    add     x19, x19, #1
    b       .Lpc_lp
.Lpc_token:
    // ctx=
    mov     x0, x19
    adr     x1, kw_ctx
    bl      fdt_streq_prefix_k
    cbz     w0, .Lpc_maxtok
    add     x0, x19, #4
    bl      parse_u64
    adr     x9, opt_ctx
    str     x0, [x9]
    b       .Lpc_skip
.Lpc_maxtok:
    mov     x0, x19
    adr     x1, kw_maxtok
    bl      fdt_streq_prefix_k
    cbz     w0, .Lpc_think
    add     x0, x19, #7
    bl      parse_u64
    adr     x9, opt_max_tok
    str     x0, [x9]
    b       .Lpc_skip
.Lpc_think:
    mov     x0, x19
    adr     x1, kw_think
    bl      fdt_streq_prefix_k
    cbz     w0, .Lpc_raw
    mov     w9, #1
    adr     x10, opt_think
    str     w9, [x10]
    b       .Lpc_skip
.Lpc_raw:
    mov     x0, x19
    adr     x1, kw_raw
    bl      fdt_streq_prefix_k
    cbz     w0, .Lpc_bench
    mov     w9, #1
    adr     x10, opt_raw
    str     w9, [x10]
    b       .Lpc_skip
.Lpc_bench:
    mov     x0, x19
    adr     x1, kw_bench
    bl      fdt_streq_prefix_k
    cbz     w0, .Lpc_selftest
    mov     w9, #1
    adr     x10, opt_bench
    str     w9, [x10]
    b       .Lpc_skip
.Lpc_selftest:
    mov     x0, x19
    adr     x1, kw_selftest
    bl      fdt_streq_prefix_k
    cbz     w0, .Lpc_prompt
    mov     w9, #1
    adr     x10, opt_selftest
    str     w9, [x10]
    b       .Lpc_skip
.Lpc_prompt:
    mov     x0, x19
    adr     x1, kw_prompt
    bl      fdt_streq_prefix_k
    cbz     w0, .Lpc_skip
    add     x9, x19, #7                 // prompt= value (rest of line)
    adr     x10, opt_prompt
    str     x9, [x10]
    b       .Lpc_done                   // prompt consumes the rest
.Lpc_skip:
    // advance to next space
.Lpc_skip_lp:
    ldrb    w9, [x19], #1
    cbz     w9, .Lpc_done
    cmp     w9, #' '
    b.ne    .Lpc_skip_lp
    b       .Lpc_lp
.Lpc_done:
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// prefix compare helper (same as boot's, local copy)
fdt_streq_prefix_k:
.Lfspk_lp:
    ldrb    w3, [x1], #1
    cbz     w3, .Lfspk_yes
    ldrb    w2, [x0], #1
    cmp     w2, w3
    b.eq    .Lfspk_lp
    mov     w0, wzr
    ret
.Lfspk_yes:
    mov     w0, #1
    ret

// ----------------------------------------------------------------------------
// run_checkpoint_selftest — exercises ck_init/ck_save/ck_load/ck_list.
// Prints [selftest] result lines. Returns 0 on success, 1 on failure.
// ----------------------------------------------------------------------------
run_checkpoint_selftest:
    str     x30, [sp, #-16]!
    adr     x1, msg_selftest_start
    mov     x0, #1
    bl      write_cstr

    bl      ck_init
    tst     w0, w0
    b.ne    .Lself_fail

    // save slot 2: payload = "hello checkpoint"
    adr     x20, ck_payload_src
    mov     x0, x20
    bl      str_len
    mov     x21, x0
    mov     x1, x20
    mov     x0, #2
    mov     x2, x21
    bl      ck_save
    tst     x0, x0
    b.ne    .Lself_fail

    // load slot 2 into scratch buffer
    adr     x1, ck_payload_out
    mov     x2, #1024
    adr     x3, ck_out_len
    mov     x0, #2
    bl      ck_load
    tst     x0, x0
    b.ne    .Lself_fail

    // loaded length must match
    adr     x22, ck_out_len
    ldr     x22, [x22]
    cmp     x22, x21
    b.ne    .Lself_fail_len

    // content must match
    adr     x1, ck_payload_out
    adr     x2, ck_payload_src
    mov     x25, x21
.Lself_cmp:
    cbz     x25, .Lself_ok
    ldrb    w11, [x1], #1
    ldrb    w12, [x2], #1
    cmp     w11, w12
    b.ne    .Lself_fail_content
    subs    x25, x25, #1
    b       .Lself_cmp

.Lself_ok:
    adr     x1, msg_selftest_expect_ok
    mov     x0, #1
    bl      write_cstr

    // negative test: empty slot 5 must be rejected (x0 <= 0)
    mov     x0, #5
    adr     x1, ck_payload_out
    mov     x2, #1024
    adr     x3, ck_out_len
    bl      ck_load
    tst     x0, x0
    b.gt    .Lself_unexpected_ok
    adr     x1, msg_selftest_slot_empty
    mov     x0, #1
    bl      write_cstr

    // list: expect count >= 1
    adr     x1, ck_list_seqs
    mov     x0, x1
    mov     x1, #2
    bl      ck_list
    mov     x23, x0
    adr     x1, msg_selftest_list
    mov     x0, #1
    bl      write_cstr
    mov     x0, #1
    mov     x1, x23
    bl      write_u64

    adr     x1, msg_selftest_done
    mov     x0, #1
    bl      write_cstr
    ldr     x30, [sp], #16
    mov     x0, #0
    ret

.Lself_unexpected_ok:
    adr     x1, msg_selftest_fail
    mov     x0, #1
    bl      write_cstr
    ldr     x30, [sp], #16
    mov     x0, #1
    ret
.Lself_fail_len:
    mov     x0, #0x99
    b       .Lself_fail_print
.Lself_fail_content:
    mov     x0, #0x98
    b       .Lself_fail_print
.Lself_fail:
.Lself_fail_print:
    mov     x19, x0
    adr     x1, msg_selftest_fail_code
    mov     x0, #1
    bl      write_cstr
    mov     x0, #1
    mov     x1, x19
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_nl
    bl      write_cstr
    ldr     x30, [sp], #16
    mov     x0, #1
    ret

// ----------------------------------------------------------------------------
// run_inference(x0 = n_prompt)
// Prefill from g_chat_pos + streaming decode + KV-cache close + stats.
// x19 = n_prompt, x20 = i, x21 = pos, x22 = next_tok, x23 = n_gen, x24 = g_ctx
// ----------------------------------------------------------------------------
run_inference:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    sub     sp, sp, #16

    mov     x19, x0
    adr     x24, g_ctx

    // KV-cache bounds check
    adr     x9, g_chat_pos
    ldr     x9, [x9]
    cbz     x9, .Lri_room_ok
    add     x10, x9, x19
    add     x10, x10, #64
    ldr     x11, [x24, #CTX_MAX_SEQ]
    cmp     x10, x11
    b.lo    .Lri_room_ok
    adr     x9, g_chat_pos
    str     xzr, [x9]
    mov     x0, #1
    adr     x1, msg_ctx_full
    bl      write_cstr
.Lri_room_ok:
    ldr     x9, [x24, #CTX_MAX_SEQ]
    cmp     x19, x9
    b.ls    .Lri_len_ok
    mov     x19, x9
.Lri_len_ok:

    // PREFILL
    bl      timer_ns
    adr     x25, tm_prefill_start
    str     x0, [x25]

    adr     x9, g_chat_pos
    ldr     x21, [x9]
    mov     x20, xzr
    adr     x22, g_prompt_toks
.Lri_prefill_lp:
    cmp     x20, x19
    b.hs    .Lri_prefill_done
    ldr     w0, [x22, x20, lsl #2]
    mov     x1, x21
    add     x9, x20, #1
    cmp     x9, x19
    cset    w2, eq
    bl      transformer_forward
    add     x20, x20, #1
    add     x21, x21, #1
    b       .Lri_prefill_lp
.Lri_prefill_done:
    bl      timer_ns
    adr     x25, tm_prefill_end
    str     x0, [x25]

    bl      pick_next_token_k
    mov     x22, x0

    // DECODE
    bl      timer_ns
    adr     x25, tm_decode_start
    str     x0, [x25]

    str     wzr, [sp]                   // last_tok_unfed
    mov     x23, xzr                    // n_gen
    adr     x9, opt_max_tok
    ldr     x20, [x9]
.Lri_decode_lp:
    cmp     x23, x20
    b.hs    .Lri_decode_done
    ldr     x9, [x24, #CTX_EOS_1]
    cmp     x22, x9
    b.eq    .Lri_decode_done
    ldr     x9, [x24, #CTX_EOS_2]
    cmp     x22, x9
    b.eq    .Lri_decode_done

    ldr     x9, [x24, #CTX_BUF_GEN]
    str     w22, [x9, x23, lsl #2]
    add     x23, x23, #1

    mov     x0, x22
    bl      tok_write_stdout

    cmp     x23, x20
    b.hs    .Lri_done_unfed
    ldr     x9, [x24, #CTX_MAX_SEQ]
    cmp     x21, x9
    b.hs    .Lri_decode_done

    mov     x0, x22
    mov     x1, x21
    mov     x2, #1
    bl      transformer_forward
    add     x21, x21, #1

    bl      pick_next_token_k
    mov     x22, x0
    b       .Lri_decode_lp

.Lri_done_unfed:
    mov     w9, #1
    str     w9, [sp]
.Lri_decode_done:
    bl      timer_ns
    adr     x25, tm_decode_end
    str     x0, [x25]

    mov     x0, #1
    adr     x1, msg_nl
    mov     x2, #1
    bl      sys_write_all

    // Close assistant turn in KV-cache
    ldr     w9, [sp]
    cbz     w9, .Lri_close_eot
    ldr     x9, [x24, #CTX_MAX_SEQ]
    cmp     x21, x9
    b.hs    .Lri_save_pos
    mov     x0, x22
    mov     x1, x21
    mov     x2, xzr
    bl      transformer_forward
    add     x21, x21, #1
.Lri_close_eot:
    adr     x9, opt_raw
    ldr     w9, [x9]
    cbnz    w9, .Lri_save_pos
    add     x9, x21, #2
    ldr     x10, [x24, #CTX_MAX_SEQ]
    cmp     x9, x10
    b.hs    .Lri_save_pos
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
.Lri_save_pos:
    adr     x9, g_chat_pos
    str     x21, [x9]

    // Stats
    mov     x0, #1
    adr     x1, msg_prefill
    bl      write_cstr
    mov     x0, #1
    mov     x1, x19
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_in
    bl      write_cstr
    adr     x9, tm_prefill_end
    ldr     x9, [x9]
    adr     x10, tm_prefill_start
    ldr     x10, [x10]
    sub     x9, x9, x10
    cbnz    x9, .Lri_pf_nz
    mov     x9, #1
.Lri_pf_nz:
    scvtf   d0, x9
    adr     x10, d_1e6
    ldr     d1, [x10]
    fdiv    d1, d0, d1
    adr     x10, tm_tmp
    str     d0, [x10]
    mov     x0, #1
    fmov    d0, d1
    bl      write_f64_2dp
    mov     x0, #1
    adr     x1, msg_ms_open
    bl      write_cstr
    scvtf   d0, x19
    adr     x10, d_1e9
    ldr     d1, [x10]
    fmul    d0, d0, d1
    adr     x10, tm_tmp
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #1
    bl      write_f64_2dp
    mov     x0, #1
    adr     x1, msg_tps_end
    bl      write_cstr

    mov     x0, #1
    adr     x1, msg_decode
    bl      write_cstr
    mov     x0, #1
    mov     x1, x23
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_in
    bl      write_cstr
    adr     x9, tm_decode_end
    ldr     x9, [x9]
    adr     x10, tm_decode_start
    ldr     x10, [x10]
    sub     x9, x9, x10
    cbnz    x9, .Lri_dec_nz
    mov     x9, #1
.Lri_dec_nz:
    scvtf   d0, x9
    adr     x10, tm_tmp
    str     d0, [x10]
    adr     x10, d_1e6
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #1
    bl      write_f64_2dp
    mov     x0, #1
    adr     x1, msg_ms_open
    bl      write_cstr
    mov     x9, x23
    cmp     x9, #1
    b.ls    .Lri_cnt_ok
    sub     x9, x9, #1
.Lri_cnt_ok:
    scvtf   d0, x9
    adr     x10, d_1e9
    ldr     d1, [x10]
    fmul    d0, d0, d1
    adr     x10, tm_tmp
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #1
    bl      write_f64_2dp
    mov     x0, #1
    adr     x1, msg_ctx_lbl
    bl      write_cstr
    mov     x0, #1
    mov     x1, x21
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_slash
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x24, #CTX_MAX_SEQ]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_close_nl
    bl      write_cstr

    add     sp, sp, #16
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ----------------------------------------------------------------------------
// pick_next_token_k(void) -> x0
// ----------------------------------------------------------------------------
pick_next_token_k:
    adr     x9, g_ctx
    adr     x10, opt_temp
    ldr     s0, [x10]
    fmov    s1, wzr
    fcmp    s0, s1
    b.gt    .Lpnp_sample
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_VOCAB_SIZE]
    b       argmax_f32
.Lpnp_sample:
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_BUF_PROBS]
    ldr     x2, [x9, #CTX_VOCAB_SIZE]
    adr     x10, opt_topp
    ldr     s1, [x10]
    adr     x3, opt_rng
    b       sample_top_p

// ----------------------------------------------------------------------------
// run_bench: fixed 64-token benchmark generation with stats
// ----------------------------------------------------------------------------
run_bench:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    // reset KV-cache for a clean benchmark
    adr     x9, g_chat_pos
    str     xzr, [x9]
    adr     x9, opt_max_tok
    ldr     x19, [x9]
    mov     x10, #64
    str     x10, [x9]
    mov     x0, #1
    adr     x1, msg_bench
    bl      write_cstr
    adr     x0, bench_prompt
    adr     x1, g_prompt_toks
    mov     x2, #MAX_PROMPT_TOKENS
    mov     x3, #1                      // raw mode
    mov     x4, xzr
    bl      tok_build_chat_prompt
    bl      run_inference
    // restore max_tok
    adr     x9, opt_max_tok
    str     x19, [x9]
    // reset KV-cache after bench
    adr     x9, g_chat_pos
    str     xzr, [x9]
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ============================================================================
.section .rodata
.balign 8
d_1e6:          .xword 0x412E848000000000
d_1e9:          .xword 0x41CDCD6500000000

kw_ctx:         .asciz "ctx="
kw_maxtok:      .asciz "maxtok="
kw_think:       .asciz "think"
kw_raw:         .asciz "raw"
kw_bench:       .asciz "bench"
kw_prompt:      .asciz "prompt="
kw_selftest:    .asciz "selftest"

cmd_quit:       .asciz "/quit"
cmd_exit_slash: .asciz "/exit"
cmd_exit:       .asciz "exit"
cmd_clear:      .asciz "/clear"
cmd_new:        .asciz "/new"
cmd_reset:      .asciz "/reset"
cmd_think:      .asciz "/think"
cmd_nothink:    .asciz "/nothink"
cmd_bench:      .asciz "/bench"
cmd_help:       .asciz "/help"

bench_prompt:   .asciz "The capital of France is"
ck_payload_src: .asciz "hello checkpoint"

msg_selftest_start: .asciz "[selftest] checkpoint path\n"
msg_selftest_expect_ok: .asciz "  save+load ok\n"
msg_selftest_fail: .asciz "  FAIL: "
msg_selftest_slot_empty: .asciz "  slot 5 (empty) rejected\n"
msg_selftest_list: .asciz "  list count: "
msg_selftest_fail_code: .asciz "  error: "
msg_raw_save_x21: .asciz " raw x21 right after ck_save="
msg_selftest_after_load: .asciz " after-load x21="
msg_selftest_after_save: .asciz " after-save x21="
msg_selftest_payload_len: .asciz "  payload len: "
msg_selftest_loaded_len: .asciz "  loaded len: "
msg_selftest_done: .asciz "\n[selftest] done\n"

msg_banner:
    .ascii "\n"
    .ascii "asm-llm-aarch64 bare-metal OS (AArch64 NEON, zero libc, zero OS)\n"
    .ascii "Qwen3-0.6B Q8_0 inference engine, PL011 serial console\n"
    .byte 0
msg_model_ok:   .asciz "[os] model loaded: Qwen3-0.6B Q8_0, layers="
msg_layers:     .asciz ", dim="
msg_dim:        .asciz ", vocab="
msg_vocab:      .ascii "\n"
                .byte 0
msg_help:       .ascii "Commands: /clear /think /nothink /bench /help /quit\n"
                .byte 0
msg_prompt:     .asciz "asm-llm> "
msg_nl:         .byte 10
msg_slash:      .asciz "/"
msg_close_nl:   .ascii ")\n"
                .byte 0
msg_cleared:    .asciz "[chat] history cleared (ctx=0/"
msg_ctx_full:   .ascii "[chat] context full, resetting KV-cache\n"
                .byte 0
msg_think_on:   .ascii "[mode] think=1\n"
                .byte 0
msg_think_off:  .ascii "[mode] think=0\n"
                .byte 0
msg_bench:      .ascii "[bench] fixed 64-token generation:\n"
                .byte 0
msg_bye:        .ascii "[os] shutdown\n"
                .byte 0
msg_err_model:  .ascii "error: failed to load .asmbin model from initrd\n"
                .byte 0
msg_prefill:    .asciz "[asm-llm] prefill: "
msg_decode:     .asciz "[asm-llm] decode : "
msg_in:         .asciz " tok in "
msg_ms_open:    .asciz " ms ("
msg_tps_end:    .ascii " tok/s)\n"
                .byte 0
msg_ctx_lbl:    .asciz " tok/s) ctx="

// ============================================================================
.section .bss
.balign 8
opt_ctx:          .skip 8
opt_max_tok:      .skip 8
opt_prompt:       .skip 8
opt_rng:          .skip 8
g_chat_pos:       .skip 8
tm_prefill_start: .skip 8
tm_prefill_end:   .skip 8
tm_decode_start:  .skip 8
tm_decode_end:    .skip 8
tm_tmp:           .skip 8
opt_think:        .skip 4
opt_raw:          .skip 4
opt_bench:        .skip 4
opt_selftest:     .skip 4
ck_payload_out:   .skip 1024
ck_out_len:       .skip 8
ck_list_seqs:     .skip 64
ck_list_count:    .skip 8
opt_temp:         .skip 4
opt_topp:         .skip 4
g_line_buf:       .skip LINE_BUF_SIZE
g_prompt_toks:    .skip MAX_PROMPT_TOKENS * 4
