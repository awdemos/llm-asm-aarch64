// ============================================================================
// main.S — Phase 3 Mini-GPT Training & Inference CLI (_start), AArch64, headless
// Port of 03-minigpt-train/main.asm (plain mode only, no TUI).
// ============================================================================

.include "train_constants.inc"

.equ SYS_mkdirat, 34

.extern g_trn
.extern sys_openat_ro
.extern sys_openat_wr
.extern sys_close
.extern sys_fstat
.extern sys_mmap_file
.extern sys_mmap_anon
.extern sys_munmap
.extern sys_write_all
.extern sys_clock_ns
.extern sys_exit_group
.extern str_len
.extern str_eq
.extern parse_u64
.extern write_cstr
.extern write_u64
.extern write_f64_2dp

.extern tp_init
.extern tp_shutdown
.extern rng_next_u64
.extern compute_lr
.extern gpt_init_layout
.extern gpt_init_weights
.extern gpt_free
.extern gpt_forward
.extern gpt_backward
.extern gpt_adamw_step
.extern gpt_sample
.extern dbg_mark


// flag-match macros (x21=index, x22=arg, x19=argc, x20=argv, x24=g_trn)
.macro MATCH_STR flg, opt
    mov     x0, x22
    adr     x1, \flg
    bl      str_eq
    cbz     w0, 1f
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x9, [x20, x21, lsl #3]
    adr     x10, \opt
    str     x9, [x10]
    b       .Larg_next
1:
.endm
.macro MATCH_U64 flg, trnoff
    mov     x0, x22
    adr     x1, \flg
    bl      str_eq
    cbz     w0, 1f
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_u64
    str     x0, [x24, #\trnoff]
    b       .Larg_next
1:
.endm
.macro MATCH_U64O flg, opt
    mov     x0, x22
    adr     x1, \flg
    bl      str_eq
    cbz     w0, 1f
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_u64
    adr     x9, \opt
    str     x0, [x9]
    b       .Larg_next
1:
.endm
.macro MATCH_F32 flg, trnoff
    mov     x0, x22
    adr     x1, \flg
    bl      str_eq
    cbz     w0, 1f
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_f32_sci
    str     s0, [x24, #\trnoff]
    b       .Larg_next
1:
.endm
.macro MATCH_F32O flg, opt
    mov     x0, x22
    adr     x1, \flg
    bl      str_eq
    cbz     w0, 1f
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_f32_sci
    adr     x9, \opt
    str     s0, [x9]
    b       .Larg_next
1:
.endm

.section .text
.global _start

_start:
    ldr     x19, [sp]                   // argc
    add     x20, sp, #8                 // argv
    adr     x24, g_trn

    // defaults
    mov     x9, #192
    str     x9, [x24, #TRN_DIM]
    mov     x9, #6
    str     x9, [x24, #TRN_LAYERS]
    str     x9, [x24, #TRN_HEADS]
    mov     x9, #512
    str     x9, [x24, #TRN_HIDDEN]
    mov     x9, #128
    str     x9, [x24, #TRN_SEQ]
    mov     x9, #16
    str     x9, [x24, #TRN_BATCH]
    mov     x9, #1500
    str     x9, [x24, #TRN_STEPS]
    mov     x9, #-1
    str     x9, [x24, #TRN_WARMUP]
    str     xzr, [x24, #TRN_SAMPLE_ONLY]
    mov     x9, #42
    str     x9, [x24, #TRN_RNG]
    movz    w9, #0xC5AC
    movk    w9, #0x3727, lsl #16        // 1e-5f
    str     w9, [x24, #TRN_RMS_EPS]
    movz    w9, #0x4000
    movk    w9, #0x461C, lsl #16        // 10000.0f
    str     w9, [x24, #TRN_ROPE_THETA]
    movz    w9, #0x0000
    movk    w9, #0x3F80, lsl #16        // 1.0f
    str     w9, [x24, #TRN_GRAD_CLIP]
    movz    w9, #0x126F
    movk    w9, #0x3A83, lsl #16        // 0.001f
    str     w9, [x24, #TRN_LR_MAX]
    movz    w9, #0xCCCD
    movk    w9, #0x3DCC, lsl #16        // 0.1f
    str     w9, [x24, #TRN_WD]

    adr     x9, opt_data
    str     xzr, [x9]
    adr     x9, opt_save
    str     xzr, [x9]
    adr     x9, opt_load
    str     xzr, [x9]
    adr     x9, opt_dump_debug
    str     xzr, [x9]
    adr     x9, opt_prompt
    adr     x10, def_prompt
    str     x10, [x9]
    adr     x9, opt_threads
    mov     x10, #16
    str     x10, [x9]
    adr     x9, opt_eval_every
    mov     x10, #100
    str     x10, [x9]
    adr     x9, opt_eval_batches
    mov     x10, #20
    str     x10, [x9]
    adr     x9, opt_log_every
    mov     x10, #50
    str     x10, [x9]
    adr     x9, opt_sample_every
    mov     x10, #250
    str     x10, [x9]
    adr     x9, opt_sample_tokens
    mov     x10, #200
    str     x10, [x9]
    adr     x9, opt_seed
    mov     x10, #42
    str     x10, [x9]
    movz    w10, #0xCCCD
    movk    w10, #0x3F4C, lsl #16       // 0.8f
    adr     x9, opt_temp
    str     w10, [x9]
    movz    w10, #0x3333
    movk    w10, #0x3F73, lsl #16       // 0.95f
    adr     x9, opt_topp
    str     w10, [x9]

    // parse argv
    mov     x21, #1
.Larg_lp:
    cmp     x21, x19
    b.hs    .Largs_done
    ldr     x22, [x20, x21, lsl #3]
    // string-valued flags
    MATCH_STR flg_data, opt_data
    MATCH_STR flg_save, opt_save
    MATCH_STR flg_load, opt_load
    MATCH_STR flg_prompt, opt_prompt
    MATCH_STR flg_dump_debug, opt_dump_debug
    // u64 flags -> g_trn
    MATCH_U64 flg_steps, TRN_STEPS
    MATCH_U64 flg_batch, TRN_BATCH
    MATCH_U64 flg_seq, TRN_SEQ
    MATCH_U64 flg_dim, TRN_DIM
    MATCH_U64 flg_layers, TRN_LAYERS
    MATCH_U64 flg_heads, TRN_HEADS
    MATCH_U64 flg_hidden, TRN_HIDDEN
    MATCH_U64 flg_warmup, TRN_WARMUP
    // u64 flags -> opts
    MATCH_U64O flg_t, opt_threads
    MATCH_U64O flg_seed, opt_seed
    MATCH_U64O flg_eval_every, opt_eval_every
    MATCH_U64O flg_eval_batches, opt_eval_batches
    MATCH_U64O flg_log_every, opt_log_every
    MATCH_U64O flg_sample_every, opt_sample_every
    MATCH_U64O flg_sample_tokens, opt_sample_tokens
    // f32 flags -> g_trn
    MATCH_F32 flg_lr, TRN_LR_MAX
    MATCH_F32 flg_wd, TRN_WD
    MATCH_F32 flg_grad_clip, TRN_GRAD_CLIP
    // f32 flags -> opts
    MATCH_F32O flg_temp, opt_temp
    MATCH_F32O flg_topp, opt_topp
    // --sample-only
    mov     x0, x22
    adr     x1, flg_sample_only
    bl      str_eq
    cbz     w0, .Lchk_help
    mov     x9, #1
    str     x9, [x24, #TRN_SAMPLE_ONLY]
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
    // RNG seed (non-zero)
    adr     x9, opt_seed
    ldr     x9, [x9]
    cbnz    x9, .Lseed_ok
    mov     x9, #1
.Lseed_ok:
    str     x9, [x24, #TRN_RNG]
    // auto warmup = min(100, steps/10)
    ldr     x9, [x24, #TRN_WARMUP]
    cmn     x9, #1
    b.ne    .Lwarmup_ok
    ldr     x9, [x24, #TRN_STEPS]
    mov     x10, #10
    udiv    x9, x9, x10
    cmp     x9, #100
    b.le    .Lstore_wu
    mov     x9, #100
.Lstore_wu:
    str     x9, [x24, #TRN_WARMUP]
.Lwarmup_ok:
    // thread pool
    adr     x9, opt_threads
    ldr     x0, [x9]
    bl      tp_init

    // sample-only mode
    ldr     x9, [x24, #TRN_SAMPLE_ONLY]
    cbz     x9, .Ltrain_mode
    adr     x9, opt_load
    ldr     x0, [x9]
    cbz     x0, .Lerr_need_load
    mov     x9, #1
    str     x9, [x24, #TRN_BATCH]
    bl      load_checkpoint
    tst     x0, x0
    b.mi    .Lerr_ckpt
    adr     x9, opt_prompt
    ldr     x0, [x9]
    adr     x9, opt_sample_tokens
    ldr     x1, [x9]
    adr     x9, opt_temp
    ldr     s0, [x9]
    adr     x9, opt_topp
    ldr     s1, [x9]
    add     x2, x24, #TRN_RNG
    bl      gpt_sample
    mov     x0, #1
    adr     x1, msg_nl
    mov     x2, #1
    bl      sys_write_all
    bl      tp_shutdown
    bl      gpt_free
    mov     x0, xzr
    bl      sys_exit_group

.Ltrain_mode:
    adr     x9, opt_data
    ldr     x0, [x9]
    cbz     x0, .Lusage
    // --load?
    adr     x9, opt_load
    ldr     x9, [x9]
    cbz     x9, .Lfresh
    mov     x0, x9
    bl      load_checkpoint
    tst     x0, x0
    b.mi    .Lerr_ckpt
    adr     x9, opt_data
    ldr     x0, [x9]
    mov     x1, #1                      // keep vocab
    bl      load_dataset
    tst     x0, x0
    b.mi    .Lerr_data
    b       .Lready
.Lfresh:
    mov     x1, xzr                     // discover vocab
    bl      load_dataset
    tst     x0, x0
    b.mi    .Lerr_data
    bl      gpt_init_layout
    tst     x0, x0
    b.mi    .Lerr_oom
    bl      gpt_init_weights
.Lready:
    bl      print_banner

    // dump-debug init?
    adr     x9, opt_dump_debug
    ldr     x9, [x9]
    cbz     x9, .Lpre_eval
    adr     x9, opt_dump_debug
    ldr     x0, [x9]
    bl      sys_mkdir
    mov     x0, xzr                     // is_val = 0
    add     x1, x24, #TRN_RNG
    bl      sample_batch
    bl      dump_debug_init
.Lpre_eval:
    // pre-training val eval + sample (skip in dump-debug)
    adr     x9, opt_dump_debug
    ldr     x9, [x9]
    cbnz    x9, .Lstart_loop
    adr     x9, opt_eval_every
    ldr     x9, [x9]
    cbz     x9, .Lpre_sample
    adr     x9, opt_eval_batches
    ldr     x0, [x9]
    bl      eval_val_loss
    adr     x9, val_loss_tmp
    str     s0, [x9]
    mov     x0, #1
    adr     x1, msg_init_val
    bl      write_cstr
    adr     x9, val_loss_tmp
    ldr     s0, [x9]
    fcvt    d0, s0
    mov     x0, #1
    bl      write_f64_4dp
    mov     x0, #1
    adr     x1, msg_nl
    mov     x2, #1
    bl      sys_write_all
.Lpre_sample:
    adr     x9, opt_sample_every
    ldr     x9, [x9]
    cbz     x9, .Lstart_loop
    mov     x0, xzr
    bl      print_sample_block

    // ========================================================================
    // MAIN TRAINING LOOP
    // ========================================================================
.Lstart_loop:
    bl      sys_clock_ns
    adr     x9, tm_train_start
    str     x0, [x9]
    mov     x20, xzr                    // step
.Ltrain_lp:
    ldr     x9, [x24, #TRN_STEPS]
    cmp     x20, x9
    b.hs    .Ltrain_done
    str     x20, [x24, #TRN_CUR_STEP]
    bl      sys_clock_ns
    adr     x9, tm_step_start
    str     x0, [x9]
    // LR
    mov     x0, x20
    ldr     x1, [x24, #TRN_STEPS]
    ldr     x2, [x24, #TRN_WARMUP]
    ldr     s0, [x24, #TRN_LR_MAX]
    bl      compute_lr
    adr     x9, cur_lr
    str     s0, [x9]
    // sample batch (unless dump-debug fixed batch)
    adr     x9, opt_dump_debug
    ldr     x9, [x9]
    cbnz    x9, .Ldo_fwd
    mov     x0, xzr
    add     x1, x24, #TRN_RNG
    bl      sample_batch
.Ldo_fwd:
    ldr     x0, [x24, #TRN_BUF_BATCH_X]
    ldr     x1, [x24, #TRN_BUF_BATCH_Y]
    ldr     x2, [x24, #TRN_BATCH]
    ldr     x3, [x24, #TRN_SEQ]
    mov     x4, #1
    mov     x5, #1
    bl      gpt_forward
    str     s0, [x24, #TRN_LAST_LOSS]
    // backward
    ldr     x0, [x24, #TRN_BUF_BATCH_X]
    bl      gpt_backward
    // dump-debug: record loss/lr, dump step0 grads
    adr     x9, opt_dump_debug
    ldr     x9, [x9]
    cbz     x9, .Ldo_opt
    cmp     x20, #4096
    b.hs    .Lchk_dbg0
    adr     x9, dbg_losses
    ldr     w10, [x24, #TRN_LAST_LOSS]
    str     w10, [x9, x20, lsl #2]
    adr     x9, dbg_lrs
    adr     x10, cur_lr
    ldr     w10, [x10]
    str     w10, [x9, x20, lsl #2]
.Lchk_dbg0:
    cbnz    x20, .Ldo_opt
    bl      dump_debug_step0_grads
.Ldo_opt:
    adr     x9, cur_lr
    ldr     s0, [x9]
    bl      gpt_adamw_step
    bl      sys_clock_ns
    adr     x9, tm_step_end
    str     x0, [x9]

    // decide log/eval/sample
    add     x21, x20, #1                // step1
    mov     x22, xzr                    // do_eval
    mov     x23, xzr                    // do_log
    cbz     x20, .Lset_log
    ldr     x9, [x24, #TRN_STEPS]
    cmp     x21, x9
    b.eq    .Lset_log
    adr     x9, opt_log_every
    ldr     x9, [x9]
    cbz     x9, .Lchk_eval
    udiv    x10, x21, x9
    msub    x10, x10, x9, x21
    cbnz    x10, .Lchk_eval
.Lset_log:
    mov     x23, #1
.Lchk_eval:
    adr     x9, opt_dump_debug
    ldr     x9, [x9]
    cbnz    x9, .Lmaybe_log
    adr     x9, opt_eval_every
    ldr     x9, [x9]
    cbz     x9, .Lmaybe_log
    ldr     x10, [x24, #TRN_STEPS]
    cmp     x21, x10
    b.eq    .Lset_eval
    udiv    x10, x21, x9
    msub    x10, x10, x9, x21
    cbnz    x10, .Lmaybe_log
.Lset_eval:
    mov     x22, #1
    mov     x23, #1
.Lmaybe_log:
    cbz     x23, .Lchk_sample
    cbz     x22, .Lprint_step
    adr     x9, opt_eval_batches
    ldr     x0, [x9]
    bl      eval_val_loss
    adr     x9, val_loss_tmp
    str     s0, [x9]
.Lprint_step:
    mov     x0, x21
    mov     w1, w22
    bl      print_step_line
.Lchk_sample:
    adr     x9, opt_dump_debug
    ldr     x9, [x9]
    cbnz    x9, .Lnext_step
    adr     x9, opt_sample_every
    ldr     x9, [x9]
    cbz     x9, .Lnext_step
    ldr     x10, [x24, #TRN_STEPS]
    cmp     x21, x10
    b.eq    .Ldo_sample
    udiv    x10, x21, x9
    msub    x10, x10, x9, x21
    cbnz    x10, .Lnext_step
.Ldo_sample:
    mov     x0, x21
    bl      print_sample_block
.Lnext_step:
    add     x20, x20, #1
    b       .Ltrain_lp

.Ltrain_done:
    bl      sys_clock_ns
    adr     x9, tm_train_end
    str     x0, [x9]
    // dump-debug final?
    adr     x9, opt_dump_debug
    ldr     x9, [x9]
    cbz     x9, .Lchk_save
    bl      dump_debug_final
.Lchk_save:
    adr     x9, opt_save
    ldr     x0, [x9]
    cbz     x0, .Lsummary
    bl      save_checkpoint
    tst     x0, x0
    b.mi    .Lerr_save
    mov     x0, #1
    adr     x1, msg_saved
    bl      write_cstr
    mov     x0, #1
    adr     x9, opt_save
    ldr     x1, [x9]
    bl      write_cstr
    mov     x0, #1
    adr     x1, msg_nl
    mov     x2, #1
    bl      sys_write_all
.Lsummary:
    bl      sys_clock_ns
    adr     x9, tm_train_end
    ldr     x9, [x9]
    adr     x10, tm_train_start
    ldr     x10, [x10]
    sub     x9, x9, x10
    cbnz    x9, .Ltm_ok
    mov     x9, #1
.Ltm_ok:
    scvtf   d0, x9
    adr     x10, tm_tmp
    str     d0, [x10]
    mov     x0, #1
    adr     x1, msg_done_1
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x24, #TRN_STEPS]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_done_2
    bl      write_cstr
    adr     x10, tm_tmp
    ldr     d0, [x10]
    adr     x10, md_1e9
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #1
    bl      write_f64_2dp
    mov     x0, #1
    adr     x1, msg_done_3
    bl      write_cstr
    adr     x10, tm_tmp
    ldr     d0, [x10]
    ldr     x9, [x24, #TRN_STEPS]
    scvtf   d1, x9
    adr     x10, md_1e6
    ldr     d2, [x10]
    fmul    d1, d1, d2
    fdiv    d0, d0, d1
    mov     x0, #1
    bl      write_f64_2dp
    mov     x0, #1
    adr     x1, msg_done_4
    bl      write_cstr
    ldr     x9, [x24, #TRN_STEPS]
    ldr     x10, [x24, #TRN_BT]
    mul     x9, x9, x10
    scvtf   d0, x9
    adr     x10, md_1e9
    ldr     d1, [x10]
    fmul    d0, d0, d1
    adr     x10, tm_tmp
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #1
    bl      write_f64_2dp
    mov     x0, #1
    adr     x1, msg_done_5
    bl      write_cstr
    mov     x0, #1
    adr     x9, opt_threads
    ldr     x1, [x9]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_close_nl
    bl      write_cstr
    bl      tp_shutdown
    bl      gpt_free
    mov     x0, xzr
    bl      sys_exit_group

.Lusage:
    mov     x0, #2
    adr     x1, msg_usage
    bl      write_cstr
    mov     x0, #1
    bl      sys_exit_group
.Lerr_need_load:
    mov     x0, #2
    adr     x1, msg_err_need_load
    bl      write_cstr
    mov     x0, #2
    bl      sys_exit_group
.Lerr_data:
    mov     x0, #2
    adr     x1, msg_err_data
    bl      write_cstr
    mov     x0, #3
    bl      sys_exit_group
.Lerr_ckpt:
    mov     x0, #2
    adr     x1, msg_err_ckpt
    bl      write_cstr
    mov     x0, #4
    bl      sys_exit_group
.Lerr_save:
    mov     x0, #2
    adr     x1, msg_err_save
    bl      write_cstr
    mov     x0, #5
    bl      sys_exit_group
.Lerr_oom:
    mov     x0, #2
    adr     x1, msg_err_oom
    bl      write_cstr
    mov     x0, #6
    bl      sys_exit_group

// ============================================================================
// DATASET LOADER, VOCAB DISCOVERY, BATCH SAMPLER & VAL EVAL
// ============================================================================

// int64 load_dataset(x0=path, x1=keep_vocab)
load_dataset:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    sub     sp, sp, #STAT_SIZE + 272
    mov     x25, x1                     // keep_vocab
    adr     x19, g_trn
    bl      sys_openat_ro
    tst     x0, x0
    b.mi    .Lld_err
    mov     x21, x0                     // fd
    mov     x0, x21
    mov     x1, sp
    bl      sys_fstat
    tst     x0, x0
    b.mi    .Lld_err_close
    ldr     x22, [sp, #STAT_ST_SIZE]    // data_size
    cmp     x22, #16
    b.lo    .Lld_err_close
    mov     x0, x22
    mov     x1, x21
    bl      sys_mmap_file
    mov     x23, x0                     // data_mmap
    mov     x0, x21
    bl      sys_close
    tst     x23, x23
    b.mi    .Lld_err
    str     x23, [x19, #TRN_DATA_MMAP]
    str     x22, [x19, #TRN_DATA_SIZE]
    cbnz    x25, .Lld_encode
    // discover sorted unique bytes
    add     x9, sp, #STAT_SIZE          // present[256]
    mov     x10, xzr
.Lld_clr:
    cmp     x10, #256
    b.hs    .Lld_scan
    strb    wzr, [x9, x10]
    add     x10, x10, #1
    b       .Lld_clr
.Lld_scan:
    mov     x10, xzr
.Lld_scan_lp:
    cmp     x10, x22
    b.hs    .Lld_build
    ldrb    w11, [x23, x10]
    strb    w11, [x9, x11]              // WRONG: should be present[byte]=1
    add     x10, x10, #1
    b       .Lld_scan_lp
.Lld_build:
    // fix: present[b] = 1
    // (redo scan correctly)
    mov     x10, xzr
.Lld_scan2:
    cmp     x10, x22
    b.hs    .Lld_fillff
    ldrb    w11, [x23, x10]
    mov     w12, #1
    strb    w12, [x9, x11]
    add     x10, x10, #1
    b       .Lld_scan2
.Lld_fillff:
    add     x10, x19, #TRN_BYTE_TO_ID
    mov     x11, xzr
.Lld_ff:
    cmp     x11, #256
    b.hs    .Lld_ids
    mov     w12, #0xFF
    strb    w12, [x10, x11]
    add     x11, x11, #1
    b       .Lld_ff
.Lld_ids:
    mov     x10, xzr                    // byte b
    mov     x11, xzr                    // vocab id v
.Lld_id_lp:
    cmp     x10, #256
    b.hs    .Lld_vdone
    ldrb    w12, [x9, x10]
    cbz     w12, .Lld_id_next
    add     x13, x19, #TRN_ID_TO_BYTE
    strb    w10, [x13, x11]
    add     x13, x19, #TRN_BYTE_TO_ID
    strb    w11, [x13, x10]
    add     x11, x11, #1
.Lld_id_next:
    add     x10, x10, #1
    b       .Lld_id_lp
.Lld_vdone:
    str     x11, [x19, #TRN_VOCAB]
.Lld_encode:
    mov     x0, x22
    bl      sys_mmap_anon
    tst     x0, x0
    b.mi    .Lld_err
    str     x0, [x19, #TRN_TOK_IDS]
    mov     x10, xzr
.Lld_enc:
    cmp     x10, x22
    b.hs    .Lld_split
    ldrb    w11, [x23, x10]
    add     x12, x19, #TRN_BYTE_TO_ID
    ldrb    w11, [x12, x11]
    cmp     w11, #0xFF
    b.ne    .Lld_enc_st
    mov     w11, wzr
.Lld_enc_st:
    strb    w11, [x0, x10]
    add     x10, x10, #1
    b       .Lld_enc
.Lld_split:
    mov     x9, x22
    mov     x10, #9
    mul     x9, x9, x10
    mov     x10, #10
    udiv    x9, x9, x10
    str     x9, [x19, #TRN_TRAIN_LEN]
    sub     x10, x22, x9
    str     x10, [x19, #TRN_VAL_LEN]
    mov     x0, xzr
    b       .Lld_ret
.Lld_err_close:
    mov     x0, x21
    bl      sys_close
.Lld_err:
    mov     x0, #-1
.Lld_ret:
    add     sp, sp, #STAT_SIZE + 272
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// void sample_batch(x0=is_val, x1=&rng)
sample_batch:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    sub     sp, sp, #16
    adr     x19, g_trn
    mov     x20, x1                     // rng
    ldr     x21, [x19, #TRN_TOK_IDS]
    ldr     x22, [x19, #TRN_TRAIN_LEN]
    cbz     x0, .Lsb_src
    add     x21, x21, x22
    ldr     x22, [x19, #TRN_VAL_LEN]
.Lsb_src:
    ldr     x23, [x19, #TRN_SEQ]        // T
    sub     x22, x22, x23
    sub     x22, x22, #1                // max_start
    cmp     x22, #1
    b.ge    .Lsb_ms
    mov     x22, #1
.Lsb_ms:
    ldr     x25, [x19, #TRN_BUF_BATCH_X]
    ldr     x26, [x19, #TRN_BUF_BATCH_Y]
    mov     x24, xzr                    // b
.Lsb_b:
    ldr     x10, [x19, #TRN_BATCH]
    cmp     x24, x10
    b.hs    .Lsb_done
    mov     x0, x20
    bl      rng_next_u64
    udiv    x10, x0, x22
    msub    x10, x10, x22, x0           // start
    add     x11, x21, x10               // src
    mov     x12, xzr                    // t
.Lsb_t:
    cmp     x12, x23
    b.hs    .Lsb_bn
    ldrb    w13, [x11, x12]
    str     w13, [x25, x12, lsl #2]
    add     x14, x11, x12
    ldrb    w13, [x14, #1]              // y[t] = src[t+1]
    str     w13, [x26, x12, lsl #2]
    add     x12, x12, #1
    b       .Lsb_t
.Lsb_bn:
    lsl     x10, x23, #2
    add     x25, x25, x10
    add     x26, x26, x10
    add     x24, x24, #1
    b       .Lsb_b
.Lsb_done:
    add     sp, sp, #16
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// float eval_val_loss(x0=n_batches) -> s0
eval_val_loss:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    sub     sp, sp, #16
    mov     x20, x0                     // n_batches
    cbnz    x20, .Lev_nb
    mov     x20, #1
.Lev_nb:
    movz    x9, #0xCDEF
    movk    x9, #0x9ABC, lsl #16
    movk    x9, #0x5678, lsl #32
    movk    x9, #0x1234, lsl #48
    str     x9, [sp, #0]                // val_rng
    fmov    d0, xzr
    str     d0, [sp, #8]                // sum_loss
    adr     x19, g_trn
    mov     x21, xzr
.Lev_lp:
    cmp     x21, x20
    b.hs    .Lev_done
    mov     x0, #1
    mov     x1, sp                      // &val_rng
    bl      sample_batch
    ldr     x0, [x19, #TRN_BUF_BATCH_X]
    ldr     x1, [x19, #TRN_BUF_BATCH_Y]
    ldr     x2, [x19, #TRN_BATCH]
    ldr     x3, [x19, #TRN_SEQ]
    mov     x4, #1
    mov     x5, xzr
    bl      gpt_forward
    fcvt    d0, s0
    ldr     d1, [sp, #8]
    fadd    d0, d0, d1
    str     d0, [sp, #8]
    add     x21, x21, #1
    b       .Lev_lp
.Lev_done:
    ldr     d0, [sp, #8]
    scvtf   d1, x20
    fdiv    d0, d0, d1
    fcvt    s0, d0
    add     sp, sp, #16
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// CHECKPOINT SAVE / LOAD
// ============================================================================

// int64 save_checkpoint(x0=path)
save_checkpoint:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    sub     sp, sp, #CKPT_HDR_SIZE + 16
    adr     x19, g_trn
    bl      sys_openat_wr
    tst     x0, x0
    b.mi    .Lsc_err
    mov     x20, x0                     // fd
    // zero header
    mov     x9, xzr
.Lsc_zh:
    cmp     x9, #CKPT_HDR_SIZE
    b.hs    .Lsc_hdr
    str     xzr, [sp, x9]
    add     x9, x9, #8
    b       .Lsc_zh
.Lsc_hdr:
    movz    w9, #0x4741
    movk    w9, #0x5450, lsl #16        // CKPT_MAGIC "AGPT"
    str     w9, [sp, #CHDR_MAGIC]
    mov     w9, #CKPT_VERSION
    str     w9, [sp, #CHDR_VERSION]
    ldr     w9, [x19, #TRN_VOCAB]
    str     w9, [sp, #CHDR_VOCAB]
    ldr     w9, [x19, #TRN_DIM]
    str     w9, [sp, #CHDR_DIM]
    ldr     w9, [x19, #TRN_LAYERS]
    str     w9, [sp, #CHDR_LAYERS]
    ldr     w9, [x19, #TRN_HEADS]
    str     w9, [sp, #CHDR_HEADS]
    ldr     w9, [x19, #TRN_HIDDEN]
    str     w9, [sp, #CHDR_HIDDEN]
    ldr     w9, [x19, #TRN_SEQ]
    str     w9, [sp, #CHDR_SEQ]
    ldr     x9, [x19, #TRN_CUR_STEP]
    add     x9, x9, #1
    str     x9, [sp, #CHDR_STEP]
    ldr     x9, [x19, #TRN_N_PARAMS]
    str     x9, [sp, #CHDR_N_PARAMS]
    ldr     w9, [x19, #TRN_RMS_EPS]
    str     w9, [sp, #CHDR_RMS_EPS]
    ldr     w9, [x19, #TRN_ROPE_THETA]
    str     w9, [sp, #CHDR_ROPE_THETA]
    // write header
    mov     w0, w20
    mov     x1, sp
    mov     x2, #CKPT_HDR_SIZE
    bl      sys_write_all
    tst     x0, x0
    b.mi    .Lsc_err_close
    // write vocab (512B)
    mov     w0, w20
    add     x1, x19, #TRN_ID_TO_BYTE
    mov     x2, #CKPT_VOCAB_SIZE_B
    bl      sys_write_all
    tst     x0, x0
    b.mi    .Lsc_err_close
    // write weights
    mov     w0, w20
    ldr     x1, [x19, #TRN_PARAMS]
    ldr     x2, [x19, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    bl      sys_write_all
    tst     x0, x0
    b.mi    .Lsc_err_close
    mov     x0, x20
    bl      sys_close
    mov     x0, xzr
    b       .Lsc_ret
.Lsc_err_close:
    mov     x0, x20
    bl      sys_close
.Lsc_err:
    mov     x0, #-1
.Lsc_ret:
    add     sp, sp, #CKPT_HDR_SIZE + 16
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// int64 load_checkpoint(x0=path)
load_checkpoint:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    sub     sp, sp, #STAT_SIZE + 16
    adr     x19, g_trn
    bl      sys_openat_ro
    tst     x0, x0
    b.mi    .Llc_err
    mov     x20, x0                     // fd
    mov     x0, x20
    mov     x1, sp
    bl      sys_fstat
    tst     x0, x0
    b.mi    .Llc_err_close
    ldr     x21, [sp, #STAT_ST_SIZE]
    cmp     x21, #CKPT_HDR_SIZE + CKPT_VOCAB_SIZE_B
    b.lo    .Llc_err_close
    mov     x0, x21
    mov     x1, x20
    bl      sys_mmap_file
    mov     x22, x0                     // base
    mov     x0, x20
    bl      sys_close
    tst     x22, x22
    b.mi    .Llc_err
    // verify header
    ldr     w9, [x22, #CHDR_MAGIC]
    movz    w10, #0x4741
    movk    w10, #0x5450, lsl #16
    cmp     w9, w10
    b.ne    .Llc_err_unmap
    ldr     w9, [x22, #CHDR_VERSION]
    cmp     w9, #CKPT_VERSION
    b.ne    .Llc_err_unmap
    ldr     w9, [x22, #CHDR_VOCAB]
    str     x9, [x19, #TRN_VOCAB]
    ldr     w9, [x22, #CHDR_DIM]
    str     x9, [x19, #TRN_DIM]
    ldr     w9, [x22, #CHDR_LAYERS]
    str     x9, [x19, #TRN_LAYERS]
    ldr     w9, [x22, #CHDR_HEADS]
    str     x9, [x19, #TRN_HEADS]
    ldr     w9, [x22, #CHDR_HIDDEN]
    str     x9, [x19, #TRN_HIDDEN]
    ldr     w9, [x22, #CHDR_SEQ]
    str     x9, [x19, #TRN_SEQ]
    ldr     w9, [x22, #CHDR_RMS_EPS]
    str     w9, [x19, #TRN_RMS_EPS]
    ldr     w9, [x22, #CHDR_ROPE_THETA]
    str     w9, [x19, #TRN_ROPE_THETA]
    // copy vocab (512B)
    add     x9, x19, #TRN_ID_TO_BYTE
    add     x10, x22, #CKPT_HDR_SIZE
    mov     x11, xzr
.Llc_voc:
    cmp     x11, #CKPT_VOCAB_SIZE_B
    b.hs    .Llc_layout
    ldr     w12, [x10, x11]
    str     w12, [x9, x11]
    add     x11, x11, #4
    b       .Llc_voc
.Llc_layout:
    bl      gpt_init_layout
    tst     x0, x0
    b.mi    .Llc_err_unmap
    // verify n_params & size
    ldr     x9, [x19, #TRN_N_PARAMS]
    ldr     x10, [x22, #CHDR_N_PARAMS]
    cmp     x9, x10
    b.ne    .Llc_err_unmap
    lsl     x9, x9, #2
    add     x10, x9, #CKPT_HDR_SIZE + CKPT_VOCAB_SIZE_B
    cmp     x21, x10
    b.lo    .Llc_err_unmap
    // copy weights
    ldr     x10, [x19, #TRN_PARAMS]
    add     x11, x22, #CKPT_HDR_SIZE + CKPT_VOCAB_SIZE_B
    mov     x12, xzr
.Llc_w:
    cmp     x12, x9
    b.hs    .Llc_done
    ldr     w13, [x11, x12]
    str     w13, [x10, x12]
    add     x12, x12, #4
    b       .Llc_w
.Llc_done:
    mov     x0, x22
    mov     x1, x21
    bl      sys_munmap
    mov     x0, xzr
    b       .Llc_ret
.Llc_err_unmap:
    mov     x0, x22
    mov     x1, x21
    bl      sys_munmap
    b       .Llc_err
.Llc_err_close:
    mov     x0, x20
    bl      sys_close
.Llc_err:
    mov     x0, #-1
.Llc_ret:
    add     sp, sp, #STAT_SIZE + 16
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// DEBUG DUMP HELPERS (--dump-debug)
// ============================================================================

dump_debug_init:
    stp     x19, x30, [sp, #-16]!
    sub     sp, sp, #576
    adr     x19, g_trn
    // pack 64B meta
    ldr     w9, [x19, #TRN_VOCAB]
    str     w9, [sp, #0]
    ldr     w9, [x19, #TRN_DIM]
    str     w9, [sp, #4]
    ldr     w9, [x19, #TRN_LAYERS]
    str     w9, [sp, #8]
    ldr     w9, [x19, #TRN_HEADS]
    str     w9, [sp, #12]
    ldr     w9, [x19, #TRN_HIDDEN]
    str     w9, [sp, #16]
    ldr     w9, [x19, #TRN_SEQ]
    str     w9, [sp, #20]
    ldr     w9, [x19, #TRN_BATCH]
    str     w9, [sp, #24]
    ldr     w9, [x19, #TRN_STEPS]
    str     w9, [sp, #28]
    ldr     x9, [x19, #TRN_N_PARAMS]
    str     x9, [sp, #32]
    ldr     w9, [x19, #TRN_LR_MAX]
    str     w9, [sp, #40]
    ldr     w9, [x19, #TRN_WD]
    str     w9, [sp, #44]
    ldr     w9, [x19, #TRN_GRAD_CLIP]
    str     w9, [sp, #48]
    ldr     w9, [x19, #TRN_RMS_EPS]
    str     w9, [sp, #52]
    ldr     w9, [x19, #TRN_ROPE_THETA]
    str     w9, [sp, #56]
    ldr     w9, [x19, #TRN_WARMUP]
    str     w9, [sp, #60]
    add     x0, sp, #64
    adr     x1, opt_dump_debug
    ldr     x1, [x1]
    adr     x2, dbg_f_meta
    bl      join_path
    add     x0, sp, #64
    mov     x1, sp
    mov     x2, #64
    bl      write_file_raw
    add     x0, sp, #64
    adr     x1, opt_dump_debug
    ldr     x1, [x1]
    adr     x2, dbg_f_init_w
    bl      join_path
    add     x0, sp, #64
    ldr     x1, [x19, #TRN_PARAMS]
    ldr     x2, [x19, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    bl      write_file_raw
    add     x0, sp, #64
    adr     x1, opt_dump_debug
    ldr     x1, [x1]
    adr     x2, dbg_f_bx
    bl      join_path
    add     x0, sp, #64
    ldr     x1, [x19, #TRN_BUF_BATCH_X]
    ldr     x2, [x19, #TRN_BT]
    lsl     x2, x2, #2
    bl      write_file_raw
    add     x0, sp, #64
    adr     x1, opt_dump_debug
    ldr     x1, [x1]
    adr     x2, dbg_f_by
    bl      join_path
    add     x0, sp, #64
    ldr     x1, [x19, #TRN_BUF_BATCH_Y]
    ldr     x2, [x19, #TRN_BT]
    lsl     x2, x2, #2
    bl      write_file_raw
    add     sp, sp, #576
    ldp     x19, x30, [sp], #16
    ret

dump_debug_step0_grads:
    stp     x19, x30, [sp, #-16]!
    sub     sp, sp, #512
    adr     x19, g_trn
    mov     x0, sp
    adr     x1, opt_dump_debug
    ldr     x1, [x1]
    adr     x2, dbg_f_g0
    bl      join_path
    mov     x0, sp
    ldr     x1, [x19, #TRN_GRADS]
    ldr     x2, [x19, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    bl      write_file_raw
    add     sp, sp, #512
    ldp     x19, x30, [sp], #16
    ret

dump_debug_final:
    stp     x19, x30, [sp, #-16]!
    sub     sp, sp, #512
    adr     x19, g_trn
    mov     x0, sp
    adr     x1, opt_dump_debug
    ldr     x1, [x1]
    adr     x2, dbg_f_losses
    bl      join_path
    mov     x0, sp
    adr     x1, dbg_losses
    ldr     x2, [x19, #TRN_STEPS]
    cmp     x2, #4096
    b.le    .Ldf_dl
    mov     x2, #4096
.Ldf_dl:
    lsl     x2, x2, #2
    bl      write_file_raw
    mov     x0, sp
    adr     x1, opt_dump_debug
    ldr     x1, [x1]
    adr     x2, dbg_f_lrs
    bl      join_path
    mov     x0, sp
    adr     x1, dbg_lrs
    ldr     x2, [x19, #TRN_STEPS]
    cmp     x2, #4096
    b.le    .Ldf_dr
    mov     x2, #4096
.Ldf_dr:
    lsl     x2, x2, #2
    bl      write_file_raw
    mov     x0, sp
    adr     x1, opt_dump_debug
    ldr     x1, [x1]
    adr     x2, dbg_f_final_w
    bl      join_path
    mov     x0, sp
    ldr     x1, [x19, #TRN_PARAMS]
    ldr     x2, [x19, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    bl      write_file_raw
    add     sp, sp, #512
    ldp     x19, x30, [sp], #16
    ret

// ============================================================================
// LOGGING & HELPERS
// ============================================================================

print_banner:
    stp     x19, x30, [sp, #-16]!
    adr     x19, g_trn
    mov     x0, #1
    adr     x1, msg_hdr_1
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_LAYERS]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_hdr_d
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_DIM]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_hdr_h
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_HEADS]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_hdr_ff
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_HIDDEN]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_hdr_v
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_VOCAB]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_hdr_p
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_N_PARAMS]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_nl
    mov     x2, #1
    bl      sys_write_all
    mov     x0, #1
    adr     x1, msg_hdr_2
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_BATCH]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_hdr_t
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_SEQ]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_hdr_steps
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_STEPS]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_hdr_thr
    bl      write_cstr
    mov     x0, #1
    adr     x9, opt_threads
    ldr     x1, [x9]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_hdr_tr
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_TRAIN_LEN]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_hdr_va
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_VAL_LEN]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_nl
    mov     x2, #1
    bl      sys_write_all
    ldp     x19, x30, [sp], #16
    ret

// void print_step_line(x0=step1, w1=has_val)
print_step_line:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x30, [sp, #16]
    mov     x20, x0                     // step1
    mov     x21, x1                     // has_val
    adr     x19, g_trn
    mov     x0, #1
    adr     x1, msg_step
    bl      write_cstr
    mov     x0, #1
    mov     x1, x20
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_slash
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #TRN_STEPS]
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_loss
    bl      write_cstr
    ldr     s0, [x19, #TRN_LAST_LOSS]
    fcvt    d0, s0
    mov     x0, #1
    bl      write_f64_4dp
    cbz     x21, .Lps_noval
    mov     x0, #1
    adr     x1, msg_val
    bl      write_cstr
    adr     x9, val_loss_tmp
    ldr     s0, [x9]
    fcvt    d0, s0
    mov     x0, #1
    bl      write_f64_4dp
.Lps_noval:
    mov     x0, #1
    adr     x1, msg_gnorm
    bl      write_cstr
    ldr     s0, [x19, #TRN_LAST_GNORM]
    fcvt    d0, s0
    mov     x0, #1
    bl      write_f64_2dp
    mov     x0, #1
    adr     x1, msg_lr
    bl      write_cstr
    ldr     s0, [x19, #TRN_LAST_LR]
    fcvt    d0, s0
    mov     x0, #1
    bl      write_f64_6dp
    // step time & tok/s
    adr     x9, tm_step_end
    ldr     x9, [x9]
    adr     x10, tm_step_start
    ldr     x10, [x10]
    sub     x9, x9, x10
    cbnz    x9, .Lps_st
    mov     x9, #1
.Lps_st:
    scvtf   d0, x9
    adr     x10, tm_tmp
    str     d0, [x10]
    mov     x0, #1
    adr     x1, msg_ms_sep
    bl      write_cstr
    adr     x10, tm_tmp
    ldr     d0, [x10]
    adr     x10, md_1e6
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #1
    bl      write_f64_2dp
    mov     x0, #1
    adr     x1, msg_ms_tps
    bl      write_cstr
    ldr     x9, [x19, #TRN_BT]
    scvtf   d0, x9
    adr     x10, md_1e9
    ldr     d1, [x10]
    fmul    d0, d0, d1
    adr     x10, tm_tmp
    ldr     d1, [x10]
    fdiv    d0, d0, d1
    mov     x0, #1
    bl      write_f64_2dp
    mov     x0, #1
    adr     x1, msg_tps_nl
    bl      write_cstr
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// void print_sample_block(x0=step_num)
print_sample_block:
    stp     x19, x30, [sp, #-32]!
    sub     sp, sp, #16
    mov     x19, x0
    movz    x9, #0x7C15
    movk    x9, #0x7F4A, lsl #16
    movk    x9, #0x79B9, lsl #32
    movk    x9, #0x9E37, lsl #48
    eor     x9, x9, x19
    orr     x9, x9, #1
    str     x9, [sp, #0]
    mov     x0, #1
    adr     x1, msg_samp_hdr
    bl      write_cstr
    mov     x0, #1
    mov     x1, x19
    bl      write_u64
    mov     x0, #1
    adr     x1, msg_samp_hdr2
    bl      write_cstr
    adr     x9, opt_prompt
    ldr     x0, [x9]
    adr     x9, opt_sample_tokens
    ldr     x1, [x9]
    adr     x9, opt_temp
    ldr     s0, [x9]
    adr     x9, opt_topp
    ldr     s1, [x9]
    mov     x2, sp
    bl      gpt_sample
    mov     x0, #1
    adr     x1, msg_samp_end
    bl      write_cstr
    add     sp, sp, #16
    ldp     x19, x30, [sp], #32
    ret

// int64 sys_mkdir(x0=path)
sys_mkdir:
    mov     x1, x0
    mov     x0, #-100                   // AT_FDCWD
    mov     x2, #0755
    mov     x8, #SYS_mkdirat
    svc     #0
    ret

// void write_file_raw(x0=path, x1=buf, x2=len)
write_file_raw:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x20, x1
    mov     x21, x2
    bl      sys_openat_wr
    tst     x0, x0
    b.mi    .Lwfr_done
    mov     x19, x0
    mov     w0, w19
    mov     x1, x20
    mov     x2, x21
    bl      sys_write_all
    mov     x0, x19
    bl      sys_close
.Lwfr_done:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// void join_path(x0=out, x1=dir, x2=file)
join_path:
.Ljp_d:
    ldrb    w9, [x1], #1
    cbz     w9, .Ljp_sep
    strb    w9, [x0], #1
    b       .Ljp_d
.Ljp_sep:
    mov     w9, #'/'
    strb    w9, [x0], #1
.Ljp_f:
    ldrb    w9, [x2], #1
    strb    w9, [x0], #1
    cbnz    w9, .Ljp_f
    ret

// float parse_f32_sci(x0=s) -> s0
parse_f32_sci:
    fmov    d0, xzr
    mov     x9, #10
    ucvtf   d1, x9                      // 10.0
    mov     x2, xzr                     // neg flag
    ldrb    w9, [x0]
    cmp     w9, #'-'
    b.ne    .Lpf_int
    mov     x2, #1
    add     x0, x0, #1
.Lpf_int:
    ldrb    w9, [x0]
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    .Lpf_dot
    fmul    d0, d0, d1
    ucvtf   d3, w9
    fadd    d0, d0, d3
    add     x0, x0, #1
    b       .Lpf_int
.Lpf_dot:
    ldrb    w9, [x0]
    cmp     w9, #'.'
    b.ne    .Lpf_exp
    add     x0, x0, #1
    movz    x9, #0x999A
    movk    x9, #0x9999, lsl #16
    movk    x9, #0x9999, lsl #32
    movk    x9, #0x3FB9, lsl #48
    fmov    d3, x9                      // 0.1
.Lpf_frac:
    ldrb    w9, [x0]
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    .Lpf_exp
    ucvtf   d4, w9
    fmul    d4, d4, d3
    fadd    d0, d0, d4
    movz    x9, #0x999A
    movk    x9, #0x9999, lsl #16
    movk    x9, #0x9999, lsl #32
    movk    x9, #0x3FB9, lsl #48
    fmov    d4, x9
    fmul    d3, d3, d4
    add     x0, x0, #1
    b       .Lpf_frac
.Lpf_exp:
    ldrb    w9, [x0]
    cmp     w9, #'e'
    b.eq    .Lpf_doexp
    cmp     w9, #'E'
    b.ne    .Lpf_sign
.Lpf_doexp:
    add     x0, x0, #1
    mov     x3, xzr                     // exp_neg
    ldrb    w9, [x0]
    cmp     w9, #'-'
    b.ne    .Lpf_plus
    mov     x3, #1
    add     x0, x0, #1
    b       .Lpf_enum
.Lpf_plus:
    cmp     w9, #'+'
    b.ne    .Lpf_enum
    add     x0, x0, #1
.Lpf_enum:
    mov     x4, xzr                     // exp val
.Lpf_elp:
    ldrb    w9, [x0]
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    .Lpf_eapp
    mov     x5, #10
    mul     x4, x4, x5
    add     x4, x4, x9
    add     x0, x0, #1
    b       .Lpf_elp
.Lpf_eapp:
    cbz     x4, .Lpf_sign
    mov     x9, #10
    ucvtf   d4, x9                      // 10.0
    cbz     x3, .Lpf_emul
    movz    x9, #0x999A
    movk    x9, #0x9999, lsl #16
    movk    x9, #0x9999, lsl #32
    movk    x9, #0x3FB9, lsl #48
    fmov    d4, x9                      // 0.1
.Lpf_emul:
    fmul    d0, d0, d4
    subs    x4, x4, #1
    b.ne    .Lpf_emul
.Lpf_sign:
    cbz     x2, .Lpf_f32
    fneg    d0, d0
.Lpf_f32:
    fcvt    s0, d0
    ret

// void write_f64_4dp(x0=fd, d0=val)
write_f64_4dp:
    mov     x1, #10000
    mov     x2, #4
    b       write_f64_ndp
// void write_f64_6dp(x0=fd, d0=val)
write_f64_6dp:
    movz    x1, #0x4240
    movk    x1, #0x0F, lsl #16          // 1000000
    mov     x2, #6
    // fallthrough
// void write_f64_ndp(x0=fd, x1=scale, x2=digits, d0=val)
write_f64_ndp:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    sub     sp, sp, #16
    mov     w19, w0                     // fd
    mov     x20, x1                     // scale
    mov     x21, x2                     // digits
    ucvtf   d1, x20
    fmul    d0, d0, d1
    mov     x9, #1
    ucvtf   d2, x9
    mov     x9, #2
    ucvtf   d3, x9
    fdiv    d2, d2, d3                  // 0.5
    fadd    d0, d0, d2
    fcvtzs  x9, d0
    cmp     x9, #0
    b.ge    .Lndp_pos
    mov     x9, xzr
.Lndp_pos:
    udiv    x10, x9, x20                // int
    msub    x22, x10, x20, x9           // frac
    mov     w0, w19
    mov     x1, x10
    bl      write_u64
    mov     w9, #'.'
    strb    w9, [sp]
    mov     x9, x22                     // frac
    mov     x10, x21                    // digits counter
    mov     x11, #10
.Lndp_dig:
    udiv    x12, x9, x11
    msub    x13, x12, x11, x9
    add     w13, w13, #'0'
    strb    w13, [sp, x10]
    mov     x9, x12
    subs    x10, x10, #1
    b.ne    .Lndp_dig
    mov     w0, w19
    mov     x1, sp
    add     x2, x21, #1
    bl      sys_write_all
    add     sp, sp, #16
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
.section .rodata
.balign 8
md_1e6:     .xword 0x412E848000000000
md_1e9:     .xword 0x41CDCD6500000000

flg_data:          .asciz "--data"
flg_steps:         .asciz "--steps"
flg_batch:         .asciz "--batch"
flg_seq:           .asciz "--seq"
flg_dim:           .asciz "--dim"
flg_layers:        .asciz "--layers"
flg_heads:         .asciz "--heads"
flg_hidden:        .asciz "--hidden"
flg_lr:            .asciz "--lr"
flg_wd:            .asciz "--wd"
flg_grad_clip:     .asciz "--grad-clip"
flg_warmup:        .asciz "--warmup"
flg_seed:          .asciz "--seed"
flg_t:             .asciz "-t"
flg_eval_every:    .asciz "--eval-every"
flg_eval_batches:  .asciz "--eval-batches"
flg_log_every:     .asciz "--log-every"
flg_sample_every:  .asciz "--sample-every"
flg_sample_tokens: .asciz "--sample-tokens"
flg_temp:          .asciz "--temp"
flg_topp:          .asciz "--topp"
flg_save:          .asciz "--save"
flg_load:          .asciz "--load"
flg_sample_only:   .asciz "--sample-only"
flg_prompt:        .asciz "--prompt"
flg_dump_debug:    .asciz "--dump-debug"
flg_h:             .asciz "-h"
flg_help:          .asciz "--help"

def_prompt:        .byte 10, 0
dbg_f_meta:        .asciz "meta.bin"
dbg_f_init_w:      .asciz "init_weights.bin"
dbg_f_bx:          .asciz "batch_x.bin"
dbg_f_by:          .asciz "batch_y.bin"
dbg_f_g0:          .asciz "step0_grads.bin"
dbg_f_losses:      .asciz "losses.bin"
dbg_f_lrs:         .asciz "lrs.bin"
dbg_f_final_w:     .asciz "final_weights.bin"

msg_nl:            .byte 10
msg_hdr_1:         .asciz "[asm-gpt-train] Pure AArch64 Mini-GPT (FP32 NEON, zero libc) | L="
msg_hdr_d:         .asciz " D="
msg_hdr_h:         .asciz " H="
msg_hdr_ff:        .asciz " FF="
msg_hdr_v:         .asciz " V="
msg_hdr_p:         .asciz " params="
msg_hdr_2:         .asciz "[asm-gpt-train] B="
msg_hdr_t:         .asciz " T="
msg_hdr_steps:     .asciz " steps="
msg_hdr_thr:       .asciz " threads="
msg_hdr_tr:        .asciz " train_tok="
msg_hdr_va:        .asciz " val_tok="
msg_init_val:      .asciz "[asm-gpt-train] step 0 (init) | val_loss="
msg_step:          .asciz "step "
msg_slash:         .asciz "/"
msg_loss:          .asciz " | train_loss="
msg_val:           .asciz " | val_loss="
msg_gnorm:         .asciz " | gnorm="
msg_lr:            .asciz " | lr="
msg_ms_sep:        .asciz " | "
msg_ms_tps:        .asciz " ms ("
msg_tps_nl:        .ascii " tok/s)\n"
                   .byte 0
msg_samp_hdr:      .asciz "--- sample @ step "
msg_samp_hdr2:     .ascii " ---\n"
                   .byte 0
msg_samp_end:      .ascii "\n--- end sample ---\n"
                   .byte 0
msg_saved:         .asciz "[asm-gpt-train] saved checkpoint: "
msg_done_1:        .asciz "[asm-gpt-train] done: "
msg_done_2:        .asciz " steps in "
msg_done_3:        .asciz " s ("
msg_done_4:        .asciz " ms/step, "
msg_done_5:        .asciz " train tok/s, threads="
msg_close_nl:      .ascii ")\n"
                   .byte 0
msg_err_need_load: .ascii "error: --sample-only requires --load <ckpt>\n"
                   .byte 0
msg_err_data:      .ascii "error: failed to load dataset\n"
                   .byte 0
msg_err_ckpt:      .ascii "error: failed to load checkpoint\n"
                   .byte 0
msg_err_save:      .ascii "error: failed to save checkpoint\n"
                   .byte 0
msg_err_oom:       .ascii "error: mmap arena allocation failed\n"
                   .byte 0
msg_usage:
    .ascii "asm-gpt-train-aarch64 (pure AArch64 NEON Mini-GPT trainer & sampler, zero libc)\n"
    .ascii "Usage: asm-gpt-train --data <file> [options]\n"
    .ascii "       asm-gpt-train --load <ckpt> --sample-only --prompt \"ROMEO:\\n\" [options]\n"
    .ascii "  --data <path>         Dataset text file (auto 90%/10% train/val split)\n"
    .ascii "  --steps <N>           Training steps (default: 1500)\n"
    .ascii "  --batch <B>           Batch size (default: 16)\n"
    .ascii "  --seq <T>             Sequence length (default: 128)\n"
    .ascii "  --dim <D>             Model dimension, mult of 16 (default: 192)\n"
    .ascii "  --layers <L>          Transformer layers (default: 6)\n"
    .ascii "  --heads <H>           Attention heads, head_dim mult of 16 (default: 6)\n"
    .ascii "  --hidden <FF>         SwiGLU hidden dim, mult of 16 (default: 512)\n"
    .ascii "  --lr <float>          Peak learning rate (default: 0.001)\n"
    .ascii "  --wd <float>          AdamW weight decay on 2D weights (default: 0.1)\n"
    .ascii "  --grad-clip <float>   Global L2 gradient clip (default: 1.0)\n"
    .ascii "  --warmup <N>          Warmup steps (default: min(100, steps/10))\n"
    .ascii "  --seed <uint>         PRNG seed (default: 42)\n"
    .ascii "  -t <threads>          CPU thread count (default: 16)\n"
    .ascii "  --eval-every <K>      Val loss eval interval (default: 100)\n"
    .ascii "  --eval-batches <K>    Val eval batch count (default: 20)\n"
    .ascii "  --log-every <K>       Step log interval (default: 50)\n"
    .ascii "  --sample-every <K>    Live sample interval (default: 250)\n"
    .ascii "  --sample-tokens <M>   Generated chars per sample (default: 200)\n"
    .ascii "  --temp <float>        Sampling temperature, 0=greedy (default: 0.8)\n"
    .ascii "  --topp <float>        Top-p threshold (default: 0.95)\n"
    .ascii "  --save <path>         Save binary checkpoint (.gptckpt)\n"
    .ascii "  --load <path>         Load binary checkpoint (.gptckpt)\n"
    .ascii "  --sample-only         Generate from loaded checkpoint without training\n"
    .ascii "  --prompt <str>        Sampling prompt (supports \\n escapes)\n"
    .ascii "  --dump-debug <dir>    Dump weights/batch/grads/losses for PyTorch verify\n"
    .byte 0

.section .bss
.balign 8
opt_data:          .skip 8
opt_save:          .skip 8
opt_load:          .skip 8
opt_dump_debug:    .skip 8
opt_prompt:        .skip 8
opt_threads:       .skip 8
opt_eval_every:    .skip 8
opt_eval_batches:  .skip 8
opt_log_every:     .skip 8
opt_sample_every:  .skip 8
opt_sample_tokens: .skip 8
opt_seed:          .skip 8
opt_temp:          .skip 4
opt_topp:          .skip 4
cur_lr:            .skip 4
val_loss_tmp:      .skip 4
tm_train_start:    .skip 8
tm_train_end:      .skip 8
tm_step_start:     .skip 8
tm_step_end:       .skip 8
tm_tmp:            .skip 8
.balign 64
dbg_losses:        .skip 4096 * 4
dbg_lrs:           .skip 4096 * 4
