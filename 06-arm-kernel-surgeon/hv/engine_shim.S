// ============================================================================
// engine_shim.S — bare-metal runtime glue between the ARM surgeon (EL2) and
// the zero-libc Qwen3 engine (aarch64/{math,matmul,threads,tokenizer,
// transformer}.S, built with BARE_METAL=1).
//
// Provides the sys_* surface the engine expects (bump allocator over the
// surgeon arena, PL011 console output, stubs) plus a minimal one-shot greedy
// inference driver (prefill + decode, tokens streamed to the console).
// ============================================================================

.include "constants.inc"

.equ PL011_BASE, 0x09000000
.equ UART_DR,    0x00
.equ UART_FR,    0x18

.extern g_ctx
.extern transformer_forward
.extern argmax_f32
.extern tok_write_stdout

.section .text

// ----------------------------------------------------------------------------
// shim_mem_init(x0 = arena base, x1 = arena end)
// ----------------------------------------------------------------------------
.global shim_mem_init
shim_mem_init:
    adr     x9, g_heap_cur
    str     x0, [x9]
    adr     x9, g_heap_base
    str     x0, [x9]
    adr     x9, g_heap_end
    str     x1, [x9]
    ret

// ----------------------------------------------------------------------------
// void *sys_mmap_anon(uint64 size) -> x0 = addr or -1 (bump, 64B align, zeroed)
// ----------------------------------------------------------------------------
.global sys_mmap_anon
sys_mmap_anon:
    add     x0, x0, #63
    and     x0, x0, #-64
    adr     x9, g_heap_cur
    ldr     x10, [x9]
    add     x11, x10, x0
    adr     x12, g_heap_end
    ldr     x12, [x12]
    cmp     x11, x12
    b.hi    .Lmm_fail
    str     x11, [x9]
    mov     x9, x10
.Lmm_zero:
    cmp     x9, x11
    b.hs    .Lmm_done
    str     xzr, [x9], #8
    b       .Lmm_zero
.Lmm_done:
    mov     x0, x10
    ret
.Lmm_fail:
    mov     x0, #-1
    ret

// int64 sys_munmap(void *addr, uint64 size) -> 0 (no-op)
.global sys_munmap
sys_munmap:
    mov     x0, xzr
    ret

// ----------------------------------------------------------------------------
// int64 sys_write_all(int fd, const void *buf, uint64 len) -> 0 (PL011)
// ----------------------------------------------------------------------------
.global sys_write_all
sys_write_all:
    mov     x0, x1
    mov     x1, x2
    b       console_write

// uint64 sys_clock_ns(void) -> 0 (no timer at EL2; stats unused)
.global sys_clock_ns
sys_clock_ns:
    mov     x0, xzr
    ret

// ----------------------------------------------------------------------------
// console_write(x0 = buf, x1 = len) — raw PL011, no locking (single writer
// at a time by construction: worker prints while boot CPU waits)
// ----------------------------------------------------------------------------
.global console_write
console_write:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
.Lcw:
    cbz     x20, .Lcw_done
    ldrb    w0, [x19], #1
    sub     x20, x20, #1
    bl      shim_putc
    b       .Lcw
.Lcw_done:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// write_cstr(x0 = fd (ignored), x1 = NUL-terminated string)
.global write_cstr
write_cstr:
    mov     x19, x1
.Lwc:
    ldrb    w0, [x19], #1
    cbz     w0, .Lwc_done
    bl      shim_putc
    b       .Lwc
.Lwc_done:
    ret

// shim_putc(w0)
shim_putc:
    ldr     x9, =PL011_BASE
.Lpc:
    ldr     w10, [x9, #UART_FR]
    tbnz    w10, #5, .Lpc
    str     w0, [x9, #UART_DR]
    ret

// uint64 str_len(x0 = s)
.global str_len
str_len:
    mov     x9, x0
.Lsl:
    ldrb    w10, [x9], #1
    cbnz    w10, .Lsl
    sub     x0, x9, x0
    sub     x0, x0, #1
    ret

// uint64 str_eq(x0 = a, x1 = b) -> 1/0
.global str_eq
str_eq:
.Lse:
    ldrb    w9, [x0], #1
    ldrb    w10, [x1], #1
    cmp     w9, w10
    b.ne    .Lse_no
    cbnz    w9, .Lse
    mov     w0, #1
    ret
.Lse_no:
    mov     w0, #0
    ret

// ----------------------------------------------------------------------------
// pick_next_token_k: greedy argmax over g_ctx logits
// ----------------------------------------------------------------------------
.global pick_next_token_k
pick_next_token_k:
    adr     x9, g_ctx
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_VOCAB_SIZE]
    b       argmax_f32

// ----------------------------------------------------------------------------
// run_inference(x0 = n_prompt_toks): prefill g_prompt_toks, then greedy
// decode up to opt_max_tok tokens (or EOS), streaming each to the console.
// One-shot: caller resets g_chat_pos beforehand.
// ----------------------------------------------------------------------------
.global run_inference
run_inference:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    mov     x19, x0                     // n_toks
    adr     x24, g_ctx
    // clamp to CTX_MAX_SEQ
    ldr     x9, [x24, #CTX_MAX_SEQ]
    cmp     x19, x9
    b.ls    .Lri_len_ok
    mov     x19, x9
.Lri_len_ok:
    // PREFILL
    adr     x9, g_chat_pos
    ldr     x21, [x9]                   // pos
    mov     x20, xzr                    // i
    adr     x22, g_prompt_toks
.Lri_prefill:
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
    b       .Lri_prefill
.Lri_prefill_done:
    bl      pick_next_token_k
    mov     x22, x0
    // DECODE
    adr     x9, opt_max_tok
    ldr     x20, [x9]                   // max tokens
    mov     x23, xzr                    // n_gen
.Lri_decode:
    cmp     x23, x20
    b.hs    .Lri_done
    ldr     x9, [x24, #CTX_EOS_1]
    cmp     x22, x9
    b.eq    .Lri_done
    ldr     x9, [x24, #CTX_EOS_2]
    cmp     x22, x9
    b.eq    .Lri_done
    mov     x0, x22
    bl      tok_write_stdout            // stream token to console
    add     x23, x23, #1
    mov     x0, x22
    mov     x1, x21
    mov     x2, #1
    bl      transformer_forward
    add     x21, x21, #1
    bl      pick_next_token_k
    mov     x22, x0
    b       .Lri_decode
.Lri_done:
    adr     x9, g_chat_pos
    str     x21, [x9]
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ============================================================================
.section .bss
.balign 8
.global g_heap_base, g_heap_cur, g_heap_end
g_heap_base:    .skip 8
g_heap_cur:     .skip 8
g_heap_end:     .skip 8
.global g_chat_pos, opt_max_tok
g_chat_pos:     .skip 8
opt_max_tok:    .skip 8
.global g_prompt_toks
g_prompt_toks:  .skip MAX_PROMPT_TOKENS * 4
