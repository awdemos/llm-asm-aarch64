// test_model.S — model-header and tokenizer-table smoke test
// Usage: test_model <model.asmbin>
// Writes 10 raw little-endian u64 values from g_ctx to stdout.
.include "constants.inc"

.extern model_init
.extern model_free
.extern sys_write_all
.extern sys_exit_group
.extern g_ctx

.section .bss
.balign 16
buf:    .skip 80

.section .text
.global _start
_start:
    ldr     x0, [sp, #16]       // argv[1]
    cbz     x0, .Lfail
    mov     x1, xzr             // max_seq_override = 0
    bl      model_init
    tst     x0, x0
    b.mi    .Lfail

    adr     x9, g_ctx
    adr     x10, buf
    ldr     x11, [x9, #CTX_DIM]
    str     x11, [x10]
    ldr     x11, [x9, #CTX_HIDDEN_DIM]
    str     x11, [x10, #8]
    ldr     x11, [x9, #CTX_N_LAYERS]
    str     x11, [x10, #16]
    ldr     x11, [x9, #CTX_N_HEADS]
    str     x11, [x10, #24]
    ldr     x11, [x9, #CTX_N_KV_HEADS]
    str     x11, [x10, #32]
    ldr     x11, [x9, #CTX_VOCAB_SIZE]
    str     x11, [x10, #40]
    ldr     x11, [x9, #CTX_HT_MASK]
    str     x11, [x10, #48]
    ldr     x11, [x9, #CTX_MMAP_SIZE]
    str     x11, [x10, #56]
    ldr     w11, [x9, #CTX_FP16_SCALES]
    str     x11, [x10, #64]
    ldr     w11, [x9, #CTX_SCALE_SHIFT]
    str     x11, [x10, #72]

    bl      model_free
    mov     x0, #1
    adr     x1, buf
    mov     x2, #80
    bl      sys_write_all
    mov     x0, xzr
    bl      sys_exit_group
.Lfail:
    mov     x0, #1
    bl      sys_exit_group
