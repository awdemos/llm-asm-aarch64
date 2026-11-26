# ============================================================================
# test_model.S - Native AArch64 model-header smoke test
# Usage: test_model models/qwen3-0.6b-q8_0.asmbin
# ============================================================================

.include "constants.inc"

.extern g_ctx
.extern model_init
.extern model_free
.extern sys_write_all
.extern sys_exit_group

.section .text
.global _start

_start:
    add     x1, sp, #8                  // &argv[0]
    ldr     x0, [x1, #8]                // argv[1] = model path
    mov     x1, #0                      // no max_seq override
    bl      model_init
    cmp     x0, #0
    b.eq    .Lloaded
    mov     x0, #1
    bl      sys_exit_group

.Lloaded:
    ldr     x19, =g_ctx
    sub     sp, sp, #96
    mov     x20, sp
    ldr     x9, [x19, #CTX_DIM]
    str     x9, [x20], #8
    ldr     x9, [x19, #CTX_HIDDEN_DIM]
    str     x9, [x20], #8
    ldr     x9, [x19, #CTX_N_LAYERS]
    str     x9, [x20], #8
    ldr     x9, [x19, #CTX_N_HEADS]
    str     x9, [x20], #8
    ldr     x9, [x19, #CTX_N_KV_HEADS]
    str     x9, [x20], #8
    ldr     x9, [x19, #CTX_VOCAB_SIZE]
    str     x9, [x20], #8
    ldr     x9, [x19, #CTX_HT_MASK]
    str     x9, [x20], #8
    ldr     x9, [x19, #CTX_MMAP_SIZE]
    str     x9, [x20], #8
    ldr     w9, [x19, #CTX_FP16_SCALES]
    str     x9, [x20], #8
    ldr     w9, [x19, #CTX_SCALE_SHIFT]
    str     x9, [x20]

    mov     x0, #1
    mov     x1, sp
    mov     x2, #80
    bl      sys_write_all

    add     sp, sp, #96
    bl      model_free
    mov     x0, #0
    bl      sys_exit_group
