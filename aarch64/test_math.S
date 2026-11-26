// Standalone AArch64 harness for scripts/test_math.py.
// Binary protocol is identical to 01-qwen3-inference/test_math.asm.
    .include "constants.inc"

    .equ IN_TOTAL_BYTES, (2304 + 576 + 544)

    .extern sys_write_all
    .extern sys_exit_group
    .extern fast_expf_avx2
    .extern fast_sincosf
    .extern init_rope_freqs
    .extern rmsnorm_avx2
    .extern silu_mul_avx2
    .extern matmul_set_fp16
    .extern quantize_x_q8_0
    .extern matmul_q8_0_range

    .text
    .global _start

read_all:
    stp     x19, x20, [sp, #-16]!
    mov     x19, x0
    mov     x20, x1
.Lread_lp:
    cbz     x20, .Lread_done
    mov     x0, #0
    mov     x1, x19
    mov     x2, x20
    mov     x8, #SYS_read
    svc     #0
    cmn     x0, #4
    b.eq    .Lread_lp
    cmp     x0, #0
    b.le    .Lread_done
    add     x19, x19, x0
    sub     x20, x20, x0
    b       .Lread_lp
.Lread_done:
    ldp     x19, x20, [sp], #16
    ret

_start:
    adr     x0, in_exp
    mov     x1, #IN_TOTAL_BYTES
    bl      read_all

    // 1. exp: 64 floats, four NEON lanes per call
    mov     x19, #0
.Lexp_lp:
    cmp     x19, #256
    b.hs    .Ldo_sincos
    adr     x21, in_exp
    add     x21, x21, x19
    ldr     q0, [x21]
    bl      fast_expf_avx2
    adr     x21, out_exp
    add     x21, x21, x19
    str     q0, [x21]
    add     x19, x19, #16
    b       .Lexp_lp

    // 2. sincos: 64 scalar floats
.Ldo_sincos:
    mov     x19, #0
.Lsc_lp:
    cmp     x19, #64
    b.hs    .Ldo_rope
    adr     x21, in_sc
    ldr     s0, [x21, x19, lsl #2]
    bl      fast_sincosf
    adr     x21, out_sin
    str     s0, [x21, x19, lsl #2]
    adr     x21, out_cos
    str     s1, [x21, x19, lsl #2]
    add     x19, x19, #1
    b       .Lsc_lp

    // 3. init_rope_freqs(out_rope, 128, 1000000.0f)
.Ldo_rope:
    adr     x0, out_rope
    mov     x1, #128
    ldr     s0, f_theta
    bl      init_rope_freqs

    // 4. rmsnorm_avx2(out_rms, in_rms_x, in_rms_w, 128, 1e-6f)
    adr     x0, out_rms
    adr     x1, in_rms_x
    adr     x2, in_rms_w
    mov     x3, #128
    ldr     s0, f_eps
    bl      rmsnorm_avx2

    // 5. silu_mul_avx2(in_gate, in_up, 64)
    adr     x0, in_gate
    adr     x1, in_up
    mov     x2, #64
    bl      silu_mul_avx2

    // 6. quantize x and run both v1/v2 matmul paths
    adr     x0, in_mm_x
    mov     x1, #64
    bl      quantize_x_q8_0

    mov     x0, #0
    bl      matmul_set_fp16
    adr     x0, in_mm_w
    adr     x1, in_mm_x
    adr     x2, out_mm
    mov     x3, #64
    mov     x4, #0
    mov     x5, #8
    bl      matmul_q8_0_range

    mov     x0, #1
    bl      matmul_set_fp16
    adr     x0, in_mm_w16
    adr     x1, in_mm_x
    adr     x2, out_mm16
    mov     x3, #64
    mov     x4, #0
    mov     x5, #8
    bl      matmul_q8_0_range

    // 7. Emit raw output blocks in protocol order
    mov     x0, #1
    adr     x1, out_exp
    mov     x2, #256
    bl      sys_write_all
    mov     x0, #1
    adr     x1, out_sin
    mov     x2, #256
    bl      sys_write_all
    mov     x0, #1
    adr     x1, out_cos
    mov     x2, #256
    bl      sys_write_all
    mov     x0, #1
    adr     x1, out_rope
    mov     x2, #512
    bl      sys_write_all
    mov     x0, #1
    adr     x1, out_rms
    mov     x2, #512
    bl      sys_write_all
    mov     x0, #1
    adr     x1, in_gate
    mov     x2, #256
    bl      sys_write_all
    mov     x0, #1
    adr     x1, out_mm
    mov     x2, #32
    bl      sys_write_all
    mov     x0, #1
    adr     x1, out_mm16
    mov     x2, #32
    bl      sys_write_all

    mov     x0, #0
    bl      sys_exit_group

    .section .rodata
    .balign 4
f_theta: .float 1000000.0
f_eps:   .float 1.0e-6

    .section .bss
    .balign 64
in_exp:    .skip 256
in_sc:     .skip 256
in_rms_x:  .skip 512
in_rms_w:  .skip 512
in_gate:   .skip 256
in_up:     .skip 256
in_mm_x:   .skip 256
in_mm_w:   .skip 576
in_mm_w16: .skip 544

    .balign 64
out_exp:   .skip 256
out_sin:   .skip 256
out_cos:   .skip 256
out_rope:  .skip 512
out_rms:   .skip 512
out_mm:    .skip 32
out_mm16:  .skip 32

    .section .note.GNU-stack,"",@progbits
