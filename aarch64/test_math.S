// ============================================================================
// test_math.S — Zero-libc standalone binary to unit-test pure-asm math
// primitives (fast_expf_avx2, fast_sincosf, init_rope_freqs, rmsnorm_avx2,
// silu_mul_avx2, quantize_x_q8_0, matmul_q8_0_range) against Python.
// AArch64 port of 01-qwen3-inference/test_math.asm (FAST_Q8=1 only).
//
// Protocol: reads raw float32 inputs from stdin, writes raw float32 outputs
// to stdout:
//   stdin : [64 floats for exp] [64 floats for sincos] [128 floats x + 128 floats w for rmsnorm]
//           [64 floats gate + 64 floats up for silu_mul]
//           [64 floats x_vec + 8x64 Q8_0 v1 fp32-scale rows (8*72=576B)
//            + 8x64 Q8_0 v2 fp16-scale rows (8*68=544B)]
//   stdout: [64 exp_out] [64 sin_out] [64 cos_out] [64 rope_inv_freq f64 (512B)]
//           [128 rmsnorm_out] [64 silu_out] [8 matmul_v1_out] [8 matmul_v2_out]
// ============================================================================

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

.section .text
.global _start

// read_all(buf=x0, len=x1)
read_all:
    stp     x19, x20, [sp, #-16]!
    mov     x19, x0
    mov     x20, x1
.lp:
    cbz     x20, .done
    mov     x0, #0              // stdin
    mov     x1, x19
    mov     x2, x20
    mov     x8, #SYS_read
    svc     #0
    cmn     x0, #4              // EINTR
    b.eq    .lp
    cmp     x0, #0
    b.le    .done
    add     x19, x19, x0
    sub     x20, x20, x0
    b       .lp
.done:
    ldp     x19, x20, [sp], #16
    ret

_start:
    // Read all test inputs in one chunk (in_exp .. in_mm_w16 are contiguous)
    adr     x0, in_exp
    mov     x1, #IN_TOTAL_BYTES
    bl      read_all

    // 1. fast_expf_avx2 on 64 floats (16 iterations of 4 floats)
    mov     x19, xzr
.exp_lp:
    cmp     x19, #256
    b.hs    .do_sincos
    adr     x9, in_exp
    ldr     q0, [x9, x19]
    bl      fast_expf_avx2
    adr     x9, out_exp
    str     q0, [x9, x19]
    add     x19, x19, #16
    b       .exp_lp

    // 2. fast_sincosf on 64 floats
.do_sincos:
    mov     x19, xzr
.sc_lp:
    cmp     x19, #64
    b.hs    .do_rope
    adr     x9, in_sc
    ldr     s0, [x9, x19, lsl #2]
    bl      fast_sincosf        // s0=sin, s1=cos
    adr     x9, out_sin
    str     s0, [x9, x19, lsl #2]
    adr     x9, out_cos
    str     s1, [x9, x19, lsl #2]
    add     x19, x19, #1
    b       .sc_lp

    // 3. init_rope_freqs(out_rope, 128, 1000000.0f)
.do_rope:
    adr     x0, out_rope
    mov     x1, #128
    adr     x9, f_theta
    ldr     s0, [x9]
    bl      init_rope_freqs

    // 4. rmsnorm_avx2(out_rms, in_rms_x, in_rms_w, 128, 1e-6f)
    adr     x0, out_rms
    adr     x1, in_rms_x
    adr     x2, in_rms_w
    mov     x3, #128
    adr     x9, f_eps
    ldr     s0, [x9]
    bl      rmsnorm_avx2

    // 5. silu_mul_avx2(in_gate, in_up, 64) -> result left in in_gate
    adr     x0, in_gate
    adr     x1, in_up
    mov     x2, #64
    bl      silu_mul_avx2

    // 6. matmul_q8_0_range (8 rows x 64 cols): v1 fp32 scales + v2 fp16 scales
    adr     x0, in_mm_x
    mov     x1, #64
    bl      quantize_x_q8_0
    mov     x0, xzr
    bl      matmul_set_fp16
    adr     x0, in_mm_w
    adr     x1, in_mm_x
    adr     x2, out_mm
    mov     x3, #64             // K
    mov     x4, xzr             // r0 = 0
    mov     x5, #8              // r1 = 8
    bl      matmul_q8_0_range

    mov     x0, #1
    bl      matmul_set_fp16
    adr     x0, in_mm_w16
    adr     x1, in_mm_x
    adr     x2, out_mm16
    mov     x3, #64             // K
    mov     x4, xzr             // r0 = 0
    mov     x5, #8              // r1 = 8
    bl      matmul_q8_0_range

    // Write all outputs to stdout
    mov     x0, #1
    adr     x1, out_exp
    mov     x2, #256            // 64 f32
    bl      sys_write_all

    mov     x0, #1
    adr     x1, out_sin
    mov     x2, #256            // 64 f32
    bl      sys_write_all

    mov     x0, #1
    adr     x1, out_cos
    mov     x2, #256            // 64 f32
    bl      sys_write_all

    mov     x0, #1
    adr     x1, out_rope
    mov     x2, #512            // 64 f64
    bl      sys_write_all

    mov     x0, #1
    adr     x1, out_rms
    mov     x2, #512            // 128 f32
    bl      sys_write_all

    mov     x0, #1
    adr     x1, in_gate
    mov     x2, #256            // 64 f32
    bl      sys_write_all

    mov     x0, #1
    adr     x1, out_mm
    mov     x2, #32             // 8 f32 (v1 fp32 scales)
    bl      sys_write_all

    mov     x0, #1
    adr     x1, out_mm16
    mov     x2, #32             // 8 f32 (v2 fp16 scales)
    bl      sys_write_all

    mov     x0, xzr
    bl      sys_exit_group

.section .rodata
.balign 4
f_theta: .word 0x49742400     // 1000000.0f
f_eps:   .word 0x358637BD     // 1.0e-6f

.section .bss
.balign 64
// Contiguous input block (read in one read_all)
in_exp:    .skip 256           // 64 f32
in_sc:     .skip 256           // 64 f32
in_rms_x:  .skip 512           // 128 f32
in_rms_w:  .skip 512           // 128 f32
in_gate:   .skip 256           // 64 f32
in_up:     .skip 256           // 64 f32
in_mm_x:   .skip 256           // 64 f32
in_mm_w:   .skip 576           // 8 * (64 + 8) v1 fp32 scales
in_mm_w16: .skip 544           // 8 * (64 + 4) v2 fp16 scales

.balign 64
out_exp:   .skip 256
out_sin:   .skip 256
out_cos:   .skip 256
out_rope:  .skip 512
out_rms:   .skip 512
out_mm:    .skip 32
out_mm16:  .skip 32
