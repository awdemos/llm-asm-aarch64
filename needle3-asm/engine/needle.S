// needle3-asm — N5/N6: full Needle 3 inference engine (AArch64 NEON, fp32).
//
// Forward pass: embed -> engram_kv (5 sites) -> 20 mhc hyper-connection
// layers (Block: engram inject + GQA attention + Hadamard MLP) -> mean lanes
// -> final ZCRMSNorm -> tied-embedding logits. Greedy decode.
//
// Usage (from needle3-asm/):
//   ./build/needle 0      verify: run golden prompt, dump logits+intermediates
//   ./build/needle N      greedy-decode N tokens, write data/gen_ids.i32
//
// Verify against data/trace_*.f32 goldens (numpy_ref, validated vs oracle).

    .ifdef BAREMETAL
    .include "engine/sys_bare.inc"
    .else
    .include "engine/sys.inc"
    .endif
    .include "engine/kernels.inc"

    // load a 32-bit constant into a register
    .macro MOVL rd, val
        movz \rd, #((\val) & 0xFFFF)
        movk \rd, #(((\val) >> 16) & 0xFFFF), lsl #16
    .endm
    // rd = base + off (off may exceed the 12-bit add immediate range)
    .macro WSADD rd, base, off
        movz \rd, #((\off) & 0xFFFF)
        movk \rd, #(((\off) >> 16) & 0xFFFF), lsl #16
        add \rd, \base, \rd
    .endm

    // ---- constants ----
    .equ SQRT768,     0x41ddb3d7       // sqrt(768)
    .equ INV_SQRT768, 0x3d13cd3a       // 1/sqrt(768)
    .equ ENGRAM_PRIME, 0x01000193
    .equ TMAX,        256
    .equ T0,          99               // golden prompt length

    // ---- globals table (gt) offsets ----
    .equ GT_EMB,     0
    .equ GT_FINAL,   8
    .equ GT_Z0,      16
    .equ GT_POSTA,   24
    .equ GT_PREH,    32
    .equ GT_GATE,    40
    .equ GT_WQ,      48
    .equ GT_WK,      56
    .equ GT_WV,      64
    .equ GT_WG,      72
    .equ GT_WO,      80
    .equ GT_QN,      88
    .equ GT_KN,      96
    .equ GT_QT,      104
    .equ GT_KT,      112
    .equ GT_VT,      120
    .equ GT_PHIPRE,  128
    .equ GT_PHIPOST, 136
    .equ GT_PHIRES,  144
    .equ GT_BPRE,    152
    .equ GT_BPOST,   160
    .equ GT_BRES,    168
    .equ GT_APRE,    176
    .equ GT_APOST,   184
    .equ GT_ARES,    192
    .equ GT_H_W1A,   200
    .equ GT_H_W1B,   208
    .equ GT_H_W2A,   216
    .equ GT_H_W2B,   224
    .equ GT_H_W3A,   232
    .equ GT_H_W3B,   240
    .equ GT_H_D1,    248
    .equ GT_H_D2,    256
    .equ GT_H_D3,    264
    .equ GT_H_D4,    272
    .equ GT_H_B2,    280
    .equ GT_H_CONDV, 288
    .equ GT_H_CONDU, 296
    .equ GT_PERM1,   304
    .equ GT_PERM2,   312
    .equ GT_E0EMB,   320               // 5 sites x 4 ptrs, stride 32
    .equ GT_ROPEC,   480
    .equ GT_ROPES,   488
    .equ GT_DEBUG,   496
    .equ GT_NGEN,    504
    .equ GT_TOKF,    512
    .equ GT_TCUR,    520
    .equ GT_CPROBES, 528
    .equ GT_CGAIN,   536
    .equ GT_CQUERY,  544
    .equ GT_CROWB,   552
    .equ GT_CPROJ,   560
    .equ GT_CBIAS,   568
    .equ GT_CONF,    576
    .equ GT_SIZE,    592

    // ---- workspace offsets (TMAX rows) ----
    .equ W_X0,      0
    .equ W_STREAM,  W_X0 + TMAX*768*4
    .equ W_STREAM2, W_STREAM + TMAX*3072*4
    .equ W_NX,      W_STREAM2 + TMAX*3072*4
    .equ W_HPRE,    W_NX + TMAX*3072*4
    .equ W_HPOST,   W_HPRE + TMAX*4*4
    .equ W_U,       W_HPOST + TMAX*4*4
    .equ W_XW,      W_U + TMAX*768*4
    .equ W_SKIP,    W_XW + TMAX*768*4
    .equ W_XN,      W_SKIP + TMAX*768*4
    .equ W_ATTNOUT, W_XN + TMAX*768*4
    .equ W_Y,       W_ATTNOUT + TMAX*768*4
    .equ W_RES,     W_Y + TMAX*768*4
    .equ W_HRES,    W_RES + TMAX*16*4
    .equ W_TMP16,   W_HRES + TMAX*16*4
    .equ W_ATTNWS,  W_TMP16 + TMAX*16*4
    .equ W_MLPWS,   W_ATTNWS + TMAX*2914*4
    .equ W_FETCH,   W_MLPWS + TMAX*3080*4
    .equ W_EK,      W_FETCH + TMAX*768*4
    .equ W_EV,      W_EK + 5*TMAX*768*4
    .equ W_RX,      W_EV + 5*TMAX*768*4
    .equ W_RE,      W_RX + TMAX*768*4
    .equ W_XMEAN,   W_RE + TMAX*768*4
    .equ W_XFIN,    W_XMEAN + TMAX*768*4
    .equ W_LOGITS,  W_XFIN + TMAX*768*4
    .equ W_IND,     W_LOGITS + TMAX*8192*4
    .equ W_TOK,     W_IND + TMAX*6*4
    .equ W_DBG,     W_TOK + TMAX*4
    .equ W_CELLS,   W_DBG + 20*TMAX*3072*4
    .equ W_SCORES,  W_CELLS + 21*TMAX*768*4
    .equ W_R,       W_SCORES + 84*TMAX*4
    .equ W_CONF,    W_R + 84*768*4
    // KV caches (fixed TMAX strides): per layer k(rope)/v(conv) + pre-conv qkv
    .equ W_KC,      W_CONF + 64
    .equ W_VC,      W_KC + 20*TMAX*96*4
    .equ W_QP,      W_VC + 20*TMAX*128*4
    .equ W_KP,      W_QP + 20*TMAX*576*4
    .equ W_VP,      W_KP + 20*TMAX*96*4
    .equ W_EVP,     W_VP + 20*TMAX*128*4
    .equ W_EKC,     W_EVP + 5*TMAX*768*4
    .equ W_EVC,     W_EKC + 5*TMAX*768*4
    .equ W_END,     W_EVC + 5*TMAX*768*4

    .section .bss
    .align 4
    .global gt
gt:     .skip GT_SIZE
wsp:    .skip 8
heap_ptr: .skip 8

    .section .text
    .ifndef BAREMETAL
    .global _start
_start:
    .endif
    .global needle_start
needle_start:
    ldr     x19, [sp]                  // argc
    cmp     x19, #2
    b.lt    .Lusage
    ldr     x0, [sp, #16]              // argv[1] = n_gen (0 = verify)
    bl      atoi
    cmp     x0, #TMAX-T0               // decode capacity guard
    b.ls    .Lngen_ok
    movz    x0, #TMAX-T0
.Lngen_ok:
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    str     x0, [x9, #GT_NGEN]

    // map all weights from the table
    adrp    x20, map_table
    add     x20, x20, :lo12:map_table
.Lmap:
    ldr     x0, [x20]                  // path
    cbz     x0, .Lmap_done
    ldr     x1, [x20, #8]              // bytes
    ldr     x21, [x20, #16]            // gt offset
    bl      map_file
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    str     x0, [x9, x21]
    .ifdef BAREMETAL
    adrp    x0, path_progress
    add     x0, x0, :lo12:path_progress
    adrp    x1, msg_dot
    add     x1, x1, :lo12:msg_dot
    movz    x2, #2
    bl      append_file
    .endif
    add     x20, x20, #24
    b       .Lmap
.Lmap_done:
    // map prompt ids file (T0 floats)
    adrp    x0, path_tokens
    add     x0, x0, :lo12:path_tokens
    movz    x1, #T0*4
    bl      map_file
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    str     x0, [x9, #GT_TOKF]

    // workspace
    movz    x0, #0x0000
    movk    x0, #3584, lsl #16         // 224 MB
    bl      alloc
    adrp    x9, wsp
    add     x9, x9, :lo12:wsp
    str     x0, [x9]

    // tokens: convert fp32 ids -> int32
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x10, [x9, #GT_TOKF]
    adrp    x9, wsp
    add     x9, x9, :lo12:wsp
    ldr     x11, [x9]
    WSADD   x14, x11, W_TOK
    mov     x11, x14
    mov     x12, xzr
.Ltok:
    cmp     x12, #T0
    b.ge    .Ltok_done
    ldr     s0, [x10, x12, lsl #2]
    fcvtzs  x13, s0
    str     w13, [x11, x12, lsl #2]
    add     x12, x12, #1
    b       .Ltok
.Ltok_done:

    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x0, [x9, #GT_NGEN]
    cbnz    x0, .Ldecode

    // ---- verify mode ----
    movz    x1, #1
    str     x1, [x9, #GT_DEBUG]
    str     x1, [x9, #GT_CONF]
    movz    x0, #T0
    bl      forward
    // write logits [T0,8192]
    adrp    x0, path_o_logits
    add     x0, x0, :lo12:path_o_logits
    adrp    x9, wsp
    add     x9, x9, :lo12:wsp
    ldr     x1, [x9]
    WSADD   x16, x1, W_LOGITS
    mov     x1, x16
    MOVL    x2, T0*8192*4
    bl      write_file
    // x_mean, x_final
    adrp    x0, path_o_xmean
    add     x0, x0, :lo12:path_o_xmean
    adrp    x9, wsp
    add     x9, x9, :lo12:wsp
    ldr     x1, [x9]
    WSADD   x16, x1, W_XMEAN
    mov     x1, x16
    MOVL    x2, T0*768*4
    bl      write_file
    adrp    x0, path_o_xfinal
    add     x0, x0, :lo12:path_o_xfinal
    adrp    x9, wsp
    add     x9, x9, :lo12:wsp
    ldr     x1, [x9]
    WSADD   x16, x1, W_XFIN
    mov     x1, x16
    MOVL    x2, T0*768*4
    bl      write_file
    // confidence head
    movz    x0, #T0
    bl      confidence
    adrp    x0, path_o_conf
    add     x0, x0, :lo12:path_o_conf
    adrp    x9, wsp
    add     x9, x9, :lo12:wsp
    ldr     x1, [x9]
    WSADD   x16, x1, W_CONF
    mov     x1, x16
    movz    x2, #4
    bl      write_file
    b       .Lexit

    // ---- decode mode (KV-cached single-position steps) ----
.Ldecode:
    .ifdef BAREMETAL
    adrp    x0, path_progress
    add     x0, x0, :lo12:path_progress
    adrp    x1, msg_d
    add     x1, x1, :lo12:msg_d
    movz    x2, #2
    bl      append_file
    .endif
    movz    x20, #0                    // t (position being processed)
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x21, [x9, #GT_NGEN]
    add     x21, x21, #T0
    sub     x21, x21, #1               // total steps = T0 + ngen - 1
.Lgen:
    cmp     x20, x21
    b.ge    .Lgen_done
    mov     x0, x20
    bl      decode_step
    cmp     x20, #T0-1
    b.lt    .Lgen_next
    // debug: dump logits at last prompt position
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lgen_nodbg
    adrp    x0, path_o_declog
    add     x0, x0, :lo12:path_o_declog
    adrp    x9, wsp
    add     x9, x9, :lo12:wsp
    ldr     x1, [x9]
    WSADD   x16, x1, W_LOGITS
    mov     x1, x16
    MOVL    x2, 8192*4
    bl      write_file
.Lgen_nodbg:
    // argmax logits -> tokens[t+1]
    adrp    x9, wsp
    add     x9, x9, :lo12:wsp
    ldr     x0, [x9]
    WSADD   x16, x0, W_LOGITS
    mov     x0, x16
    movz    x1, #8192
    bl      argmax
    adrp    x9, wsp
    add     x9, x9, :lo12:wsp
    ldr     x9, [x9]
    WSADD   x16, x9, W_TOK
    add     x9, x16, x20, lsl #2
    str     w0, [x9, #4]
.Lgen_next:
    .ifdef BAREMETAL
    adrp    x0, path_progress
    add     x0, x0, :lo12:path_progress
    adrp    x1, msg_dot
    add     x1, x1, :lo12:msg_dot
    movz    x2, #2
    bl      append_file
    .endif
    add     x20, x20, #1
    b       .Lgen
.Lgen_done:
    adrp    x0, path_o_gen
    add     x0, x0, :lo12:path_o_gen
    adrp    x9, wsp
    add     x9, x9, :lo12:wsp
    ldr     x1, [x9]
    WSADD   x16, x1, W_TOK
    mov     x1, x16
    add     x2, x21, #1
    lsl     x2, x2, #2
    bl      write_file

.Lexit:
    .ifdef BAREMETAL
    mov     x0, xzr
    b       exit
    .else
    mov     x0, xzr
    movz    x8, #SYS_exit
    svc     #0
    .endif

.Lusage:
    .ifdef BAREMETAL
    mov     x0, #1
    b       exit
    .else
    mov     x0, #1
    movz    x8, #SYS_exit
    svc     #0
    .endif

// ----------------------------------------------------------------------------
// forward(x0 = T)
// ----------------------------------------------------------------------------
forward:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                    // T
    adrp    x20, wsp
    add     x20, x20, :lo12:wsp
    ldr     x20, [x20]                 // ws
    adrp    x21, gt
    add     x21, x21, :lo12:gt
    str     x19, [x21, #GT_TCUR]

    // x0 = embed(tokens) * sqrt(768)
    WSADD   x0, x20, W_TOK
    ldr     x1, [x21, #GT_EMB]
    WSADD   x2, x20, W_X0
    mov     x3, x19
    bl      embed_gather

    // engram indices + per-site k/v
    WSADD   x0, x20, W_TOK
    mov     x1, x19
    WSADD   x2, x20, W_IND
    bl      engram_indices
    mov     x22, xzr                   // site
.Lfwd_eng:
    cmp     x22, #5
    b.ge    .Lfwd_eng_done
    mov     x0, x22
    mov     x1, x19
    bl      engram_site
    add     x22, x22, #1
    b       .Lfwd_eng
.Lfwd_eng_done:
    // debug: dump ek0/ev0 + indices
    ldr     x9, [x21, #GT_DEBUG]
    cbz     x9, .Lfwd_nodbg1
    adrp    x0, path_o_ek0
    add     x0, x0, :lo12:path_o_ek0
    WSADD   x1, x20, W_EK
    movz    x2, #768*4
    mul     x2, x19, x2
    movz    x9, #5
    mul     x2, x2, x9
    bl      write_file
    adrp    x0, path_o_ev0
    add     x0, x0, :lo12:path_o_ev0
    WSADD   x1, x20, W_EV
    movz    x2, #768*4
    mul     x2, x19, x2
    movz    x9, #5
    mul     x2, x2, x9
    bl      write_file
    adrp    x0, path_o_ind
    add     x0, x0, :lo12:path_o_ind
    WSADD   x1, x20, W_IND
    movz    x2, #6*4
    mul     x2, x19, x2
    bl      write_file
.Lfwd_nodbg1:

    // cells[0] = x0 (confidence)
    ldr     x9, [x21, #GT_CONF]
    cbz     x9, .Lfwd_nocell0
    WSADD   x0, x20, W_CELLS
    WSADD   x1, x20, W_X0
    movz    x2, #768
    mul     x2, x19, x2
    bl      fcopy
.Lfwd_nocell0:
    // stream = broadcast lanes of x0
    WSADD   x0, x20, W_X0
    WSADD   x1, x20, W_STREAM
    mov     x2, x19
    bl      bcast_lanes
    // debug: stream_init
    ldr     x9, [x21, #GT_DEBUG]
    cbz     x9, .Lfwd_layers
    adrp    x0, path_o_sinit
    add     x0, x0, :lo12:path_o_sinit
    WSADD   x1, x20, W_STREAM
    movz    x2, #3072*4
    mul     x2, x19, x2
    bl      write_file
.Lfwd_layers:
    mov     x22, xzr                   // li
.Lfwd_l:
    cmp     x22, #20
    b.ge    .Lfwd_tail
    mov     x0, x22
    bl      mhc_pre
    mov     x0, x22
    bl      block_full
    // debug l0: u + block_out
    ldr     x9, [x21, #GT_DEBUG]
    cbz     x9, .Lfwd_nodbg2
    cbnz    x22, .Lfwd_nodbg2
    adrp    x0, path_o_l0u
    add     x0, x0, :lo12:path_o_l0u
    WSADD   x1, x20, W_U
    movz    x2, #768*4
    mul     x2, x19, x2
    bl      write_file
    adrp    x0, path_o_l0bout
    add     x0, x0, :lo12:path_o_l0bout
    WSADD   x1, x20, W_Y
    movz    x2, #768*4
    mul     x2, x19, x2
    bl      write_file
.Lfwd_nodbg2:
    // y = block_out - u
    WSADD   x0, x20, W_Y
    WSADD   x1, x20, W_U
    movz    x2, #768
    mul     x2, x19, x2
    bl      sub_inplace
    mov     x0, x22
    bl      mhc_post
    // debug l0 stream
    ldr     x9, [x21, #GT_DEBUG]
    cbz     x9, .Lfwd_nodbg3
    cbnz    x22, .Lfwd_nodbg3
    adrp    x0, path_o_l0stream
    add     x0, x0, :lo12:path_o_l0stream
    WSADD   x1, x20, W_STREAM
    movz    x2, #3072*4
    mul     x2, x19, x2
    bl      write_file
.Lfwd_nodbg3:
    ldr     x9, [x21, #GT_CONF]
    cbz     x9, .Lfwd_nocell
    add     x9, x22, #1                // cell li+1
    movz    x10, #768*4
    mul     x10, x19, x10
    mul     x10, x9, x10
    WSADD   x1, x20, W_CELLS
    add     x1, x1, x10
    WSADD   x0, x20, W_STREAM
    mov     x2, x19
    bl      mean_lanes
.Lfwd_nocell:
    ldr     x9, [x21, #GT_DEBUG]
    cbz     x9, .Lfwd_nodbg4
    movz    x9, #3072*4
    mul     x9, x22, x9
    mul     x9, x19, x9                // li*T*3072*4? wrong order but commutes
    WSADD   x0, x20, W_DBG
    add     x0, x0, x9
    WSADD   x1, x20, W_STREAM
    movz    x2, #3072
    mul     x2, x19, x2
    bl      fcopy
.Lfwd_nodbg4:
    add     x22, x22, #1
    b       .Lfwd_l
.Lfwd_tail:
    ldr     x9, [x21, #GT_DEBUG]
    cbz     x9, .Lfwd_tail2
    adrp    x0, path_o_streams
    add     x0, x0, :lo12:path_o_streams
    WSADD   x1, x20, W_DBG
    MOVL    x2, 20*T0*3072*4
    bl      write_file
.Lfwd_tail2:
    // x_mean = mean lanes; x_final = zcrms(x_mean, final_scale)
    WSADD   x0, x20, W_STREAM
    WSADD   x1, x20, W_XMEAN
    mov     x2, x19
    bl      mean_lanes
    WSADD   x0, x20, W_XMEAN
    ldr     x1, [x21, #GT_FINAL]
    WSADD   x2, x20, W_XFIN
    mov     x3, x19
    movz    x4, #1
    movz    x5, #768
    bl      headnorm
    // logits = x_final @ emb^T  (last row only in decode mode)
    ldr     x9, [x21, #GT_DEBUG]
    cbnz    x9, .Lfwd_full_logits
    sub     x6, x19, #1                // decode: only last row
    b       .Lfwd_logits
.Lfwd_full_logits:
    mov     x6, xzr
.Lfwd_logits:
    WSADD   x0, x20, W_XFIN
    ldr     x1, [x21, #GT_EMB]
    WSADD   x2, x20, W_LOGITS
    mov     x3, x19
    movz    x4, #768
    movz    x5, #8192
    bl      matmul_T

    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// embed_gather(x0=tokens(int32), x1=emb, x2=out, x3=T): out[t] = emb[tok]*sqrt(768)
// ----------------------------------------------------------------------------
embed_gather:
    movz    w9, #(SQRT768 & 0xFFFF)
    movk    w9, #((SQRT768 >> 16) & 0xFFFF), lsl #16
    fmov    s2, w9
    dup     v2.4s, v2.s[0]
    mov     x9, xzr                    // t
.Leg_t:
    cmp     x9, x3
    b.ge    .Leg_done
    ldr     w10, [x0, x9, lsl #2]      // token id
    movz    x11, #3072
    mul     x10, x10, x11
    add     x10, x1, x10               // emb row
    mul     x11, x9, x11
    add     x11, x2, x11               // out row
    mov     x12, #192                  // 768 floats
.Leg_cp:
    ldr     q0, [x10], #16
    fmul    v0.4s, v0.4s, v2.4s
    str     q0, [x11], #16
    subs    x12, x12, #1
    b.ne    .Leg_cp
    add     x9, x9, #1
    b       .Leg_t
.Leg_done:
    ret

// ----------------------------------------------------------------------------
// rmsunit(x0=in, x1=out, x2=T, x3=rowlen): out = x / rms(x) per row (rowlen%4==0)
// ----------------------------------------------------------------------------
rmsunit:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2                    // T
    mov     x22, x3                    // rowlen
    movz    w9, #(EPS_BITS & 0xFFFF)
    movk    w9, #((EPS_BITS >> 16) & 0xFFFF), lsl #16
    fmov    s3, w9                     // eps
    fmov    s4, #1.0
    mov     x9, xzr
.Lru_t:
    cmp     x9, x21
    b.ge    .Lru_done
    movi    v0.4s, #0
    mov     x10, x19
    mov     x11, x22
.Lru_ss:
    cmp     x11, #4
    b.lt    .Lru_red
    ldr     q1, [x10], #16
    fmla    v0.4s, v1.4s, v1.4s
    sub     x11, x11, #4
    b       .Lru_ss
.Lru_red:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.2s, v0.2s, v0.2s
    ucvtf   s1, x22
    fdiv    s0, s0, s1
    fadd    s0, s0, s3
    fsqrt   s0, s0
    fdiv    s2, s4, s0                 // 1/rms
    dup     v2.4s, v2.s[0]
    mov     x10, x19
    mov     x11, x20
    mov     x12, x22
.Lru_nm:
    cmp     x12, #4
    b.lt    .Lru_next
    ldr     q1, [x10], #16
    fmul    v1.4s, v1.4s, v2.4s
    str     q1, [x11], #16
    sub     x12, x12, #4
    b       .Lru_nm
.Lru_next:
    lsl     x10, x22, #2
    add     x19, x19, x10
    add     x20, x20, x10
    add     x9, x9, #1
    b       .Lru_t
.Lru_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// lane_mix(x0=stream[T,4,768], x1=hpre[T,4], x2=u[T,768], x3=T)
// u[t,c] = sum_n hpre[t,n] * stream[t,n,c]
// ----------------------------------------------------------------------------
lane_mix:
    mov     x9, xzr                    // t
.Llm_t:
    cmp     x9, x3
    b.ge    .Llm_done
    lsl     x10, x9, #4                // t*16 bytes (4 floats)
    add     x10, x1, x10
    ldr     s16, [x10, #0]
    dup     v16.4s, v16.s[0]
    ldr     s17, [x10, #4]
    dup     v17.4s, v17.s[0]
    ldr     s18, [x10, #8]
    dup     v18.4s, v18.s[0]
    ldr     s19, [x10, #12]
    dup     v19.4s, v19.s[0]
    movz    x10, #12288
    mul     x10, x9, x10
    add     x10, x0, x10               // stream[t,0]
    movz    x11, #3072
    mul     x11, x9, x11
    add     x11, x2, x11               // u[t]
    mov     x12, xzr                   // c
.Llm_c:
    cmp     x12, #768
    b.ge    .Llm_tnext
    add     x13, x10, x12, lsl #2
    ldr     q0, [x13]                  // lane0
    add     x13, x13, #3072
    ldr     q1, [x13]                  // lane1
    add     x13, x13, #3072
    ldr     q2, [x13]                  // lane2
    add     x13, x13, #3072
    ldr     q3, [x13]                  // lane3
    fmul    v0.4s, v0.4s, v16.4s
    fmla    v0.4s, v1.4s, v17.4s
    fmla    v0.4s, v2.4s, v18.4s
    fmla    v0.4s, v3.4s, v19.4s
    add     x13, x11, x12, lsl #2
    str     q0, [x13]
    add     x12, x12, #4
    b       .Llm_c
.Llm_tnext:
    add     x9, x9, #1
    b       .Llm_t
.Llm_done:
    ret

// ----------------------------------------------------------------------------
// mean_lanes(x0=stream[T,4,768], x1=out[T,768], x2=T)
// ----------------------------------------------------------------------------
mean_lanes:
    mov     x9, xzr
.Lml_t:
    cmp     x9, x2
    b.ge    .Lml_done
    movz    x10, #12288
    mul     x10, x9, x10
    add     x10, x0, x10
    movz    x11, #3072
    mul     x11, x9, x11
    add     x11, x1, x11
    fmov    s4, #0.25
    dup     v4.4s, v4.s[0]
    mov     x12, xzr
.Lml_c:
    cmp     x12, #768
    b.ge    .Lml_tnext
    add     x13, x10, x12, lsl #2
    ldr     q0, [x13]
    add     x13, x13, #3072
    ldr     q1, [x13]
    add     x13, x13, #3072
    ldr     q2, [x13]
    add     x13, x13, #3072
    ldr     q3, [x13]
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    fmul    v0.4s, v0.4s, v4.4s
    add     x13, x11, x12, lsl #2
    str     q0, [x13]
    add     x12, x12, #4
    b       .Lml_c
.Lml_tnext:
    add     x9, x9, #1
    b       .Lml_t
.Lml_done:
    ret

// ----------------------------------------------------------------------------
// bcast_lanes(x0=x[T,768], x1=stream[T,4,768], x2=T)
// ----------------------------------------------------------------------------
bcast_lanes:
    mov     x9, xzr                    // t
.Lbl_t:
    cmp     x9, x2
    b.ge    .Lbl_done
    movz    x10, #3072
    mul     x10, x9, x10
    add     x10, x0, x10               // x[t]
    movz    x11, #12288
    mul     x11, x9, x11
    add     x11, x1, x11               // stream[t]
    mov     x12, #4                    // lanes
.Lbl_lane:
    mov     x13, x10                   // src
    mov     x14, #192                  // 768 floats
.Lbl_cp:
    ldr     q0, [x13], #16
    str     q0, [x11], #16
    subs    x14, x14, #1
    b.ne    .Lbl_cp
    subs    x12, x12, #1
    b.ne    .Lbl_lane
    add     x9, x9, #1
    b       .Lbl_t
.Lbl_done:
    ret

// ----------------------------------------------------------------------------
// matmul_T(x0=A[T,K], x1=B[N,K], x2=C[T,N], x3=T, x4=K, x5=N, x6=t_start)
// C[t,n] = sum_k A[t,k]*B[n,k]   K%4==0
// ----------------------------------------------------------------------------
matmul_T:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    mov     x19, x0                    // A
    mov     x20, x1                    // B
    mov     x21, x2                    // C
    mov     x22, x3                    // T
    mov     x23, x4                    // K
    mov     x24, x5                    // N
    mov     x25, x6                    // t
.Lmt_t:
    cmp     x25, x22
    b.ge    .Lmt_done
    mov     x9, xzr                    // n
.Lmt_n:
    cmp     x9, x24
    b.ge    .Lmt_tnext
    // dot K: A[t] . B[n]
    movz    x10, #0
    mul     x10, x25, x23
    add     x10, x19, x10, lsl #2      // A[t]
    mul     x11, x9, x23
    add     x11, x20, x11, lsl #2      // B[n]
    movi    v0.4s, #0
    mov     x12, x23
.Lmt_dot:
    ldr     q1, [x10], #16
    ldr     q2, [x11], #16
    fmla    v0.4s, v1.4s, v2.4s
    subs    x12, x12, #4
    b.ne    .Lmt_dot
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.2s, v0.2s, v0.2s
    mul     x10, x25, x24
    add     x10, x10, x9
    str     s0, [x21, x10, lsl #2]
    add     x9, x9, #1
    b       .Lmt_n
.Lmt_tnext:
    add     x25, x25, #1
    b       .Lmt_t
.Lmt_done:
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// argmax(x0=ptr, x1=n) -> x0 = index of max (fp32)
// ----------------------------------------------------------------------------
argmax:
    ldr     s1, [x0]
    mov     x2, xzr                    // idx
    mov     x3, #1
.Lam:
    cmp     x3, x1
    b.ge    .Lam_done
    ldr     s0, [x0, x3, lsl #2]
    fcmp    s0, s1
    b.le    .Lam_skip
    fmov    s1, s0
    mov     x2, x3
.Lam_skip:
    add     x3, x3, #1
    b       .Lam
.Lam_done:
    mov     x0, x2
    ret

// ----------------------------------------------------------------------------
// sinkhorn4(x0=in[T,16], x1=out[T,16], x2=T)
// linear-domain Sinkhorn: K = exp(in); 20x { K /= rowsum; K /= colsum }
// ----------------------------------------------------------------------------
sinkhorn4:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2                    // T
    mov     x22, xzr                   // t
.Lsh_t:
    cmp     x22, x21
    b.ge    .Lsh_done
    // K = exp(in - rowmax): per-row max subtraction avoids over/underflow
    lsl     x9, x22, #6                // t*64 bytes
    add     x10, x19, x9
    add     x11, x20, x9
    mov     x14, xzr                   // i
.Lsh_exp:
    cmp     x14, #4
    b.ge    .Lsh_expdone
    lsl     x9, x14, #4
    add     x12, x10, x9               // l[i]
    ldr     s0, [x12, #0]
    ldr     s1, [x12, #4]
    ldr     s2, [x12, #8]
    ldr     s3, [x12, #12]
    fmax    s0, s0, s1
    fmax    s2, s2, s3
    fmax    s0, s0, s2                 // rowmax
    dup     v4.4s, v0.s[0]
    ldr     q0, [x12]
    fsub    v0.4s, v0.4s, v4.4s
    bl      vexp4                      // clobbers w9
    lsl     x9, x14, #4
    add     x12, x11, x9
    str     q0, [x12]
    add     x14, x14, #1
    b       .Lsh_exp
.Lsh_expdone:
    // 20 iterations
    mov     x12, #20
.Lsh_it:
    // rows: K[i,:] /= sum
    mov     x13, xzr                   // i
.Lsh_row:
    cmp     x13, #4
    b.ge    .Lsh_cols
    lsl     x9, x22, #6
    add     x10, x20, x9
    lsl     x9, x13, #4
    add     x10, x10, x9               // K[i]
    ldr     s0, [x10, #0]
    ldr     s1, [x10, #4]
    ldr     s2, [x10, #8]
    ldr     s3, [x10, #12]
    fadd    s0, s0, s1
    fadd    s2, s2, s3
    fadd    s0, s0, s2
    fmov    s4, #1.0
    fdiv    s0, s4, s0
    ldr     q1, [x10]
    dup     v0.4s, v0.s[0]
    fmul    v1.4s, v1.4s, v0.4s
    str     q1, [x10]
    add     x13, x13, #1
    b       .Lsh_row
.Lsh_cols:
    // cols: K[:,j] /= sum
    mov     x13, xzr                   // j
.Lsh_col:
    cmp     x13, #4
    b.ge    .Lsh_itnext
    lsl     x9, x22, #6
    add     x10, x20, x9
    add     x10, x10, x13, lsl #2      // K[0,j]
    ldr     s0, [x10, #0]
    ldr     s1, [x10, #16]
    ldr     s2, [x10, #32]
    ldr     s3, [x10, #48]
    fadd    s0, s0, s1
    fadd    s2, s2, s3
    fadd    s0, s0, s2
    fmov    s4, #1.0
    fdiv    s0, s4, s0                 // 1/colsum
    ldr     s1, [x10, #0]
    fmul    s1, s1, s0
    str     s1, [x10, #0]
    ldr     s1, [x10, #16]
    fmul    s1, s1, s0
    str     s1, [x10, #16]
    ldr     s1, [x10, #32]
    fmul    s1, s1, s0
    str     s1, [x10, #32]
    ldr     s1, [x10, #48]
    fmul    s1, s1, s0
    str     s1, [x10, #48]
    add     x13, x13, #1
    b       .Lsh_col
.Lsh_itnext:
    subs    x12, x12, #1
    b.ne    .Lsh_it
    add     x22, x22, #1
    b       .Lsh_t
.Lsh_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// stream_update(x0=stream[T,4,768], x1=hres[T,16], x2=hpost[T,4],
//               x3=y[T,768], x4=out[T,4,768], x5=T)
// out[t,i,c] = sum_j hres[t,i,j]*stream[t,j,c] + hpost[t,i]*y[t,c]
// ----------------------------------------------------------------------------
stream_update:
    mov     x9, xzr                    // t
.Lsu_t:
    cmp     x9, x5
    b.ge    .Lsu_done
    mov     x10, xzr                   // i
.Lsu_i:
    cmp     x10, #4
    b.ge    .Lsu_tnext
    // hres[t,i,0..3]
    lsl     x11, x9, #6                // t*64
    add     x11, x1, x11
    lsl     x12, x10, #4               // i*16
    add     x11, x11, x12
    ldr     s16, [x11, #0]
    dup     v16.4s, v16.s[0]
    ldr     s17, [x11, #4]
    dup     v17.4s, v17.s[0]
    ldr     s18, [x11, #8]
    dup     v18.4s, v18.s[0]
    ldr     s19, [x11, #12]
    dup     v19.4s, v19.s[0]
    // hpost[t,i]
    lsl     x11, x9, #4
    add     x11, x2, x11
    ldr     s20, [x11, x10, lsl #2]
    dup     v20.4s, v20.s[0]
    // bases
    movz    x11, #12288
    mul     x11, x9, x11
    add     x11, x0, x11               // stream[t,0]
    movz    x12, #3072
    mul     x12, x9, x12
    add     x12, x3, x12               // y[t]
    movz    x13, #12288
    mul     x13, x9, x13
    add     x13, x4, x13               // out[t]
    movz    x14, #3072
    mul     x14, x10, x14
    add     x13, x13, x14              // out[t,i]
    mov     x14, xzr                   // c
.Lsu_c:
    cmp     x14, #768
    b.ge    .Lsu_inext
    add     x15, x11, x14, lsl #2
    ldr     q0, [x15]                  // stream[t,0,c]
    add     x15, x15, #3072
    ldr     q1, [x15]
    add     x15, x15, #3072
    ldr     q2, [x15]
    add     x15, x15, #3072
    ldr     q3, [x15]
    fmul    v0.4s, v0.4s, v16.4s
    fmla    v0.4s, v1.4s, v17.4s
    fmla    v0.4s, v2.4s, v18.4s
    fmla    v0.4s, v3.4s, v19.4s
    add     x15, x12, x14, lsl #2
    ldr     q1, [x15]                  // y[t,c]
    fmla    v0.4s, v1.4s, v20.4s
    add     x15, x13, x14, lsl #2
    str     q0, [x15]
    add     x14, x14, #4
    b       .Lsu_c
.Lsu_inext:
    add     x10, x10, #1
    b       .Lsu_i
.Lsu_tnext:
    add     x9, x9, #1
    b       .Lsu_t
.Lsu_done:
    ret

// ----------------------------------------------------------------------------
// gate_axpy(x0=skip, x1=vec, x2=out, x3=nfloats, s0=a): out = skip + a*vec
// ----------------------------------------------------------------------------
gate_axpy:
    dup     v2.4s, v0.s[0]             // a (s0)
.Lga:
    cbz     x3, .Lga_done
    ldr     q0, [x0], #16
    ldr     q1, [x1], #16
    fmla    v0.4s, v1.4s, v2.4s
    str     q0, [x2], #16
    sub     x3, x3, #4
    b       .Lga
.Lga_done:
    ret

// ----------------------------------------------------------------------------
// add_inplace(x0, x1, x2=nfloats): x0 += x1
// ----------------------------------------------------------------------------
add_inplace:
    cbz     x2, .Lai_done
.Lai:
    ldr     q0, [x0]
    ldr     q1, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    sub     x2, x2, #4
    cbnz    x2, .Lai
.Lai_done:
    ret

// ----------------------------------------------------------------------------
// sub_inplace(x0, x1, x2=nfloats): x0 -= x1
// ----------------------------------------------------------------------------
sub_inplace:
    cbz     x2, .Lsi2_done
.Lsi2:
    ldr     q0, [x0]
    ldr     q1, [x1], #16
    fsub    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    sub     x2, x2, #4
    cbnz    x2, .Lsi2
.Lsi2_done:
    ret

// ----------------------------------------------------------------------------
// ssigmoid(s0) -> s0 : 1/(1+exp(-x))   clobbers v0-v3, w9
// ----------------------------------------------------------------------------
ssigmoid:
    stp     x30, xzr, [sp, #-16]!
    dup     v0.4s, v0.s[0]
    fneg    v0.4s, v0.4s
    bl      vexp4
    fmov    s1, #1.0
    fadd    s0, s0, s1
    fdiv    s0, s1, s0
    ldp     x30, xzr, [sp], #16
    ret

// ----------------------------------------------------------------------------
// engram_indices(x0=tokens(int32), x1=T, x2=ind(int32[T,6]))
// tables 0-2: order 2; tables 3-5: order 3. seed = SEED*(tbl+1), PRIME mult.
// ----------------------------------------------------------------------------
engram_indices:
    adrp    x9, engram_seeds
    add     x9, x9, :lo12:engram_seeds
    mov     x10, xzr                   // t
.Lei_t:
    cmp     x10, x1
    b.ge    .Lei_done
    mov     x11, xzr                   // tbl
.Lei_tbl:
    cmp     x11, #6
    b.ge    .Lei_tnext
    ldr     w12, [x9, x11, lsl #2]     // seed
    // order = tbl<3 ? 2 : 3
    movz    x13, #2
    cmp     x11, #3
    b.lt    .Lei_ord
    movz    x13, #3
.Lei_ord:
    mov     x14, xzr                   // j
    mov     w15, w12                   // acc = seed
.Lei_j:
    cmp     x14, x13
    b.ge    .Lei_hash
    // tok = (t-j >= 0) ? tokens[t-j] : 0
    sub     x16, x10, x14
    mov     w17, wzr
    cmp     x16, #0
    b.lt    .Lei_zero
    ldr     w17, [x0, x16, lsl #2]
.Lei_zero:
    eor     w15, w15, w17
    movz    w16, #(ENGRAM_PRIME & 0xFFFF)
    movk    w16, #((ENGRAM_PRIME >> 16) & 0xFFFF), lsl #16
    mul     w15, w15, w16
    add     x14, x14, #1
    b       .Lei_j
.Lei_hash:
    lsr     w16, w15, #15
    eor     w15, w15, w16
    // mod 18432
    movz    x16, #18432
    udiv    x17, x15, x16
    msub    w15, w17, w16, w15
    // store ind[t*6+tbl]
    movz    x16, #6
    mul     x16, x10, x16
    add     x16, x16, x11
    str     w15, [x2, x16, lsl #2]
    add     x11, x11, #1
    b       .Lei_tbl
.Lei_tnext:
    add     x10, x10, #1
    b       .Lei_t
.Lei_done:
    ret

// ----------------------------------------------------------------------------
// engram_site(x0=site s, x1=T): fetch + key/value proj + dilated conv
// writes W_EK + s*T*768*4, W_EV + s*T*768*4
// ----------------------------------------------------------------------------
engram_site:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    mov     x19, x0                    // s
    mov     x20, x1                    // T
    adrp    x21, wsp
    add     x21, x21, :lo12:wsp
    ldr     x21, [x21]
    adrp    x22, gt
    add     x22, x22, :lo12:gt
    // emb/key/val/taps ptrs: GT_E0EMB + s*32
    lsl     x9, x19, #5
    add     x10, x22, #GT_E0EMB
    add     x10, x10, x9
    ldr     x23, [x10]                 // emb
    ldr     x24, [x10, #8]             // key
    ldr     x25, [x10, #16]            // val
    // fetch: per t, per tbl: copy 128 floats from emb[idx] (zero if t < order-1)
    mov     x9, xzr                    // t
.Les_t:
    cmp     x9, x20
    b.ge    .Les_proj
    mov     x10, xzr                   // tbl
.Les_tbl:
    cmp     x10, #6
    b.ge    .Les_tnext
    // idx = ind[t*6+tbl]
    movz    x11, #6
    mul     x11, x9, x11
    add     x11, x11, x10
    WSADD   x12, x21, W_IND
    ldr     w12, [x12, x11, lsl #2]    // idx (slot)
    movz    x13, #18432
    mul     x13, x10, x13              // tbl*18432
    add     x12, x12, x13              // flat row = tbl*18432 + slot
    movz    x13, #512
    mul     x12, x12, x13
    add     x12, x23, x12              // src row
    // dst = fetch + (t*768 + tbl*128)*4
    movz    x14, #768
    mul     x14, x9, x14               // t*768
    movz    x15, #128
    mul     x15, x10, x15              // tbl*128
    add     x14, x14, x15              // float offset
    WSADD   x13, x21, W_FETCH
    add     x13, x13, x14, lsl #2      // dst
    // order-1 = (tbl<3)?1:2 ; zero if t < order-1
    movz    x14, #1
    cmp     x10, #3
    b.lt    .Les_ord
    movz    x14, #2
.Les_ord:
    cmp     x9, x14
    b.ge    .Les_copy
    // zero 128 floats
    movi    v0.4s, #0
    mov     x15, #32
.Les_z:
    str     q0, [x13], #16
    subs    x15, x15, #1
    b.ne    .Les_z
    b       .Les_tblnext
.Les_copy:
    mov     x15, #32
.Les_cp:
    ldr     q0, [x12], #16
    str     q0, [x13], #16
    subs    x15, x15, #1
    b.ne    .Les_cp
.Les_tblnext:
    add     x10, x10, #1
    b       .Les_tbl
.Les_tnext:
    add     x9, x9, #1
    b       .Les_t
.Les_proj:
    // debug: dump fetch for site 0
    cbnz    x19, .Les_nodbg
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Les_nodbg
    adrp    x0, path_o_fetch
    add     x0, x0, :lo12:path_o_fetch
    WSADD   x1, x21, W_FETCH
    movz    x2, #768*4
    mul     x2, x20, x2
    bl      write_file
.Les_nodbg:
    // k = fetch @ key -> EK + s*T*768*4 ; v = fetch @ val -> EV + s*T*768*4
    movz    x9, #768*4
    mul     x9, x20, x9                // T*768*4 bytes per site slice
    mul     x9, x19, x9
    WSADD   x10, x21, W_EK
    add     x10, x10, x9               // ek dst
    WSADD   x11, x21, W_FETCH
    mov     x0, x11
    mov     x1, x24
    mov     x2, x10
    mov     x3, x20
    movz    x4, #768
    movz    x5, #768
    bl      matmul
    movz    x9, #768*4
    mul     x9, x20, x9
    mul     x9, x19, x9
    WSADD   x10, x21, W_EV
    add     x10, x10, x9               // ev dst
    WSADD   x11, x21, W_FETCH
    mov     x0, x11
    mov     x1, x25
    mov     x2, x10
    mov     x3, x20
    movz    x4, #768
    movz    x5, #768
    bl      matmul
    // conv: v = sum_j taps[j] * shift(v, j*3)  (into fetch, copy back)
    movz    x9, #768*4
    mul     x9, x20, x9
    mul     x9, x19, x9
    WSADD   x10, x21, W_EV
    add     x10, x10, x9               // ev src
    lsl     x9, x19, #5
    add     x11, x22, #GT_E0EMB
    add     x11, x11, x9
    ldr     x11, [x11, #24]            // taps
    WSADD   x12, x21, W_FETCH
    mov     x0, x10
    mov     x1, x11
    mov     x2, x12
    mov     x3, x20
    bl      conv_dil
    movz    x9, #768*4
    mul     x9, x20, x9
    mul     x9, x19, x9
    WSADD   x10, x21, W_EV
    add     x10, x10, x9
    WSADD   x12, x21, W_FETCH
    mov     x0, x10
    mov     x1, x12
    movz    x2, #768
    mul     x2, x20, x2
    bl      fcopy
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// conv_dil(x0=in[T,768], x1=taps[4,768], x2=out[T,768], x3=T)
// out[t] = sum_j taps[j] * in[t - j*3]   (zero for t-j*3 < 0)
// ----------------------------------------------------------------------------
conv_dil:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3                    // T
    mov     x9, xzr                    // t
.Lcd_t:
    cmp     x9, x22
    b.ge    .Lcd_done
    mov     x10, xzr                   // c
.Lcd_c:
    cmp     x10, #768
    b.ge    .Lcd_tnext
    // acc = taps[0,c]*in[t,c]
    add     x11, x20, x10, lsl #2
    ldr     q0, [x11]
    movz    x11, #3072
    mul     x11, x9, x11
    add     x11, x19, x11
    add     x11, x11, x10, lsl #2
    ldr     q1, [x11]
    fmul    v0.4s, v0.4s, v1.4s
    // j = 1..3
    mov     x12, #1
.Lcd_j:
    cmp     x12, #4
    b.ge    .Lcd_store
    // t - j*3 >= 0 ?
    movz    x13, #3
    mul     x13, x12, x13              // j*3
    sub     x13, x9, x13               // t - j*3
    cmp     x13, #0
    b.lt    .Lcd_jnext
    // taps[j,c]
    movz    x14, #768
    mul     x14, x12, x14
    add     x14, x14, x10
    add     x14, x20, x14, lsl #2
    ldr     q2, [x14]
    // in[t-j*3, c]
    movz    x14, #768
    mul     x14, x13, x14
    add     x14, x14, x10
    add     x14, x19, x14, lsl #2
    ldr     q3, [x14]
    fmla    v0.4s, v2.4s, v3.4s
.Lcd_jnext:
    add     x12, x12, #1
    b       .Lcd_j
.Lcd_store:
    movz    x11, #3072
    mul     x11, x9, x11
    add     x11, x21, x11
    add     x11, x11, x10, lsl #2
    str     q0, [x11]
    add     x10, x10, #4
    b       .Lcd_c
.Lcd_tnext:
    add     x9, x9, #1
    b       .Lcd_t
.Lcd_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// engram_inject(x0=xw[T,768], x1=ek, x2=ev, x3=T)
// alpha = sigmoid(dot(rms_unit(xw), rms_unit(ek)) / sqrt(768)); xw += alpha*ev
// ----------------------------------------------------------------------------
engram_inject:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    mov     x19, x0                    // xw
    mov     x20, x1                    // ek
    mov     x21, x2                    // ev
    mov     x22, x3                    // T
    adrp    x23, wsp
    add     x23, x23, :lo12:wsp
    ldr     x23, [x23]
    // rx = rmsunit(xw), re = rmsunit(ek)
    mov     x0, x19
    WSADD   x1, x23, W_RX
    mov     x2, x22
    movz    x3, #768
    bl      rmsunit
    mov     x0, x20
    WSADD   x1, x23, W_RE
    mov     x2, x22
    movz    x3, #768
    bl      rmsunit
    movz    w9, #(INV_SQRT768 & 0xFFFF)
    movk    w9, #((INV_SQRT768 >> 16) & 0xFFFF), lsl #16
    fmov    s5, w9                     // 1/sqrt(768)
    mov     x24, xzr                   // t
.Lei2_t:
    cmp     x24, x22
    b.ge    .Lei2_done
    // dot = rx[t] . re[t]
    movz    x9, #3072
    mul     x9, x24, x9
    WSADD   x10, x23, W_RX
    add     x10, x10, x9
    WSADD   x11, x23, W_RE
    add     x11, x11, x9
    movi    v0.4s, #0
    mov     x12, #192
.Lei2_dot:
    ldr     q1, [x10], #16
    ldr     q2, [x11], #16
    fmla    v0.4s, v1.4s, v2.4s
    subs    x12, x12, #1
    b.ne    .Lei2_dot
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.2s, v0.2s, v0.2s
    fmul    s0, s0, s5
    bl      ssigmoid                   // alpha in s0
    dup     v4.4s, v0.s[0]
    // xw[t] += alpha * ev[t]
    movz    x9, #3072
    mul     x9, x24, x9
    add     x10, x19, x9
    add     x11, x21, x9
    mov     x12, #192
.Lei2_ax:
    ldr     q0, [x11], #16
    ldr     q1, [x10]
    fmla    v1.4s, v0.4s, v4.4s
    str     q1, [x10], #16
    subs    x12, x12, #1
    b.ne    .Lei2_ax
    add     x24, x24, #1
    b       .Lei2_t
.Lei2_done:
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// mhc_pre(x0=li): nx = rmsunit(stream); hpre = sigmoid(a_pre*nx@phi_pre + b');
//                 u = lane_mix(stream, hpre)
// ----------------------------------------------------------------------------
mhc_pre:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                    // li
    adrp    x20, wsp
    add     x20, x20, :lo12:wsp
    ldr     x20, [x20]
    adrp    x21, gt
    add     x21, x21, :lo12:gt
    // T from... forward passes T via gt? store T in gt at forward entry — see note
    ldr     x22, [x21, #GT_TCUR]
    // nx
    WSADD   x0, x20, W_STREAM
    WSADD   x1, x20, W_NX
    mov     x2, x22
    movz    x3, #3072
    bl      rmsunit
    // tmp = nx @ phi_pre[li]
    movz    x9, #49152
    mul     x9, x19, x9
    ldr     x1, [x21, #GT_PHIPRE]
    add     x1, x1, x9
    WSADD   x0, x20, W_NX
    WSADD   x2, x20, W_TMP16
    mov     x3, x22
    movz    x4, #3072
    movz    x5, #4
    bl      matmul
    // b' = b_pre[li] + pre_off  (lane = li%4: +4, others -4)
    sub     sp, sp, #16
    ldr     x9, [x21, #GT_BPRE]
    lsl     x10, x19, #4               // li*16 bytes
    add     x9, x9, x10
    and     x10, x19, #3               // lane
    mov     x11, xzr
.Lmp_b:
    cmp     x11, #4
    b.ge    .Lmp_bd
    ldr     s0, [x9, x11, lsl #2]
    cmp     x11, x10
    b.eq    .Lmp_bp
    fmov    s1, #-4.0
    b       .Lmp_ba
.Lmp_bp:
    fmov    s1, #4.0
.Lmp_ba:
    fadd    s0, s0, s1
    str     s0, [sp, x11, lsl #2]
    add     x11, x11, #1
    b       .Lmp_b
.Lmp_bd:
    ldr     q5, [sp]                   // b' vector
    add     sp, sp, #16
    // a_pre[li]
    ldr     x9, [x21, #GT_APRE]
    ldr     s6, [x9, x19, lsl #2]
    dup     v6.4s, v6.s[0]
    fmov    s7, #1.0
    dup     v7.4s, v7.s[0]
    // hpre[t] = sigmoid(a*tmp[t] + b')  [T,4]
    mov     x14, xzr
.Lmp_t:
    cmp     x14, x22
    b.ge    .Lmp_mix
    lsl     x10, x14, #4
    WSADD   x11, x20, W_TMP16
    add     x11, x11, x10
    ldr     q0, [x11]
    fmul    v0.4s, v0.4s, v6.4s
    fadd    v0.4s, v0.4s, v5.4s
    fneg    v0.4s, v0.4s
    bl      vexp4                      // clobbers v1-v3
    fadd    v0.4s, v0.4s, v7.4s
    dup     v3.4s, v7.s[0]
    fdiv    v0.4s, v3.4s, v0.4s
    WSADD   x11, x20, W_HPRE
    add     x11, x11, x10
    str     q0, [x11]
    add     x14, x14, #1
    b       .Lmp_t
.Lmp_mix:
    cbnz    x19, .Lmp_nodbg
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lmp_nodbg
    adrp    x0, path_o_nx
    add     x0, x0, :lo12:path_o_nx
    WSADD   x1, x20, W_NX
    movz    x2, #3072*4
    mul     x2, x22, x2
    bl      write_file
    adrp    x0, path_o_hpre
    add     x0, x0, :lo12:path_o_hpre
    WSADD   x1, x20, W_HPRE
    movz    x2, #4*4
    mul     x2, x22, x2
    bl      write_file
.Lmp_nodbg:
    WSADD   x0, x20, W_STREAM
    WSADD   x1, x20, W_HPRE
    WSADD   x2, x20, W_U
    mov     x3, x22
    bl      lane_mix
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// mhc_post(x0=li): hpost, hres (sinkhorn), stream update (writes W_STREAM)
// ----------------------------------------------------------------------------
mhc_post:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                    // li
    adrp    x20, wsp
    add     x20, x20, :lo12:wsp
    ldr     x20, [x20]
    adrp    x21, gt
    add     x21, x21, :lo12:gt
    ldr     x22, [x21, #GT_TCUR]
    // tmp = nx @ phi_post[li]
    movz    x9, #49152
    mul     x9, x19, x9
    ldr     x1, [x21, #GT_PHIPOST]
    add     x1, x1, x9
    WSADD   x0, x20, W_NX
    WSADD   x2, x20, W_TMP16
    mov     x3, x22
    movz    x4, #3072
    movz    x5, #4
    bl      matmul
    // b'' = b_post[li] + post_off (lane: 0, others -4)
    sub     sp, sp, #16
    ldr     x9, [x21, #GT_BPOST]
    lsl     x10, x19, #4
    add     x9, x9, x10
    and     x10, x19, #3
    mov     x11, xzr
.Lmq_b:
    cmp     x11, #4
    b.ge    .Lmq_bd
    ldr     s0, [x9, x11, lsl #2]
    cmp     x11, x10
    b.eq    .Lmq_bp
    fmov    s1, #-4.0
    b       .Lmq_ba
.Lmq_bp:
    fmov    s1, wzr
.Lmq_ba:
    fadd    s0, s0, s1
    str     s0, [sp, x11, lsl #2]
    add     x11, x11, #1
    b       .Lmq_b
.Lmq_bd:
    ldr     q5, [sp]                   // b''
    add     sp, sp, #16
    ldr     x9, [x21, #GT_APOST]
    ldr     s6, [x9, x19, lsl #2]
    dup     v6.4s, v6.s[0]
    fmov    s7, #1.0
    dup     v7.4s, v7.s[0]
    // hpost[t] = 2*sigmoid(a*tmp[t] + b'')
    mov     x14, xzr
.Lmq_t:
    cmp     x14, x22
    b.ge    .Lmq_res
    lsl     x10, x14, #4
    WSADD   x11, x20, W_TMP16
    add     x11, x11, x10
    ldr     q0, [x11]
    fmul    v0.4s, v0.4s, v6.4s
    fadd    v0.4s, v0.4s, v5.4s
    fneg    v0.4s, v0.4s
    bl      vexp4
    fadd    v0.4s, v0.4s, v7.4s
    dup     v3.4s, v7.s[0]
    fdiv    v0.4s, v3.4s, v0.4s
    fmov    s3, #2.0
    dup     v3.4s, v3.s[0]
    fmul    v0.4s, v0.4s, v3.4s
    WSADD   x11, x20, W_HPOST
    add     x11, x11, x10
    str     q0, [x11]
    add     x14, x14, #1
    b       .Lmq_t
.Lmq_res:
    // res = nx @ phi_res[li]  [T,16]
    MOVL    x9, 196608
    mul     x9, x19, x9
    ldr     x1, [x21, #GT_PHIRES]
    add     x1, x1, x9
    WSADD   x0, x20, W_NX
    WSADD   x2, x20, W_RES
    mov     x3, x22
    movz    x4, #3072
    movz    x5, #16
    bl      matmul
    // reslog = a_res*res + b_res[li]  (16 per t)
    ldr     x9, [x21, #GT_ARES]
    ldr     s6, [x9, x19, lsl #2]
    dup     v6.4s, v6.s[0]
    ldr     x9, [x21, #GT_BRES]
    lsl     x10, x19, #6               // li*64 bytes
    add     x9, x9, x10                // b_res[li]
    mov     x10, xzr                   // t
.Lmq_r:
    cmp     x10, x22
    b.ge    .Lmq_sk
    lsl     x11, x10, #6
    WSADD   x12, x20, W_RES
    add     x12, x12, x11
    mov     x13, xzr                   // j (4 vecs)
.Lmq_rv:
    cmp     x13, #4
    b.ge    .Lmq_rn
    ldr     q0, [x12, x13, lsl #4]
    fmul    v0.4s, v0.4s, v6.4s
    ldr     q1, [x9, x13, lsl #4]
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x12, x13, lsl #4]
    add     x13, x13, #1
    b       .Lmq_rv
.Lmq_rn:
    add     x10, x10, #1
    b       .Lmq_r
.Lmq_sk:
    WSADD   x0, x20, W_RES
    WSADD   x1, x20, W_HRES
    mov     x2, x22
    bl      sinkhorn4
    // stream_update(stream, hres, hpost, y, stream2)
    WSADD   x0, x20, W_STREAM
    WSADD   x1, x20, W_HRES
    WSADD   x2, x20, W_HPOST
    WSADD   x3, x20, W_Y
    WSADD   x4, x20, W_STREAM2
    mov     x5, x22
    bl      stream_update
    // stream = stream2
    WSADD   x0, x20, W_STREAM
    WSADD   x1, x20, W_STREAM2
    movz    x2, #3072
    mul     x2, x22, x2
    bl      fcopy
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ----------------------------------------------------------------------------
// block_full(x0=li): engram inject + attention + hadamard with gates/residuals
// input W_U, output W_Y
// ----------------------------------------------------------------------------
block_full:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    mov     x19, x0                    // li
    adrp    x20, wsp
    add     x20, x20, :lo12:wsp
    ldr     x20, [x20]
    adrp    x21, gt
    add     x21, x21, :lo12:gt
    ldr     x22, [x21, #GT_TCUR]       // T
    // xw = u
    WSADD   x0, x20, W_XW
    WSADD   x1, x20, W_U
    movz    x2, #768
    mul     x2, x22, x2
    bl      fcopy
    // engram site?  li in {3,7,11,15,19}
    mov     x23, #-1
    cmp     x19, #3
    b.eq    .Lbf_s0
    cmp     x19, #7
    b.eq    .Lbf_s1
    cmp     x19, #11
    b.eq    .Lbf_s2
    cmp     x19, #15
    b.eq    .Lbf_s3
    cmp     x19, #19
    b.eq    .Lbf_s4
    b       .Lbf_nosite
.Lbf_s0:
    mov     x23, #0
    b       .Lbf_site
.Lbf_s1:
    mov     x23, #1
    b       .Lbf_site
.Lbf_s2:
    mov     x23, #2
    b       .Lbf_site
.Lbf_s3:
    mov     x23, #3
    b       .Lbf_site
.Lbf_s4:
    mov     x23, #4
.Lbf_site:
    // engram_inject(xw, EK + site*T*768*4, EV + ..., T)
    movz    x9, #768*4
    mul     x9, x22, x9
    mul     x9, x23, x9
    WSADD   x0, x20, W_XW
    WSADD   x1, x20, W_EK
    add     x1, x1, x9
    WSADD   x2, x20, W_EV
    add     x2, x2, x9
    mov     x3, x22
    bl      engram_inject
.Lbf_nosite:
    // skip = xw
    WSADD   x0, x20, W_SKIP
    WSADD   x1, x20, W_XW
    movz    x2, #768
    mul     x2, x22, x2
    bl      fcopy
    // xn = zcrms(xw, z0[li])
    movz    x9, #3072
    mul     x9, x19, x9
    ldr     x1, [x21, #GT_Z0]
    add     x1, x1, x9
    WSADD   x0, x20, W_XW
    WSADD   x2, x20, W_XN
    mov     x3, x22
    movz    x4, #1
    movz    x5, #768
    bl      headnorm
    // attention param block
    sub     sp, sp, #128
    WSADD   x9, x20, W_XN
    str     x9, [sp, #PB_X]
    movz    x9, #0x0000
    movk    x9, #27, lsl #16           // 1769472
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_WQ]
    add     x10, x10, x9
    str     x10, [sp, #PB_WQ]
    movz    x9, #0x8000
    movk    x9, #4, lsl #16            // 294912
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_WK]
    add     x10, x10, x9
    str     x10, [sp, #PB_WK]
    movz    x9, #0x0000
    movk    x9, #6, lsl #16            // 393216
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_WV]
    add     x10, x10, x9
    str     x10, [sp, #PB_WV]
    movz    x9, #0x0000
    movk    x9, #36, lsl #16           // 2359296
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_WG]
    add     x10, x10, x9
    str     x10, [sp, #PB_WG]
    ldr     x10, [x21, #GT_WO]
    add     x10, x10, x9
    str     x10, [sp, #PB_WO]
    movz    x9, #192
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_QN]
    add     x10, x10, x9
    str     x10, [sp, #PB_QN]
    ldr     x10, [x21, #GT_KN]
    add     x10, x10, x9
    str     x10, [sp, #PB_KN]
    movz    x9, #6912
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_QT]
    add     x10, x10, x9
    str     x10, [sp, #PB_QT]
    movz    x9, #1152
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_KT]
    add     x10, x10, x9
    str     x10, [sp, #PB_KT]
    movz    x9, #1536
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_VT]
    add     x10, x10, x9
    str     x10, [sp, #PB_VT]
    ldr     x10, [x21, #GT_ROPEC]
    str     x10, [sp, #PB_COS]
    ldr     x10, [x21, #GT_ROPES]
    str     x10, [sp, #PB_SIN]
    str     x22, [sp, #PB_T]
    WSADD   x10, x20, W_ATTNOUT
    str     x10, [sp, #PB_OUT]
    WSADD   x10, x20, W_ATTNWS
    str     x10, [sp, #PB_WS]
    mov     x0, sp
    bl      attention
    add     sp, sp, #128
    cbnz    x19, .Lbf_nodbg1
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lbf_nodbg1
    adrp    x0, path_o_attn1
    add     x0, x0, :lo12:path_o_attn1
    WSADD   x1, x20, W_ATTNOUT
    movz    x2, #768*4
    mul     x2, x22, x2
    bl      write_file
    WSADD   x0, x20, W_XN
    adrp    x9, path_o_xn1
    add     x9, x9, :lo12:path_o_xn1
    mov     x1, x0
    mov     x0, x9
    movz    x2, #768*4
    mul     x2, x22, x2
    bl      write_file
.Lbf_nodbg1:
    // xn = zcrms(attn_out, post_attn[li])
    movz    x9, #3072
    mul     x9, x19, x9
    ldr     x1, [x21, #GT_POSTA]
    add     x1, x1, x9
    WSADD   x0, x20, W_ATTNOUT
    WSADD   x2, x20, W_XN
    mov     x3, x22
    movz    x4, #1
    movz    x5, #768
    bl      headnorm
    // gate = sigmoid(attn_gate[li]); xw = skip + gate*xn
    ldr     x9, [x21, #GT_GATE]
    ldr     s0, [x9, x19, lsl #2]
    bl      ssigmoid
    WSADD   x0, x20, W_SKIP
    WSADD   x1, x20, W_XN
    WSADD   x2, x20, W_XW
    movz    x3, #768
    mul     x3, x22, x3
    bl      gate_axpy
    // skip = xw
    WSADD   x0, x20, W_SKIP
    WSADD   x1, x20, W_XW
    movz    x2, #768
    mul     x2, x22, x2
    bl      fcopy
    // xn = zcrms(xw, pre_hada[li])
    movz    x9, #3072
    mul     x9, x19, x9
    ldr     x1, [x21, #GT_PREH]
    add     x1, x1, x9
    WSADD   x0, x20, W_XW
    WSADD   x2, x20, W_XN
    mov     x3, x22
    movz    x4, #1
    movz    x5, #768
    bl      headnorm
    // hadamard param block
    sub     sp, sp, #160
    WSADD   x9, x20, W_XN
    str     x9, [sp, #MPB_X]
    movz    x9, #24576                 // 768*8*4 per layer
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_H_CONDV]
    add     x10, x10, x9
    str     x10, [sp, #MPB_CONDV]
    movz    x9, #32768                 // 8*1024*4 per layer
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_H_CONDU]
    add     x10, x10, x9
    str     x10, [sp, #MPB_CONDU]
    movz    x9, #4096
    mul     x9, x19, x9
    ldr     x10, [x21, #GT_H_D1]
    add     x10, x10, x9
    str     x10, [sp, #MPB_D1]
    ldr     x10, [x21, #GT_H_D2]
    add     x10, x10, x9
    str     x10, [sp, #MPB_D2]
    ldr     x10, [x21, #GT_H_D3]
    add     x10, x10, x9
    str     x10, [sp, #MPB_D3]
    ldr     x10, [x21, #GT_H_D4]
    add     x10, x10, x9
    str     x10, [sp, #MPB_D4]
    ldr     x10, [x21, #GT_H_B2]
    add     x10, x10, x9
    str     x10, [sp, #MPB_B2]
    ldr     x10, [x21, #GT_H_W1A]
    add     x10, x10, x9
    str     x10, [sp, #MPB_W1A]
    ldr     x10, [x21, #GT_H_W1B]
    add     x10, x10, x9
    str     x10, [sp, #MPB_W1B]
    ldr     x10, [x21, #GT_H_W2A]
    add     x10, x10, x9
    str     x10, [sp, #MPB_W2A]
    ldr     x10, [x21, #GT_H_W2B]
    add     x10, x10, x9
    str     x10, [sp, #MPB_W2B]
    ldr     x10, [x21, #GT_H_W3A]
    add     x10, x10, x9
    str     x10, [sp, #MPB_W3A]
    ldr     x10, [x21, #GT_H_W3B]
    add     x10, x10, x9
    str     x10, [sp, #MPB_W3B]
    ldr     x10, [x21, #GT_PERM1]
    str     x10, [sp, #MPB_P1]
    ldr     x10, [x21, #GT_PERM2]
    str     x10, [sp, #MPB_P2]
    str     x22, [sp, #MPB_T]
    WSADD   x10, x20, W_Y
    str     x10, [sp, #MPB_OUT]
    WSADD   x10, x20, W_MLPWS
    str     x10, [sp, #MPB_WS]
    mov     x0, sp
    bl      hadamard_mlp
    add     sp, sp, #160
    cbnz    x19, .Lbf_nodbg2
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lbf_nodbg2
    adrp    x0, path_o_hada1
    add     x0, x0, :lo12:path_o_hada1
    WSADD   x1, x20, W_Y
    movz    x2, #768*4
    mul     x2, x22, x2
    bl      write_file
    adrp    x0, path_o_skip1
    add     x0, x0, :lo12:path_o_skip1
    WSADD   x1, x20, W_SKIP
    movz    x2, #768*4
    mul     x2, x22, x2
    bl      write_file
.Lbf_nodbg2:
    // block out = skip + hada
    WSADD   x0, x20, W_Y
    WSADD   x1, x20, W_SKIP
    movz    x2, #768
    mul     x2, x22, x2
    bl      add_inplace
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret


// ----------------------------------------------------------------------------
// confidence(x0 = T): probe_pool over cells [21,T,768] + projection -> scalar
// result stored at W_CONF (1 float)
// ----------------------------------------------------------------------------
confidence:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    mov     x19, x0                    // T
    adrp    x20, wsp
    add     x20, x20, :lo12:wsp
    ldr     x20, [x20]
    adrp    x21, gt
    add     x21, x21, :lo12:gt
    movz    w9, #(INV_SQRT768 & 0xFFFF)
    movk    w9, #((INV_SQRT768 >> 16) & 0xFFFF), lsl #16
    fmov    s5, w9                     // 1/sqrt(768)

    // ---- scores[l,k,t] = dot768(cells[t,l], probes[l,k]) * inv_sqrt768
    mov     x22, xzr                   // l
.Lcf_l:
    cmp     x22, #21
    b.ge    .Lcf_smdone
    mov     x23, xzr                   // k
.Lcf_k:
    cmp     x23, #4
    b.ge    .Lcf_lnext
    // probes_lk = GT_CPROBES + (l*4+k)*3072
    lsl     x9, x22, #2
    add     x9, x9, x23
    movz    x10, #3072
    mul     x9, x9, x10
    ldr     x10, [x21, #GT_CPROBES]
    add     x10, x10, x9               // probes[l,k]
    mov     x24, xzr                   // t
.Lcf_t:
    cmp     x24, x19
    b.ge    .Lcf_tnext
    // cells[t,l] = W_CELLS + l*(T*3072) + t*3072
    movz    x11, #3072
    mul     x11, x19, x11              // T*3072
    mul     x11, x22, x11              // l*T*3072
    movz    x12, #3072
    mul     x12, x24, x12
    add     x11, x11, x12
    WSADD   x12, x20, W_CELLS
    add     x11, x12, x11              // cells[t,l]
    movi    v0.4s, #0
    mov     x13, #192
    mov     x14, x10
.Lcf_dot:
    ldr     q1, [x11], #16
    ldr     q2, [x14], #16
    fmla    v0.4s, v1.4s, v2.4s
    subs    x13, x13, #1
    b.ne    .Lcf_dot
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.2s, v0.2s, v0.2s
    fmul    s0, s0, s5
    // scores[((l*4+k)*T)+t]
    lsl     x9, x22, #2
    add     x9, x9, x23
    mul     x9, x9, x19
    add     x9, x9, x24
    WSADD   x12, x20, W_SCORES
    str     s0, [x12, x9, lsl #2]
    add     x24, x24, #1
    b       .Lcf_t
.Lcf_tnext:
    add     x23, x23, #1
    b       .Lcf_k
.Lcf_lnext:
    add     x22, x22, #1
    b       .Lcf_l
.Lcf_smdone:
    // debug: dump raw scores
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lcf_nodbg0
    adrp    x0, path_o_craw
    add     x0, x0, :lo12:path_o_craw
    WSADD   x1, x20, W_SCORES
    movz    x2, #84*4
    mul     x2, x19, x2
    bl      write_file
.Lcf_nodbg0:
    // softmax over t for all 84 rows
    mov     x22, xzr
.Lcf_smr:
    cmp     x22, #84
    b.ge    .Lcf_smdone2
    movz    x9, #4
    mul     x9, x22, x9
    // row offset = x22 * T (x22 already = l*4+k)
    mul     x9, x22, x19
    WSADD   x0, x20, W_SCORES
    add     x0, x0, x9, lsl #2
    mov     x1, x0
    mov     x2, x19
    bl      softmax_row
    add     x22, x22, #1
    b       .Lcf_smr
.Lcf_smdone2:

    // ---- r[l,k,d] = sum_t scores[l,k,t] * cells[t,l,d]
    mov     x22, xzr                   // l
.Lcf_rl:
    cmp     x22, #21
    b.ge    .Lcf_rrms
    mov     x23, xzr                   // k
.Lcf_rk:
    cmp     x23, #4
    b.ge    .Lcf_rlnext
    // r row ptr = W_R + (l*4+k)*3072
    lsl     x9, x22, #2
    add     x9, x9, x23
    movz    x10, #3072
    mul     x9, x9, x10
    WSADD   x10, x20, W_R
    add     x25, x10, x9               // r[l,k]
    // zero 768 floats
    movi    v0.4s, #0
    mov     x9, #192
    mov     x10, x25
.Lcf_rz:
    str     q0, [x10], #16
    subs    x9, x9, #1
    b.ne    .Lcf_rz
    mov     x24, xzr                   // t
.Lcf_rt:
    cmp     x24, x19
    b.ge    .Lcf_rtnext
    // w = scores[((l*4+k)*T)+t]
    lsl     x9, x22, #2
    add     x9, x9, x23
    mul     x9, x9, x19
    add     x9, x9, x24
    WSADD   x10, x20, W_SCORES
    ldr     s16, [x10, x9, lsl #2]
    dup     v16.4s, v16.s[0]
    // cells[t,l]
    movz    x11, #3072
    mul     x11, x19, x11
    mul     x11, x22, x11
    movz    x12, #3072
    mul     x12, x24, x12
    add     x11, x11, x12
    WSADD   x12, x20, W_CELLS
    add     x11, x12, x11
    mov     x10, x25
    mov     x13, #192
.Lcf_racc:
    ldr     q0, [x11], #16
    ldr     q1, [x10]
    fmla    v1.4s, v0.4s, v16.4s
    str     q1, [x10], #16
    subs    x13, x13, #1
    b.ne    .Lcf_racc
    add     x24, x24, #1
    b       .Lcf_rt
.Lcf_rtnext:
    add     x23, x23, #1
    b       .Lcf_rk
.Lcf_rlnext:
    add     x22, x22, #1
    b       .Lcf_rl
.Lcf_rrms:
    // rms_unit over each of the 84 r rows (in place)
    WSADD   x0, x20, W_R
    mov     x1, x0
    movz    x2, #84
    movz    x3, #768
    bl      rmsunit
    // r[l,k] *= gain[l,k]
    mov     x22, xzr
.Lcf_gl:
    cmp     x22, #84
    b.ge    .Lcf_u
    ldr     x9, [x21, #GT_CGAIN]
    ldr     s16, [x9, x22, lsl #2]
    dup     v16.4s, v16.s[0]
    movz    x9, #3072
    mul     x9, x22, x9
    WSADD   x10, x20, W_R
    add     x10, x10, x9
    mov     x9, #192
.Lcf_gv:
    ldr     q0, [x10]
    fmul    v0.4s, v0.4s, v16.4s
    str     q0, [x10], #16
    subs    x9, x9, #1
    b.ne    .Lcf_gv
    add     x22, x22, #1
    b       .Lcf_gl
.Lcf_u:
    // ---- u[q,lk] = dot768(r[lk], query[q]) * inv_sqrt768 + row_bias[q,lk]
    // ubuf = W_RES  [4,84]
    movz    w9, #(INV_SQRT768 & 0xFFFF)   // reload (softmax_row clobbered v5)
    movk    w9, #((INV_SQRT768 >> 16) & 0xFFFF), lsl #16
    fmov    s5, w9
    mov     x22, xzr                   // q
.Lcf_uq:
    cmp     x22, #4
    b.ge    .Lcf_usm
    mov     x23, xzr                   // lk
.Lcf_ulk:
    cmp     x23, #84
    b.ge    .Lcf_uqnext
    movz    x9, #3072
    mul     x9, x23, x9
    WSADD   x10, x20, W_R
    add     x10, x10, x9               // r[lk]
    ldr     x11, [x21, #GT_CQUERY]
    movz    x12, #3072
    mul     x12, x22, x12
    add     x11, x11, x12              // query[q]
    movi    v0.4s, #0
    mov     x13, #192
.Lcf_udot:
    ldr     q1, [x10], #16
    ldr     q2, [x11], #16
    fmla    v0.4s, v1.4s, v2.4s
    subs    x13, x13, #1
    b.ne    .Lcf_udot
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.2s, v0.2s, v0.2s
    fmul    s0, s0, s5
    // + row_bias[q*84+lk]
    ldr     x9, [x21, #GT_CROWB]
    movz    x10, #84
    mul     x10, x22, x10
    add     x10, x10, x23
    ldr     s1, [x9, x10, lsl #2]
    fadd    s0, s0, s1
    // store ubuf[q*84+lk]
    WSADD   x9, x20, W_RES
    str     s0, [x9, x10, lsl #2]
    add     x23, x23, #1
    b       .Lcf_ulk
.Lcf_uqnext:
    add     x22, x22, #1
    b       .Lcf_uq
.Lcf_usm:
    // debug: dump raw u
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lcf_nodbgu
    adrp    x0, path_o_cu
    add     x0, x0, :lo12:path_o_cu
    WSADD   x1, x20, W_RES
    movz    x2, #336*4
    bl      write_file
.Lcf_nodbgu:
    // softmax per q over 84
    mov     x22, xzr
.Lcf_usml:
    cmp     x22, #4
    b.ge    .Lcf_out
    movz    x9, #84
    mul     x9, x22, x9
    WSADD   x0, x20, W_RES
    add     x0, x0, x9, lsl #2
    mov     x1, x0
    movz    x2, #84
    bl      softmax_row
    add     x22, x22, #1
    b       .Lcf_usml
.Lcf_out:
    // ---- out[q,d] = sum_lk u[q,lk]*r[lk,d]  -> W_RX [4,768]
    mov     x22, xzr                   // q
.Lcf_oq:
    cmp     x22, #4
    b.ge    .Lcf_proj
    // zero out[q]
    movz    x9, #3072
    mul     x9, x22, x9
    WSADD   x10, x20, W_RX
    add     x25, x10, x9
    movi    v0.4s, #0
    mov     x9, #192
    mov     x10, x25
.Lcf_oz:
    str     q0, [x10], #16
    subs    x9, x9, #1
    b.ne    .Lcf_oz
    mov     x23, xzr                   // lk
.Lcf_olk:
    cmp     x23, #84
    b.ge    .Lcf_oqnext
    // u[q,lk]
    movz    x9, #84
    mul     x9, x22, x9
    add     x9, x9, x23
    WSADD   x10, x20, W_RES
    ldr     s16, [x10, x9, lsl #2]
    dup     v16.4s, v16.s[0]
    // r[lk]
    movz    x9, #3072
    mul     x9, x23, x9
    WSADD   x10, x20, W_R
    add     x10, x10, x9
    mov     x11, x25
    mov     x13, #192
.Lcf_oacc:
    ldr     q0, [x10], #16
    ldr     q1, [x11]
    fmla    v1.4s, v0.4s, v16.4s
    str     q1, [x11], #16
    subs    x13, x13, #1
    b.ne    .Lcf_oacc
    add     x23, x23, #1
    b       .Lcf_olk
.Lcf_oqnext:
    add     x22, x22, #1
    b       .Lcf_oq
.Lcf_proj:
    // debug: dump scores + r
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lcf_nodbg
    adrp    x0, path_o_cscores
    add     x0, x0, :lo12:path_o_cscores
    WSADD   x1, x20, W_SCORES
    movz    x2, #84*4
    mul     x2, x19, x2
    bl      write_file
    adrp    x0, path_o_cr
    add     x0, x0, :lo12:path_o_cr
    WSADD   x1, x20, W_R
    MOVL    x2, 84*768*4
    bl      write_file
    adrp    x0, path_o_ccells
    add     x0, x0, :lo12:path_o_ccells
    WSADD   x1, x20, W_CELLS
    movz    x2, #768*4
    mul     x2, x19, x2
    movz    x9, #21
    mul     x2, x2, x9
    bl      write_file
    adrp    x0, path_o_cout
    add     x0, x0, :lo12:path_o_cout
    WSADD   x1, x20, W_RX
    MOVL    x2, 3072*4
    bl      write_file
.Lcf_nodbg:
    // ---- conf = dot(out[3072], proj) + bias
    WSADD   x10, x20, W_RX
    ldr     x11, [x21, #GT_CPROJ]
    movi    v0.4s, #0
    mov     x13, #768
.Lcf_pj:
    ldr     q1, [x10], #16
    ldr     q2, [x11], #16
    fmla    v0.4s, v1.4s, v2.4s
    subs    x13, x13, #1
    b.ne    .Lcf_pj
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.2s, v0.2s, v0.2s
    ldr     x9, [x21, #GT_CBIAS]
    ldr     s1, [x9]
    fadd    s0, s0, s1
    WSADD   x9, x20, W_CONF
    str     s0, [x9]
    ldr     x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret


// ----------------------------------------------------------------------------
// dotn(x0=a, x1=b, x2=n) -> s0   (n % 4 == 0)
// ----------------------------------------------------------------------------
dotn:
    movi    v0.4s, #0
    mov     x9, x2
.Ldn:
    cmp     x9, #4
    b.lt    .Ldn_r
    ldr     q1, [x0], #16
    ldr     q2, [x1], #16
    fmla    v0.4s, v1.4s, v2.4s
    sub     x9, x9, #4
    b       .Ldn
.Ldn_r:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.2s, v0.2s, v0.2s
    ret

// ----------------------------------------------------------------------------
// decode_step(x0 = t): single-position forward with KV caches.
// Attention scratch layout (floats, in W_ATTNWS):
//   q:0  k:576  v:672  qc:800  kc:1376  vc:1472  qh:1600  oh:2176  gate:2944
//   scores:3712 (TMAX)
// MLP scratch (W_MLPWS): cond:0  c:1024  z:1032  z2:2056
// ----------------------------------------------------------------------------
decode_step:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    mov     x19, x0                    // t
    adrp    x20, wsp
    add     x20, x20, :lo12:wsp
    ldr     x20, [x20]
    adrp    x21, gt
    add     x21, x21, :lo12:gt

    // ---- x0 = emb[tok] * sqrt(768)
    WSADD   x9, x20, W_TOK
    ldr     w10, [x9, x19, lsl #2]     // token id
    movz    x11, #3072
    mul     x10, x10, x11
    ldr     x11, [x21, #GT_EMB]
    add     x10, x11, x10              // emb row
    movz    w9, #(SQRT768 & 0xFFFF)
    movk    w9, #((SQRT768 >> 16) & 0xFFFF), lsl #16
    fmov    s2, w9
    dup     v2.4s, v2.s[0]
    WSADD   x11, x20, W_X0
    mov     x12, #192
.Lds_emb:
    ldr     q0, [x10], #16
    fmul    v0.4s, v0.4s, v2.4s
    str     q0, [x11], #16
    subs    x12, x12, #1
    b.ne    .Lds_emb

    .ifdef BAREMETAL
    cbnz    x19, .Lds_mk0
    adrp    x0, path_progress
    add     x0, x0, :lo12:path_progress
    adrp    x1, msg_s
    add     x1, x1, :lo12:msg_s
    movz    x2, #2
    bl      append_file
.Lds_mk0:
    .endif
    // ---- engram indices for position t (on stack, 6 words)
    sub     sp, sp, #32
    adrp    x9, engram_seeds
    add     x9, x9, :lo12:engram_seeds
    mov     x10, xzr                   // tbl
.Lds_etbl:
    cmp     x10, #6
    b.ge    .Lds_eeng
    ldr     w12, [x9, x10, lsl #2]     // seed
    movz    x13, #2
    cmp     x10, #3
    b.lt    .Lds_eord
    movz    x13, #3
.Lds_eord:
    mov     x14, xzr                   // j
    mov     w15, w12                   // acc
.Lds_ej:
    cmp     x14, x13
    b.ge    .Lds_ehash
    sub     x16, x19, x14              // t-j
    mov     w17, wzr
    cmp     x16, #0
    b.lt    .Lds_ezero
    WSADD   x17, x20, W_TOK
    ldr     w17, [x17, x16, lsl #2]
.Lds_ezero:
    eor     w15, w15, w17
    movz    w16, #(ENGRAM_PRIME & 0xFFFF)
    movk    w16, #((ENGRAM_PRIME >> 16) & 0xFFFF), lsl #16
    mul     w15, w15, w16
    add     x14, x14, #1
    b       .Lds_ej
.Lds_ehash:
    lsr     w16, w15, #15
    eor     w15, w15, w16
    movz    x16, #18432
    udiv    x17, x15, x16
    msub    w15, w17, w16, w15
    str     w15, [sp, x10, lsl #2]
    add     x10, x10, #1
    b       .Lds_etbl
.Lds_eeng:
    // ---- per site: fetch -> ek/ev caches
    mov     x22, xzr                   // site
.Lds_esite:
    cmp     x22, #5
    b.ge    .Lds_estream
    // emb/key/val/taps ptrs
    lsl     x9, x22, #5
    add     x10, x21, #GT_E0EMB
    add     x10, x10, x9
    ldr     x23, [x10]                 // emb
    ldr     x24, [x10, #8]             // key
    ldr     x25, [x10, #16]            // val
    ldr     x26, [x10, #24]            // taps
    // fetch 6 tables -> ef (W_FETCH)
    mov     x10, xzr                   // tbl
.Lds_ftbl:
    cmp     x10, #6
    b.ge    .Lds_fproj
    ldr     w12, [sp, x10, lsl #2]     // slot
    movz    x13, #18432
    mul     x13, x10, x13
    add     x12, x12, x13              // flat row
    movz    x13, #512
    mul     x12, x12, x13
    add     x12, x23, x12              // src
    movz    x13, #128
    mul     x13, x10, x13
    WSADD   x14, x20, W_FETCH
    add     x13, x14, x13, lsl #2      // dst
    movz    x14, #1
    cmp     x10, #3
    b.lt    .Lds_ford
    movz    x14, #2
.Lds_ford:
    cmp     x19, x14
    b.ge    .Lds_fcopy
    movi    v0.4s, #0
    mov     x15, #32
.Lds_fz:
    str     q0, [x13], #16
    subs    x15, x15, #1
    b.ne    .Lds_fz
    b       .Lds_ftnext
.Lds_fcopy:
    mov     x15, #32
.Lds_fc:
    ldr     q0, [x12], #16
    str     q0, [x13], #16
    subs    x15, x15, #1
    b.ne    .Lds_fc
.Lds_ftnext:
    add     x10, x10, #1
    b       .Lds_ftbl
.Lds_fproj:
    // ek = ef @ key -> EKC[s][t] ; v = ef @ val -> EVP[s][t]
    movz    x9, #3072
    movz    x10, #TMAX
    mul     x10, x22, x10
    add     x10, x10, x19              // s*TMAX + t
    mul     x10, x10, x9               // byte offset
    WSADD   x11, x20, W_EKC
    add     x11, x11, x10              // ek dst
    WSADD   x0, x20, W_FETCH
    mov     x1, x24
    mov     x2, x11
    movz    x3, #1
    movz    x4, #768
    movz    x5, #768
    bl      matmul
    movz    x9, #3072
    movz    x10, #TMAX
    mul     x10, x22, x10
    add     x10, x10, x19
    mul     x10, x10, x9
    WSADD   x11, x20, W_EVP
    add     x11, x11, x10              // vp dst
    WSADD   x0, x20, W_FETCH
    mov     x1, x25
    mov     x2, x11
    movz    x3, #1
    movz    x4, #768
    movz    x5, #768
    bl      matmul
    // ev conv: EVC[s][t] = sum_j taps[j] * EVP[s][t-3j]
    mov     x10, xzr                   // c (step 4)
.Lds_cv:
    cmp     x10, #768
    b.ge    .Lds_cvnext
    // taps[0,c] * EVP[s][t][c]
    add     x11, x26, x10, lsl #2
    ldr     q0, [x11]
    movz    x11, #3072
    movz    x12, #TMAX
    mul     x12, x22, x12
    add     x12, x12, x19
    mul     x12, x12, x11
    WSADD   x13, x20, W_EVP
    add     x13, x13, x12
    add     x13, x13, x10, lsl #2
    ldr     q1, [x13]
    fmul    v0.4s, v0.4s, v1.4s
    // j = 1..3
    mov     x12, #1
.Lds_cvj:
    cmp     x12, #4
    b.ge    .Lds_cvstore
    movz    x13, #3
    mul     x13, x12, x13              // 3j
    sub     x13, x19, x13              // t-3j
    cmp     x13, #0
    b.lt    .Lds_cvjnext
    // taps[j,c]
    movz    x14, #768
    mul     x14, x12, x14
    add     x14, x14, x10
    add     x14, x26, x14, lsl #2
    ldr     q2, [x14]
    // EVP[s][t-3j][c]
    movz    x14, #3072
    movz    x15, #TMAX
    mul     x15, x22, x15
    add     x15, x15, x13
    mul     x15, x15, x14
    WSADD   x14, x20, W_EVP
    add     x14, x14, x15
    add     x14, x14, x10, lsl #2
    ldr     q3, [x14]
    fmla    v0.4s, v2.4s, v3.4s
.Lds_cvjnext:
    add     x12, x12, #1
    b       .Lds_cvj
.Lds_cvstore:
    movz    x11, #3072
    movz    x12, #TMAX
    mul     x12, x22, x12
    add     x12, x12, x19
    mul     x12, x12, x11
    WSADD   x13, x20, W_EVC
    add     x13, x13, x12
    add     x13, x13, x10, lsl #2
    str     q0, [x13]
    add     x10, x10, #4
    b       .Lds_cv
.Lds_cvnext:
    add     x22, x22, #1
    b       .Lds_esite
.Lds_estream:
    .ifdef BAREMETAL
    cbnz    x19, .Lds_mk1
    adrp    x0, path_progress
    add     x0, x0, :lo12:path_progress
    adrp    x1, msg_e
    add     x1, x1, :lo12:msg_e
    movz    x2, #2
    bl      append_file
.Lds_mk1:
    .endif
    add     sp, sp, #32                // pop indices

    // ---- stream = broadcast x0 (4 lanes)
    WSADD   x0, x20, W_X0
    WSADD   x1, x20, W_STREAM
    movz    x2, #1
    bl      bcast_lanes

    // ---- layer loop
    mov     x22, xzr                   // li
.Lds_layer:
    cmp     x22, #20
    b.ge    .Lds_final
    // nx = rmsunit(stream flat 3072)
    WSADD   x0, x20, W_STREAM
    WSADD   x1, x20, W_NX
    movz    x2, #1
    movz    x3, #3072
    bl      rmsunit
    // tmp = nx @ phi_pre[li]
    movz    x9, #49152
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_PHIPRE]
    add     x1, x1, x9
    WSADD   x0, x20, W_NX
    WSADD   x2, x20, W_TMP16
    movz    x3, #1
    movz    x4, #3072
    movz    x5, #4
    bl      matmul
    // b' = b_pre[li] + pre_off (lane = li%4)
    sub     sp, sp, #16
    ldr     x9, [x21, #GT_BPRE]
    lsl     x10, x22, #4
    add     x9, x9, x10
    and     x10, x22, #3
    mov     x11, xzr
.Lds_b1:
    cmp     x11, #4
    b.ge    .Lds_b1d
    ldr     s0, [x9, x11, lsl #2]
    cmp     x11, x10
    b.eq    .Lds_b1p
    fmov    s1, #-4.0
    b       .Lds_b1a
.Lds_b1p:
    fmov    s1, #4.0
.Lds_b1a:
    fadd    s0, s0, s1
    str     s0, [sp, x11, lsl #2]
    add     x11, x11, #1
    b       .Lds_b1
.Lds_b1d:
    ldr     q5, [sp]
    add     sp, sp, #16
    ldr     x9, [x21, #GT_APRE]
    ldr     s6, [x9, x22, lsl #2]
    dup     v6.4s, v6.s[0]
    fmov    s7, #1.0
    dup     v7.4s, v7.s[0]
    // hpre = sigmoid(a*tmp + b')  (4 floats)
    WSADD   x9, x20, W_TMP16
    ldr     q0, [x9]
    fmul    v0.4s, v0.4s, v6.4s
    fadd    v0.4s, v0.4s, v5.4s
    fneg    v0.4s, v0.4s
    bl      vexp4
    fadd    v0.4s, v0.4s, v7.4s
    dup     v3.4s, v7.s[0]
    fdiv    v0.4s, v3.4s, v0.4s
    WSADD   x9, x20, W_HPRE
    str     q0, [x9]
    // u = sum_n hpre[n] * stream[n]
    WSADD   x0, x20, W_STREAM
    WSADD   x1, x20, W_HPRE
    WSADD   x2, x20, W_U
    movz    x3, #1
    bl      lane_mix
    // xw = u
    WSADD   x0, x20, W_XW
    WSADD   x1, x20, W_U
    movz    x2, #768
    bl      fcopy
    // engram inject?
    mov     x23, #-1
    cmp     x22, #3
    b.eq    .Lds_si0
    cmp     x22, #7
    b.eq    .Lds_si1
    cmp     x22, #11
    b.eq    .Lds_si2
    cmp     x22, #15
    b.eq    .Lds_si3
    cmp     x22, #19
    b.eq    .Lds_si4
    b       .Lds_nosite
.Lds_si0:
    mov     x23, #0
    b       .Lds_site
.Lds_si1:
    mov     x23, #1
    b       .Lds_site
.Lds_si2:
    mov     x23, #2
    b       .Lds_site
.Lds_si3:
    mov     x23, #3
    b       .Lds_site
.Lds_si4:
    mov     x23, #4
.Lds_site:
    // rx = rmsunit(xw); re = rmsunit(EKC[s][t]); alpha = sigmoid(dot/sqrt768)
    WSADD   x0, x20, W_XW
    WSADD   x1, x20, W_RX
    movz    x2, #1
    movz    x3, #768
    bl      rmsunit
    movz    x9, #3072
    movz    x10, #TMAX
    mul     x10, x23, x10
    add     x10, x10, x19
    mul     x10, x10, x9
    WSADD   x0, x20, W_EKC
    add     x0, x0, x10
    WSADD   x1, x20, W_RE
    movz    x2, #1
    movz    x3, #768
    bl      rmsunit
    WSADD   x0, x20, W_RX
    WSADD   x1, x20, W_RE
    movz    x2, #768
    bl      dotn
    movz    w9, #(INV_SQRT768 & 0xFFFF)
    movk    w9, #((INV_SQRT768 >> 16) & 0xFFFF), lsl #16
    fmov    s1, w9
    fmul    s0, s0, s1
    bl      ssigmoid
    dup     v4.4s, v0.s[0]
    // xw += alpha * EVC[s][t]
    movz    x9, #3072
    movz    x10, #TMAX
    mul     x10, x23, x10
    add     x10, x10, x19
    mul     x10, x10, x9
    WSADD   x11, x20, W_EVC
    add     x11, x11, x10              // ev
    WSADD   x10, x20, W_XW
    mov     x12, #192
.Lds_inj:
    ldr     q0, [x11], #16
    ldr     q1, [x10]
    fmla    v1.4s, v0.4s, v4.4s
    str     q1, [x10], #16
    subs    x12, x12, #1
    b.ne    .Lds_inj
.Lds_nosite:
    // skip = xw ; xn = zcrms(xw, z0[li])
    WSADD   x0, x20, W_SKIP
    WSADD   x1, x20, W_XW
    movz    x2, #768
    bl      fcopy
    movz    x9, #3072
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_Z0]
    add     x1, x1, x9
    WSADD   x0, x20, W_XW
    WSADD   x2, x20, W_XN
    movz    x3, #1
    movz    x4, #1
    movz    x5, #768
    bl      headnorm
    // q/k/v projections -> attn scratch
    MOVL    x9, 1769472
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_WQ]
    add     x1, x1, x9
    WSADD   x0, x20, W_XN
    WSADD   x2, x20, W_ATTNWS          // q @ 0
    movz    x3, #1
    movz    x4, #768
    movz    x5, #576
    bl      matmul
    MOVL    x9, 294912
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_WK]
    add     x1, x1, x9
    WSADD   x0, x20, W_XN
    WSADD   x2, x20, W_ATTNWS
    add     x2, x2, #576*4             // k
    movz    x3, #1
    movz    x4, #768
    movz    x5, #96
    bl      matmul
    MOVL    x9, 393216
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_WV]
    add     x1, x1, x9
    WSADD   x0, x20, W_XN
    WSADD   x2, x20, W_ATTNWS
    add     x2, x2, #672*4             // v
    movz    x3, #1
    movz    x4, #768
    movz    x5, #128
    bl      matmul
    // store pre-conv into QP/KP/VP caches at [li][t]
    movz    x9, #TMAX
    mul     x9, x22, x9
    add     x9, x9, x19                // li*TMAX + t
    movz    x10, #2304
    mul     x10, x9, x10
    WSADD   x0, x20, W_QP
    add     x0, x0, x10
    WSADD   x1, x20, W_ATTNWS
    movz    x2, #576
    bl      fcopy
    movz    x9, #TMAX
    mul     x9, x22, x9
    add     x9, x9, x19
    movz    x10, #384
    mul     x10, x9, x10
    WSADD   x0, x20, W_KP
    add     x0, x0, x10
    WSADD   x1, x20, W_ATTNWS
    add     x1, x1, #576*4
    movz    x2, #96
    bl      fcopy
    movz    x9, #TMAX
    mul     x9, x22, x9
    add     x9, x9, x19
    movz    x10, #512
    mul     x10, x9, x10
    WSADD   x0, x20, W_VP
    add     x0, x0, x10
    WSADD   x1, x20, W_ATTNWS
    add     x1, x1, #672*4
    movz    x2, #128
    bl      fcopy
    // conv taps (single position): qc/kc/vc
    // qc[c] = qt0*q[c] + (t>=1)qt1*QP[li][t-1][c] + (t>=2)qt2*QP[li][t-2][c]
    movz    x9, #6912
    mul     x9, x22, x9
    ldr     x23, [x21, #GT_QT]
    add     x23, x23, x9               // qt
    WSADD   x24, x20, W_ATTNWS         // q
    WSADD   x25, x20, W_ATTNWS
    add     x25, x25, #800*4           // qc
    movz    x26, #576                  // C
    bl      ds_conv1
    movz    x9, #1152
    mul     x9, x22, x9
    ldr     x23, [x21, #GT_KT]
    add     x23, x23, x9
    WSADD   x24, x20, W_ATTNWS
    add     x24, x24, #576*4           // k
    WSADD   x25, x20, W_ATTNWS
    MOVL    x16, 5504
    add     x25, x25, x16          // kc
    movz    x26, #96
    // KP cache base for taps
    movz    x9, #TMAX
    mul     x9, x22, x9
    WSADD   x27, x20, W_KP
    add     x27, x27, x9, lsl #0       // note: needs (li*TMAX + t-j)*384 computed inside
    bl      ds_conv1k
    movz    x9, #1536
    mul     x9, x22, x9
    ldr     x23, [x21, #GT_VT]
    add     x23, x23, x9
    WSADD   x24, x20, W_ATTNWS
    add     x24, x24, #672*4           // v
    WSADD   x25, x20, W_ATTNWS
    MOVL    x16, 5888
    add     x25, x25, x16          // vc
    movz    x26, #128
    bl      ds_conv1v
    cbnz    x22, .Lds_nd0
    cmp     x19, #T0-1
    b.ne    .Lds_nd0
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lds_nd0
    adrp    x0, path_o_dsqc
    add     x0, x0, :lo12:path_o_dsqc
    WSADD   x1, x20, W_ATTNWS
    MOVL    x16, 3200
    add     x1, x1, x16
    movz    x2, #576*4
    bl      write_file
    adrp    x0, path_o_dskvc
    add     x0, x0, :lo12:path_o_dskvc
    WSADD   x1, x20, W_ATTNWS
    MOVL    x16, 5504
    add     x1, x1, x16
    movz    x2, #224*4
    bl      write_file
.Lds_nd0:
    // q heads: zcrms + rope -> qh (attn scratch 1600)
    mov     x23, xzr                   // h
.Lds_qh:
    cmp     x23, #12
    b.ge    .Lds_khead
    movz    x9, #192
    mul     x9, x23, x9
    WSADD   x0, x20, W_ATTNWS
    add     x0, x0, #800*4
    add     x0, x0, x9                 // qc[h]
    ldr     x1, [x21, #GT_QN]
    movz    x10, #192
    mul     x10, x22, x10
    add     x1, x1, x10                // qn[li]
    WSADD   x2, x20, W_ATTNWS
    MOVL    x16, 6400
    add     x2, x2, x16
    add     x2, x2, x9                 // qh[h]
    movz    x3, #1
    movz    x4, #1
    movz    x5, #48
    bl      headnorm
    // rope at position t on qh[h]  (recompute x9: headnorm clobbers it)
    movz    x9, #192
    mul     x9, x23, x9
    WSADD   x0, x20, W_ATTNWS
    MOVL    x16, 6400
    add     x0, x0, x16
    add     x0, x0, x9
    ldr     x1, [x21, #GT_ROPEC]
    ldr     x2, [x21, #GT_ROPES]
    movz    x10, #96
    mul     x10, x19, x10              // t*24*4
    add     x1, x1, x10
    add     x2, x2, x10
    movz    x3, #1
    movz    x4, #1
    bl      rope
    add     x23, x23, #1
    b       .Lds_qh
.Lds_khead:
    // k heads: zcrms + rope -> store into KC[li][t]
    mov     x23, xzr
.Lds_kh:
    cmp     x23, #2
    b.ge    .Lds_vcache
    movz    x9, #192
    mul     x9, x23, x9
    WSADD   x0, x20, W_ATTNWS
    MOVL    x16, 5504
    add     x0, x0, x16
    add     x0, x0, x9                 // kc[h]
    ldr     x1, [x21, #GT_KN]
    movz    x10, #192
    mul     x10, x22, x10
    add     x1, x1, x10                // kn[li]
    mov     x2, x0                     // in place
    movz    x3, #1
    movz    x4, #1
    movz    x5, #48
    bl      headnorm
    // rope at position t on kc[h]
    movz    x9, #192
    mul     x9, x23, x9
    WSADD   x0, x20, W_ATTNWS
    MOVL    x16, 5504
    add     x0, x0, x16
    add     x0, x0, x9
    ldr     x1, [x21, #GT_ROPEC]
    ldr     x2, [x21, #GT_ROPES]
    movz    x10, #96
    mul     x10, x19, x10              // t*24*4
    add     x1, x1, x10
    add     x2, x2, x10
    movz    x3, #1
    movz    x4, #1
    bl      rope
    // store roped k into KC[li][t] + h*192
    movz    x9, #TMAX
    mul     x9, x22, x9
    add     x9, x9, x19                // li*TMAX + t
    movz    x10, #384
    mul     x10, x9, x10
    movz    x9, #192
    mul     x9, x23, x9
    add     x10, x10, x9
    WSADD   x0, x20, W_KC
    add     x0, x0, x10                // KC[li][t][h]
    WSADD   x1, x20, W_ATTNWS
    MOVL    x16, 5504
    add     x1, x1, x16
    movz    x9, #192
    mul     x9, x23, x9
    add     x1, x1, x9                 // kc[h]
    movz    x2, #48
    bl      fcopy
    add     x23, x23, #1
    b       .Lds_kh
.Lds_vcache:
    // store vc -> VC[li][t]
    movz    x9, #TMAX
    mul     x9, x22, x9
    add     x9, x9, x19
    movz    x10, #512
    mul     x10, x9, x10
    WSADD   x0, x20, W_VC
    add     x0, x0, x10
    WSADD   x1, x20, W_ATTNWS
    MOVL    x16, 5888
    add     x1, x1, x16
    movz    x2, #128
    bl      fcopy
    cbnz    x22, .Lds_nd3
    cmp     x19, #T0-1
    b.ne    .Lds_nd3
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lds_nd3
    adrp    x0, path_o_dskc
    add     x0, x0, :lo12:path_o_dskc
    WSADD   x1, x20, W_KC
    MOVL    x2, 99*96*4
    bl      write_file
    adrp    x0, path_o_ds_vc
    add     x0, x0, :lo12:path_o_ds_vc
    WSADD   x1, x20, W_VC
    MOVL    x2, 99*128*4
    bl      write_file
.Lds_nd3:
    // attention per q head
    mov     x23, xzr                   // h
.Lds_att:
    cmp     x23, #12
    b.ge    .Lds_gate
    // scores[s] = dot48(qh[h], KC[li][s][kvh]) * inv_sqrt48, s = 0..t
    mov     x24, xzr                   // s
.Lds_as:
    cmp     x24, x19
    b.gt    .Lds_asm
    // qh[h]
    movz    x9, #192
    mul     x9, x23, x9
    WSADD   x0, x20, W_ATTNWS
    MOVL    x16, 6400
    add     x0, x0, x16
    add     x0, x0, x9
    // KC[li][s] + kvh*192
    movz    x10, #TMAX
    mul     x10, x22, x10
    add     x10, x10, x24              // li*TMAX + s
    movz    x11, #384
    mul     x10, x10, x11
    WSADD   x1, x20, W_KC
    add     x1, x1, x10
    cmp     x23, #6
    b.lt    .Lds_akv
    add     x1, x1, #192
.Lds_akv:
    movz    x2, #48
    bl      dotn
    movz    w9, #(INV_SQRT48 & 0xFFFF)
    movk    w9, #((INV_SQRT48 >> 16) & 0xFFFF), lsl #16
    fmov    s1, w9
    fmul    s0, s0, s1
    WSADD   x9, x20, W_ATTNWS
    MOVL    x16, 14848
    add     x9, x9, x16
    str     s0, [x9, x24, lsl #2]
    add     x24, x24, #1
    b       .Lds_as
.Lds_asm:
    WSADD   x0, x20, W_ATTNWS
    MOVL    x16, 14848
    add     x0, x0, x16
    mov     x1, x0
    add     x2, x19, #1
    bl      softmax_row
    // oh[h] = sum_s scores[s] * VC[li][s][kvh]
    movz    x9, #256
    mul     x9, x23, x9
    WSADD   x10, x20, W_ATTNWS
    MOVL    x16, 8704
    add     x10, x10, x16
    add     x25, x10, x9               // oh[h]
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
    movi    v8.4s, #0
    movi    v9.4s, #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0
    mov     x24, xzr                   // s
.Lds_aw:
    cmp     x24, x19
    b.gt    .Lds_awstore
    WSADD   x9, x20, W_ATTNWS
    MOVL    x16, 14848
    add     x9, x9, x16
    ldr     s16, [x9, x24, lsl #2]
    dup     v16.4s, v16.s[0]
    movz    x10, #TMAX
    mul     x10, x22, x10
    add     x10, x10, x24
    movz    x11, #512
    mul     x10, x10, x11
    WSADD   x9, x20, W_VC
    add     x9, x9, x10
    cmp     x23, #6
    b.lt    .Lds_av
    add     x9, x9, #256
.Lds_av:
    ldr     q17, [x9, #0]
    fmla    v0.4s, v16.4s, v17.4s
    ldr     q17, [x9, #16]
    fmla    v1.4s, v16.4s, v17.4s
    ldr     q17, [x9, #32]
    fmla    v2.4s, v16.4s, v17.4s
    ldr     q17, [x9, #48]
    fmla    v3.4s, v16.4s, v17.4s
    ldr     q17, [x9, #64]
    fmla    v4.4s, v16.4s, v17.4s
    ldr     q17, [x9, #80]
    fmla    v5.4s, v16.4s, v17.4s
    ldr     q17, [x9, #96]
    fmla    v6.4s, v16.4s, v17.4s
    ldr     q17, [x9, #112]
    fmla    v7.4s, v16.4s, v17.4s
    ldr     q17, [x9, #128]
    fmla    v8.4s, v16.4s, v17.4s
    ldr     q17, [x9, #144]
    fmla    v9.4s, v16.4s, v17.4s
    ldr     q17, [x9, #160]
    fmla    v10.4s, v16.4s, v17.4s
    ldr     q17, [x9, #176]
    fmla    v11.4s, v16.4s, v17.4s
    ldr     q17, [x9, #192]
    fmla    v12.4s, v16.4s, v17.4s
    ldr     q17, [x9, #208]
    fmla    v13.4s, v16.4s, v17.4s
    ldr     q17, [x9, #224]
    fmla    v14.4s, v16.4s, v17.4s
    ldr     q17, [x9, #240]
    fmla    v15.4s, v16.4s, v17.4s
    add     x24, x24, #1
    b       .Lds_aw
.Lds_awstore:
    str     q0, [x25, #0]
    str     q1, [x25, #16]
    str     q2, [x25, #32]
    str     q3, [x25, #48]
    str     q4, [x25, #64]
    str     q5, [x25, #80]
    str     q6, [x25, #96]
    str     q7, [x25, #112]
    str     q8, [x25, #128]
    str     q9, [x25, #144]
    str     q10, [x25, #160]
    str     q11, [x25, #176]
    str     q12, [x25, #192]
    str     q13, [x25, #208]
    str     q14, [x25, #224]
    str     q15, [x25, #240]
    add     x23, x23, #1
    b       .Lds_att
.Lds_gate:
    cbnz    x22, .Lds_nd4
    cmp     x19, #T0-1
    b.ne    .Lds_nd4
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lds_nd4
    adrp    x0, path_o_dsqh
    add     x0, x0, :lo12:path_o_dsqh
    WSADD   x1, x20, W_ATTNWS
    MOVL    x16, 6400
    add     x1, x1, x16
    movz    x2, #576*4
    bl      write_file
    adrp    x0, path_o_dsoh
    add     x0, x0, :lo12:path_o_dsoh
    WSADD   x1, x20, W_ATTNWS
    MOVL    x16, 8704
    add     x1, x1, x16
    movz    x2, #768*4
    bl      write_file
.Lds_nd4:
    // gate = xn @ Wg ; oh *= sigmoid(gate) ; attn_out = oh @ Wo
    MOVL    x9, 2359296
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_WG]
    add     x1, x1, x9
    WSADD   x0, x20, W_XN
    WSADD   x2, x20, W_ATTNWS
    MOVL    x16, 11776
    add     x2, x2, x16            // gate
    movz    x3, #1
    movz    x4, #768
    movz    x5, #768
    bl      matmul
    // oh *= sigmoid(gate)
    WSADD   x23, x20, W_ATTNWS
    MOVL    x16, 8704
    add     x23, x23, x16          // oh
    WSADD   x24, x20, W_ATTNWS
    MOVL    x16, 11776
    add     x24, x24, x16          // gate
    mov     x25, xzr
.Lds_sg:
    cmp     x25, #768
    b.ge    .Lds_oproj
    add     x9, x24, x25, lsl #2
    ldr     q4, [x9]
    fneg    v0.4s, v4.4s
    bl      vexp4
    fmov    s3, #1.0
    dup     v3.4s, v3.s[0]
    fadd    v0.4s, v0.4s, v3.4s
    fdiv    v4.4s, v3.4s, v0.4s
    add     x9, x23, x25, lsl #2
    ldr     q0, [x9]
    fmul    v0.4s, v0.4s, v4.4s
    str     q0, [x9]
    add     x25, x25, #4
    b       .Lds_sg
.Lds_oproj:
    MOVL    x9, 2359296
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_WO]
    add     x1, x1, x9
    WSADD   x0, x20, W_ATTNWS
    MOVL    x16, 8704
    add     x0, x0, x16
    WSADD   x2, x20, W_ATTNOUT
    movz    x3, #1
    movz    x4, #768
    movz    x5, #768
    bl      matmul
    cbnz    x22, .Lds_nd1
    cmp     x19, #T0-1
    b.ne    .Lds_nd1
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lds_nd1
    adrp    x0, path_o_dsattn
    add     x0, x0, :lo12:path_o_dsattn
    WSADD   x1, x20, W_ATTNOUT
    movz    x2, #768*4
    bl      write_file
.Lds_nd1:
    // xn = zcrms(attn_out, posta[li]) ; xw = skip + sigmoid(gate[li])*xn
    movz    x9, #3072
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_POSTA]
    add     x1, x1, x9
    WSADD   x0, x20, W_ATTNOUT
    WSADD   x2, x20, W_XN
    movz    x3, #1
    movz    x4, #1
    movz    x5, #768
    bl      headnorm
    ldr     x9, [x21, #GT_GATE]
    ldr     s0, [x9, x22, lsl #2]
    bl      ssigmoid
    WSADD   x0, x20, W_SKIP
    WSADD   x1, x20, W_XN
    WSADD   x2, x20, W_XW
    movz    x3, #768
    bl      gate_axpy
    WSADD   x0, x20, W_SKIP
    WSADD   x1, x20, W_XW
    movz    x2, #768
    bl      fcopy
    // xn = zcrms(xw, preh[li]) ; hadamard single row -> W_Y
    movz    x9, #3072
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_PREH]
    add     x1, x1, x9
    WSADD   x0, x20, W_XW
    WSADD   x2, x20, W_XN
    movz    x3, #1
    movz    x4, #1
    movz    x5, #768
    bl      headnorm
    // cond: c = xn @ cond_v ; softmax ; cond = 1 + c @ cond_u
    movz    x9, #24576
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_H_CONDV]
    add     x1, x1, x9
    WSADD   x0, x20, W_XN
    WSADD   x2, x20, W_MLPWS
    MOVL    x16, 4096
    add     x2, x2, x16            // c
    movz    x3, #1
    movz    x4, #768
    movz    x5, #8
    bl      matmul
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 4096
    add     x0, x0, x16
    mov     x1, x0
    movz    x2, #8
    bl      softmax_row
    movz    x9, #32768
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_H_CONDU]
    add     x1, x1, x9
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 4096
    add     x0, x0, x16
    WSADD   x2, x20, W_MLPWS           // cond @ 0
    movz    x3, #1
    movz    x4, #8
    movz    x5, #1024
    bl      matmul
    WSADD   x0, x20, W_MLPWS
    movz    x1, #1024
    bl      add1_inplace
    // z = pad(xn) ; z *= d1 ; kron ; perm p1
    WSADD   x0, x20, W_XN
    WSADD   x1, x20, W_MLPWS
    MOVL    x16, 4128
    add     x1, x1, x16            // z
    movz    x2, #1
    bl      pad_rows
    movz    x9, #4096
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_H_D1]
    add     x1, x1, x9
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 4128
    add     x0, x0, x16
    movz    x2, #1
    movz    x3, #1024
    bl      rowscale
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 4128
    add     x0, x0, x16
    movz    x9, #4096
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_H_W1A]
    add     x1, x1, x9
    ldr     x2, [x21, #GT_H_W1B]
    add     x2, x2, x9
    WSADD   x3, x20, W_MLPWS
    MOVL    x16, 8224
    add     x3, x3, x16            // z2
    movz    x4, #1
    bl      kron32
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 8224
    add     x0, x0, x16
    ldr     x1, [x21, #GT_PERM1]
    WSADD   x2, x20, W_MLPWS
    MOVL    x16, 4128
    add     x2, x2, x16
    movz    x3, #1
    movz    x4, #1024
    bl      permute
    // z = silu(d2*cond*z + b2)
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 4128
    add     x0, x0, x16
    WSADD   x1, x20, W_MLPWS           // cond
    movz    x9, #4096
    mul     x9, x22, x9
    ldr     x2, [x21, #GT_H_D2]
    add     x2, x2, x9
    ldr     x3, [x21, #GT_H_B2]
    add     x3, x3, x9
    movz    x4, #1
    movz    x5, #1024
    bl      cond_b2
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 4128
    add     x0, x0, x16
    movz    x1, #1024
    bl      silu_inplace
    // kron w2 ; perm p2 ; d3 ; kron w3 ; d4 -> W_Y
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 4128
    add     x0, x0, x16
    movz    x9, #4096
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_H_W2A]
    add     x1, x1, x9
    ldr     x2, [x21, #GT_H_W2B]
    add     x2, x2, x9
    WSADD   x3, x20, W_MLPWS
    MOVL    x16, 8224
    add     x3, x3, x16
    movz    x4, #1
    bl      kron32
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 8224
    add     x0, x0, x16
    ldr     x1, [x21, #GT_PERM2]
    WSADD   x2, x20, W_MLPWS
    MOVL    x16, 4128
    add     x2, x2, x16
    movz    x3, #1
    movz    x4, #1024
    bl      permute
    movz    x9, #4096
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_H_D3]
    add     x1, x1, x9
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 4128
    add     x0, x0, x16
    movz    x2, #1
    movz    x3, #1024
    bl      rowscale
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 4128
    add     x0, x0, x16
    movz    x9, #4096
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_H_W3A]
    add     x1, x1, x9
    ldr     x2, [x21, #GT_H_W3B]
    add     x2, x2, x9
    WSADD   x3, x20, W_MLPWS
    MOVL    x16, 8224
    add     x3, x3, x16
    movz    x4, #1
    bl      kron32
    movz    x9, #4096
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_H_D4]
    add     x1, x1, x9
    WSADD   x0, x20, W_MLPWS
    MOVL    x16, 8224
    add     x0, x0, x16
    WSADD   x2, x20, W_Y
    movz    x3, #1
    bl      d4_truncate
    // bout = skip + hada ; y = bout - u
    WSADD   x0, x20, W_Y
    WSADD   x1, x20, W_SKIP
    movz    x2, #768
    bl      add_inplace
    WSADD   x0, x20, W_Y
    WSADD   x1, x20, W_U
    movz    x2, #768
    bl      sub_inplace
    cbnz    x22, .Lds_nd2
    cmp     x19, #T0-1
    b.ne    .Lds_nd2
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lds_nd2
    adrp    x0, path_o_dsy
    add     x0, x0, :lo12:path_o_dsy
    WSADD   x1, x20, W_Y
    movz    x2, #768*4
    bl      write_file
.Lds_nd2:
    // mhc_post single
    movz    x9, #49152
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_PHIPOST]
    add     x1, x1, x9
    WSADD   x0, x20, W_NX
    WSADD   x2, x20, W_TMP16
    movz    x3, #1
    movz    x4, #3072
    movz    x5, #4
    bl      matmul
    // b'' = b_post[li] + post_off
    sub     sp, sp, #16
    ldr     x9, [x21, #GT_BPOST]
    lsl     x10, x22, #4
    add     x9, x9, x10
    and     x10, x22, #3
    mov     x11, xzr
.Lds_b2:
    cmp     x11, #4
    b.ge    .Lds_b2d
    ldr     s0, [x9, x11, lsl #2]
    cmp     x11, x10
    b.eq    .Lds_b2p
    fmov    s1, #-4.0
    b       .Lds_b2a
.Lds_b2p:
    fmov    s1, wzr
.Lds_b2a:
    fadd    s0, s0, s1
    str     s0, [sp, x11, lsl #2]
    add     x11, x11, #1
    b       .Lds_b2
.Lds_b2d:
    ldr     q5, [sp]
    add     sp, sp, #16
    ldr     x9, [x21, #GT_APOST]
    ldr     s6, [x9, x22, lsl #2]
    dup     v6.4s, v6.s[0]
    fmov    s7, #1.0
    dup     v7.4s, v7.s[0]
    WSADD   x9, x20, W_TMP16
    ldr     q0, [x9]
    fmul    v0.4s, v0.4s, v6.4s
    fadd    v0.4s, v0.4s, v5.4s
    fneg    v0.4s, v0.4s
    bl      vexp4
    fadd    v0.4s, v0.4s, v7.4s
    dup     v3.4s, v7.s[0]
    fdiv    v0.4s, v3.4s, v0.4s
    fmov    s3, #2.0
    dup     v3.4s, v3.s[0]
    fmul    v0.4s, v0.4s, v3.4s
    WSADD   x9, x20, W_HPOST
    str     q0, [x9]
    // res = nx @ phi_res[li] ; reslog = a_res*res + b_res[li]
    MOVL    x9, 196608
    mul     x9, x22, x9
    ldr     x1, [x21, #GT_PHIRES]
    add     x1, x1, x9
    WSADD   x0, x20, W_NX
    WSADD   x2, x20, W_RES
    movz    x3, #1
    movz    x4, #3072
    movz    x5, #16
    bl      matmul
    ldr     x9, [x21, #GT_ARES]
    ldr     s6, [x9, x22, lsl #2]
    dup     v6.4s, v6.s[0]
    ldr     x9, [x21, #GT_BRES]
    lsl     x10, x22, #6
    add     x9, x9, x10
    WSADD   x12, x20, W_RES
    mov     x13, xzr
.Lds_rl:
    cmp     x13, #4
    b.ge    .Lds_sk
    ldr     q0, [x12, x13, lsl #4]
    fmul    v0.4s, v0.4s, v6.4s
    ldr     q1, [x9, x13, lsl #4]
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x12, x13, lsl #4]
    add     x13, x13, #1
    b       .Lds_rl
.Lds_sk:
    WSADD   x0, x20, W_RES
    WSADD   x1, x20, W_HRES
    movz    x2, #1
    bl      sinkhorn4
    // stream2 = hres x stream + hpost * y  (single position)
    WSADD   x0, x20, W_STREAM
    WSADD   x1, x20, W_HRES
    WSADD   x2, x20, W_HPOST
    WSADD   x3, x20, W_Y
    WSADD   x4, x20, W_STREAM2
    movz    x5, #1
    bl      stream_update
    WSADD   x0, x20, W_STREAM
    WSADD   x1, x20, W_STREAM2
    movz    x2, #3072
    bl      fcopy
    // debug: dump layer-0 intermediates at t == T0-1
    cbnz    x22, .Lds_nodbg
    cmp     x19, #T0-1
    b.ne    .Lds_nodbg
    adrp    x9, gt
    add     x9, x9, :lo12:gt
    ldr     x9, [x9, #GT_DEBUG]
    cbz     x9, .Lds_nodbg
    adrp    x0, path_o_dsu
    add     x0, x0, :lo12:path_o_dsu
    WSADD   x1, x20, W_U
    movz    x2, #768*4
    bl      write_file
    adrp    x0, path_o_dsstream
    add     x0, x0, :lo12:path_o_dsstream
    WSADD   x1, x20, W_STREAM
    movz    x2, #3072*4
    bl      write_file
.Lds_nodbg:
    add     x22, x22, #1
    b       .Lds_layer
.Lds_final:
    .ifdef BAREMETAL
    cbnz    x19, .Lds_mk2
    adrp    x0, path_progress
    add     x0, x0, :lo12:path_progress
    adrp    x1, msg_l
    add     x1, x1, :lo12:msg_l
    movz    x2, #2
    bl      append_file
.Lds_mk2:
    .endif
    // logits only needed once t >= T0-1 (skip during prefill)
    cmp     x19, #T0-1
    b.lt    .Lds_done
    // x_mean, x_final, logits
    WSADD   x0, x20, W_STREAM
    WSADD   x1, x20, W_XMEAN
    movz    x2, #1
    bl      mean_lanes
    ldr     x1, [x21, #GT_FINAL]
    WSADD   x0, x20, W_XMEAN
    WSADD   x2, x20, W_XFIN
    movz    x3, #1
    movz    x4, #1
    movz    x5, #768
    bl      headnorm
    WSADD   x0, x20, W_XFIN
    ldr     x1, [x21, #GT_EMB]
    WSADD   x2, x20, W_LOGITS
    movz    x3, #1
    movz    x4, #768
    movz    x5, #8192
    movz    x6, #0
    bl      matmul_T
.Lds_done:
    ldr     x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

// ----------------------------------------------------------------------------
// ds_conv1: single-position 3-tap conv for q (576ch). Uses x19=t, x20=ws,
// x22=li, x23=taps, x24=in(q), x25=out(qc), x26=C. Caches QP/KP/VP shared:
// in = current projection; earlier positions read from cache at (li*TMAX+t-j).
// selects cache by C: 576->QP(2304B), 96->KP(384B), 128->VP(512B)
// ----------------------------------------------------------------------------
ds_conv1:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x10, xzr                   // c
.Lc1_c:
    cmp     x10, x26
    b.ge    .Lc1_done
    // taps[0,c]*in[c]
    add     x11, x23, x10, lsl #2
    ldr     q0, [x11]
    add     x11, x24, x10, lsl #2
    ldr     q1, [x11]
    fmul    v0.4s, v0.4s, v1.4s
    // j = 1..2
    mov     x12, #1
.Lc1_j:
    cmp     x12, #3
    b.ge    .Lc1_store
    sub     x13, x19, x12              // t-j
    cmp     x13, #0
    b.lt    .Lc1_jnext
    // taps[j,c]
    movz    x14, #576
    cmp     x26, #576
    b.eq    .Lc1_s1
    movz    x14, #96
    cmp     x26, #96
    b.eq    .Lc1_s1
    movz    x14, #128
.Lc1_s1:
    mul     x14, x12, x14
    add     x14, x14, x10
    add     x14, x23, x14, lsl #2
    ldr     q2, [x14]
    // cache ptr: stride by C
    movz    x14, #TMAX
    mul     x14, x22, x14
    add     x14, x14, x13              // li*TMAX + (t-j)
    movz    x15, #2304
    cmp     x26, #576
    b.eq    .Lc1_s2
    movz    x15, #384
    cmp     x26, #96
    b.eq    .Lc1_s2
    movz    x15, #512
.Lc1_s2:
    mul     x14, x14, x15
    cmp     x26, #576
    b.eq    .Lc1_qp
    cmp     x26, #96
    b.eq    .Lc1_kp
    WSADD   x15, x20, W_VP
    b       .Lc1_ld
.Lc1_qp:
    WSADD   x15, x20, W_QP
    b       .Lc1_ld
.Lc1_kp:
    WSADD   x15, x20, W_KP
.Lc1_ld:
    add     x14, x15, x14
    add     x14, x14, x10, lsl #2
    ldr     q3, [x14]
    fmla    v0.4s, v2.4s, v3.4s
.Lc1_jnext:
    add     x12, x12, #1
    b       .Lc1_j
.Lc1_store:
    add     x11, x25, x10, lsl #2
    str     q0, [x11]
    add     x10, x10, #4
    b       .Lc1_c
.Lc1_done:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// aliases for the k/v variants (same code, different regs set by caller)
    .equ ds_conv1k, ds_conv1
    .equ ds_conv1v, ds_conv1
// ----------------------------------------------------------------------------
    .section .rodata
    .align 3
// map table: (path, bytes, gt offset) triples, null-terminated
map_table:
    .quad path_embedding, 25165824, GT_EMB
    .quad path_final,     3072,     GT_FINAL
    .quad path_z0,        61440,    GT_Z0
    .quad path_posta,     61440,    GT_POSTA
    .quad path_preh,      61440,    GT_PREH
    .quad path_gate,      80,       GT_GATE
    .quad path_wq,        35389440, GT_WQ
    .quad path_wk,        5898240,  GT_WK
    .quad path_wv,        7864320,  GT_WV
    .quad path_wg,        47185920, GT_WG
    .quad path_wo,        47185920, GT_WO
    .quad path_qn,        3840,     GT_QN
    .quad path_kn,        3840,     GT_KN
    .quad path_qt,        138240,   GT_QT
    .quad path_kt,        23040,    GT_KT
    .quad path_vt,        30720,    GT_VT
    .quad path_phipre,    983040,   GT_PHIPRE
    .quad path_phipost,   983040,   GT_PHIPOST
    .quad path_phires,    3932160,  GT_PHIRES
    .quad path_bpre,      320,      GT_BPRE
    .quad path_bpost,     320,      GT_BPOST
    .quad path_bres,      1280,     GT_BRES
    .quad path_apre,      80,       GT_APRE
    .quad path_apost,     80,       GT_APOST
    .quad path_ares,      80,       GT_ARES
    .quad path_hw1a,      81920,    GT_H_W1A
    .quad path_hw1b,      81920,    GT_H_W1B
    .quad path_hw2a,      81920,    GT_H_W2A
    .quad path_hw2b,      81920,    GT_H_W2B
    .quad path_hw3a,      81920,    GT_H_W3A
    .quad path_hw3b,      81920,    GT_H_W3B
    .quad path_hd1,       81920,    GT_H_D1
    .quad path_hd2,       81920,    GT_H_D2
    .quad path_hd3,       81920,    GT_H_D3
    .quad path_hd4,       81920,    GT_H_D4
    .quad path_hb2,       81920,    GT_H_B2
    .quad path_hcondv,    491520,   GT_H_CONDV
    .quad path_hcondu,    655360,   GT_H_CONDU
    .quad path_perm1,     4096,     GT_PERM1
    .quad path_perm2,     4096,     GT_PERM2
    .quad path_e0emb,     56623104, GT_E0EMB
    .quad path_e0key,     2359296,  GT_E0EMB+8
    .quad path_e0val,     2359296,  GT_E0EMB+16
    .quad path_e0taps,    12288,    GT_E0EMB+24
    .quad path_e1emb,     56623104, GT_E0EMB+32
    .quad path_e1key,     2359296,  GT_E0EMB+40
    .quad path_e1val,     2359296,  GT_E0EMB+48
    .quad path_e1taps,    12288,    GT_E0EMB+56
    .quad path_e2emb,     56623104, GT_E0EMB+64
    .quad path_e2key,     2359296,  GT_E0EMB+72
    .quad path_e2val,     2359296,  GT_E0EMB+80
    .quad path_e2taps,    12288,    GT_E0EMB+88
    .quad path_e3emb,     56623104, GT_E0EMB+96
    .quad path_e3key,     2359296,  GT_E0EMB+104
    .quad path_e3val,     2359296,  GT_E0EMB+112
    .quad path_e3taps,    12288,    GT_E0EMB+120
    .quad path_e4emb,     56623104, GT_E0EMB+128
    .quad path_e4key,     2359296,  GT_E0EMB+136
    .quad path_e4val,     2359296,  GT_E0EMB+144
    .quad path_e4taps,    12288,    GT_E0EMB+152
    .quad path_ropec,     24576,    GT_ROPEC
    .quad path_ropes,     24576,    GT_ROPES
    .quad path_cprobes,   258048,   GT_CPROBES
    .quad path_cgain,     336,      GT_CGAIN
    .quad path_cquery,    12288,    GT_CQUERY
    .quad path_crowb,     1344,     GT_CROWB
    .quad path_cproj,     12288,    GT_CPROJ
    .quad path_cbias,     4,        GT_CBIAS
    .quad 0, 0, 0

engram_seeds:
    .word 0x9e3779b9, 0x3c6ef372, 0xdaa66d2b, 0x78dde6e4, 0x1715609d, 0xb54cda56

path_embedding: .asciz "data/embedding.f32"
path_final:     .asciz "data/final_scale.f32"
path_z0:        .asciz "data/z0_scale.f32"
path_posta:     .asciz "data/post_attn_scale.f32"
path_preh:      .asciz "data/pre_hada_scale.f32"
path_gate:      .asciz "data/attn_gate.f32"
path_wq:        .asciz "data/wq_all.f32"
path_wk:        .asciz "data/wk_all.f32"
path_wv:        .asciz "data/wv_all.f32"
path_wg:        .asciz "data/wg_all.f32"
path_wo:        .asciz "data/wo_all.f32"
path_qn:        .asciz "data/qn_all.f32"
path_kn:        .asciz "data/kn_all.f32"
path_qt:        .asciz "data/qt_all.f32"
path_kt:        .asciz "data/kt_all.f32"
path_vt:        .asciz "data/vt_all.f32"
path_phipre:    .asciz "data/phi_pre.f32"
path_phipost:   .asciz "data/phi_post.f32"
path_phires:    .asciz "data/phi_res.f32"
path_bpre:      .asciz "data/b_pre.f32"
path_bpost:     .asciz "data/b_post.f32"
path_bres:      .asciz "data/b_res.f32"
path_apre:      .asciz "data/a_pre.f32"
path_apost:     .asciz "data/a_post.f32"
path_ares:      .asciz "data/a_res.f32"
path_hw1a:      .asciz "data/hada_w1a.f32"
path_hw1b:      .asciz "data/hada_w1b.f32"
path_hw2a:      .asciz "data/hada_w2a.f32"
path_hw2b:      .asciz "data/hada_w2b.f32"
path_hw3a:      .asciz "data/hada_w3a.f32"
path_hw3b:      .asciz "data/hada_w3b.f32"
path_hd1:       .asciz "data/hada_d1.f32"
path_hd2:       .asciz "data/hada_d2.f32"
path_hd3:       .asciz "data/hada_d3.f32"
path_hd4:       .asciz "data/hada_d4.f32"
path_hb2:       .asciz "data/hada_b2.f32"
path_hcondv:    .asciz "data/hada_cond_v.f32"
path_hcondu:    .asciz "data/hada_cond_u.f32"
path_perm1:     .asciz "data/perm1.f32"
path_perm2:     .asciz "data/perm2.f32"
path_e0emb:     .asciz "data/eng0_emb.f32"
path_e0key:     .asciz "data/eng0_key.f32"
path_e0val:     .asciz "data/eng0_val.f32"
path_e0taps:    .asciz "data/eng0_taps.f32"
path_e1emb:     .asciz "data/eng1_emb.f32"
path_e1key:     .asciz "data/eng1_key.f32"
path_e1val:     .asciz "data/eng1_val.f32"
path_e1taps:    .asciz "data/eng1_taps.f32"
path_e2emb:     .asciz "data/eng2_emb.f32"
path_e2key:     .asciz "data/eng2_key.f32"
path_e2val:     .asciz "data/eng2_val.f32"
path_e2taps:    .asciz "data/eng2_taps.f32"
path_e3emb:     .asciz "data/eng3_emb.f32"
path_e3key:     .asciz "data/eng3_key.f32"
path_e3val:     .asciz "data/eng3_val.f32"
path_e3taps:    .asciz "data/eng3_taps.f32"
path_e4emb:     .asciz "data/eng4_emb.f32"
path_e4key:     .asciz "data/eng4_key.f32"
path_e4val:     .asciz "data/eng4_val.f32"
path_e4taps:    .asciz "data/eng4_taps.f32"
path_ropec:     .asciz "data/rope_cos_full.f32"
path_ropes:     .asciz "data/rope_sin_full.f32"
path_tokens:    .asciz "data/trace_prompt_ids.f32"
path_o_logits:  .asciz "data/eng_logits.f32"
path_o_xmean:   .asciz "data/eng_xmean.f32"
path_o_xfinal:  .asciz "data/eng_xfinal.f32"
path_o_gen:     .asciz "data/gen_ids.i32"
path_o_ek0:     .asciz "data/eng_ek0.f32"
path_o_ev0:     .asciz "data/eng_ev0.f32"
path_o_ind:     .asciz "data/eng_indices.i32"
path_o_fetch:   .asciz "data/eng_fetch0.f32"
path_o_sinit:   .asciz "data/eng_stream_init.f32"
path_o_l0u:     .asciz "data/eng_l0_u.f32"
path_o_l0bout:  .asciz "data/eng_l0_block_out.f32"
path_o_l0stream: .asciz "data/eng_l0_stream.f32"
path_o_nx:      .asciz "data/eng_nx.f32"
path_o_hpre:    .asciz "data/eng_hpre.f32"
path_o_streams: .asciz "data/eng_streams.f32"
path_cprobes:   .asciz "data/conf_probes.f32"
path_cgain:     .asciz "data/conf_gain.f32"
path_cquery:    .asciz "data/conf_query.f32"
path_crowb:     .asciz "data/conf_row_bias.f32"
path_cproj:     .asciz "data/conf_proj.f32"
path_cbias:     .asciz "data/conf_bias.f32"
path_o_conf:    .asciz "data/eng_conf.f32"
path_o_cscores: .asciz "data/eng_cscores.f32"
path_o_cr:      .asciz "data/eng_cr.f32"
path_o_ccells:  .asciz "data/eng_ccells.f32"
path_o_craw:    .asciz "data/eng_craw.f32"
path_o_cu:      .asciz "data/eng_cu.f32"
path_o_cout:    .asciz "data/eng_cout.f32"
path_o_declog:  .asciz "data/dec_logits.f32"
msg_dot:        .asciz ".\n"
msg_d:          .asciz "D\n"
msg_s:          .asciz "s\n"
msg_e:          .asciz "e\n"
msg_l:          .asciz "l\n"
path_progress:  .asciz "data/bare_progress.txt"
path_o_dsu:     .asciz "data/dec_u.f32"
path_o_dsstream: .asciz "data/dec_stream.f32"
path_o_dsattn:  .asciz "data/dec_attn.f32"
path_o_dsy:     .asciz "data/dec_y.f32"
path_o_dsqc:    .asciz "data/dec_qc.f32"
path_o_dskvc:   .asciz "data/dec_kvc.f32"
path_o_dskc:    .asciz "data/dec_kc.f32"
path_o_ds_vc:   .asciz "data/dec_vc.f32"
path_o_dsqh:    .asciz "data/dec_qh.f32"
path_o_dsoh:    .asciz "data/dec_oh.f32"
path_o_attn1:   .asciz "data/eng_attn1.f32"
path_o_xn1:     .asciz "data/eng_xn1.f32"
path_o_hada1:   .asciz "data/eng_hada1.f32"
path_o_skip1:   .asciz "data/eng_skip1.f32"
