// ============================================================================
// boot.S — Bare-metal AArch64 kernel entry (QEMU virt -kernel, EL1/EL2)
//
// Boot flow:
//   1. EL2 -> EL1 drop (if needed), FP/SIMD enable, VBAR install
//   2. 1:1 identity MMU: 1GB Normal-WB blocks for RAM, Device for low 1GB
//   3. Stack setup, BSS clear
//   4. DTB parse: /chosen/linux,initrd-{start,end}, /chosen/bootargs,
//      /memory/reg (2 addr cells + 2 size cells, QEMU virt layout)
//   5. kernel_main(dtb)
// ============================================================================

.include "os_constants.inc"

.section .text.boot
.global _start

_start:
    // ARM64 kernel Image header (64 bytes)
    b       kernel_entry            // code0
    .word   0                       // code1
    .xword  0x80000                 // text_offset
    .xword  0                       // image_size (0 = unknown)
    .xword  0                       // flags (LE, 4KB pages)
    .xword  0                       // res2
    .xword  0                       // res3
    .xword  0                       // res4
    .word   0x644d5241              // magic "ARMd"
    .word   0                       // res5

kernel_entry:
    // ---------------------------------------------------------------
    // 1. Exception level: drop from EL2 to EL1 if necessary
    // ---------------------------------------------------------------
    mrs     x9, CurrentEL
    cmp     x9, #0x8                    // EL2 (0b10 << 2)
    b.ne    .Lel1
    movz    x9, #0x8000, lsl #16        // HCR_EL2.RW = 1 (EL1 is AArch64)
    msr     HCR_EL2, x9
    mov     x9, xzr                     // CPTR_EL2 = 0 (no FP/SIMD trap to EL2)
    msr     CPTR_EL2, x9
    mov     x9, #0x3C5                  // SPSR: EL1h, DAIF masked
    msr     SPSR_EL2, x9
    adr     x10, .Lel1
    msr     ELR_EL2, x10
    eret
.Lel1:
    // ---------------------------------------------------------------
    // 2. FP/SIMD enable (CPACR_EL1.FPEN = 0b11), VBAR, DAIF unmask later
    // ---------------------------------------------------------------
    mov     x9, #0x300000               // 3 << 20
    msr     CPACR_EL1, x9
    isb
    adr     x9, exception_vectors
    msr     VBAR_EL1, x9
    isb

    // Save DTB pointer (x0 at entry)
    mov     x19, x0

    // ---------------------------------------------------------------
    // 3. Stack + BSS clear (BEFORE MMU: l1_table lives in .bss!)
    // ---------------------------------------------------------------
    adr     x9, bsp_stack_top
    mov     sp, x9

    ldr     x9, =__bss_start
    ldr     x10, =__bss_end
    cbz     x9, .Lbss_done              // safety
.Lbss_loop:
    cmp     x9, x10
    b.hs    .Lbss_done
    str     xzr, [x9], #8
    b       .Lbss_loop
.Lbss_done:

    // ---------------------------------------------------------------
    // 4. Identity MMU: L1 table, 1GB blocks
    //    L1[0]: 0x00000000 Device-nGnRnE | L1[1..2]: Normal WB cacheable
    // ---------------------------------------------------------------
    adr     x9, l1_table
    // Block descriptor: valid|block=0x1, AttrIndx[4:2], AP[6:5]=00 (EL1 RW),
    // SH[9:8]=11, AF[10]=1 -> device(AttrIndx=0)=0x701, normal(AttrIndx=1)=0x705
    movz    x10, #0x0701
    str     x10, [x9]                   // L1[0]: device 1GB block at 0x0
    movz    x10, #0x0705
    movk    x10, #0x4000, lsl #16       // 0x40000000
    str     x10, [x9, #8]               // L1[1]: normal 1GB block at 0x40000000
    movz    x10, #0x0705
    movk    x10, #0x8000, lsl #16       // 0x80000000
    str     x10, [x9, #16]              // L1[2]: normal 1GB block at 0x80000000

    // MAIR_EL1: attr0 = 0x00 (Device-nGnRnE), attr1 = 0xFF (Normal WB)
    movz    x10, #0x00FF
    msr     MAIR_EL1, x10

    // TCR_EL1: T0SZ=25 (39-bit VA), 4KB granule, WB cacheable walks,
    //          inner shareable, 40-bit IPS
    // TCR value: T0SZ=25 | IRGN0=01<<8 | ORGN0=01<<10 | SH0=11<<12 | IPS=010<<16
    //          = 0x19 | 0x100 | 0x400 | 0x3000 | 0x20000 = 0x23519
    movz    x10, #0x3519
    movk    x10, #0x0002, lsl #16
    msr     TCR_EL1, x10

    // TTBR0_EL1 = l1_table
    adr     x10, l1_table
    msr     TTBR0_EL1, x10
    dsb     sy
    isb

    // SCTLR_EL1: RES1 bits | I | C | M
    movz    x10, #0x0800
    movk    x10, #0x30D0, lsl #16       // RES1 (0x30D00800)
    movz    x11, #0x1005                // I|C|M
    orr     x10, x10, x11
    msr     SCTLR_EL1, x10
    dsb     sy
    isb

    // ---------------------------------------------------------------
    // 5. DTB parse (x19 = dtb) -> initrd, bootargs, RAM size
    // ---------------------------------------------------------------
    mov     x0, x19
    bl      fdt_scan

    // ---------------------------------------------------------------
    // 6. kernel_main(dtb)
    // ---------------------------------------------------------------
    mov     x0, x19
    bl      kernel_main

    // Should never return
.Lhang:
    wfi
    b       .Lhang

// ----------------------------------------------------------------------------
// Exception vectors: print vector id and hang
// ----------------------------------------------------------------------------
.balign 0x800
exception_vectors:
    .space 0x80, 0
    b       .Lvec_sync
    .space 0x7C, 0
    b       .Lvec_sync
    .space 0x7C, 0
    b       .Lvec_sync
    .space 0x7C, 0
    b       .Lvec_sync
    .space 0x7C, 0
.Lvec_sync:
    // Print "EXC elr=<hex> far=<hex> esr=<hex>" via UART DR then hang
    movz    x9, #0x0000
    movk    x9, #0x0900, lsl #16        // UART0 base 0x09000000
    mov     w10, #'E'
    str     w10, [x9]
    mov     w10, #'X'
    str     w10, [x9]
    mov     w10, #'C'
    str     w10, [x9]
    mov     w10, #' '
    str     w10, [x9]
    mrs     x19, ELR_EL1
    mov     x0, x19
    bl      dbg_hex64
    mrs     x19, FAR_EL1
    mov     x0, x19
    bl      dbg_hex64
    mrs     x19, ESR_EL1
    mov     x0, x19
    bl      dbg_hex64
1:  wfi
    b       1b

// dbg_hex64(x0): print 16 hex digits + CRLF via UART (polling, for crash dumps)
dbg_hex64:
    stp     x19, x20, [sp, #-16]!
    mov     x19, x0
    mov     x20, #60                    // shift
.Ldh_lp:
    lsr     x9, x19, x20
    and     x9, x9, #0xF
    cmp     x9, #10
    b.lo    .Ldh_digit
    add     w9, w9, #'a' - 10
    b       .Ldh_put
.Ldh_digit:
    add     w9, w9, #'0'
.Ldh_put:
    movz    x10, #0x0000
    movk    x10, #0x0900, lsl #16
    str     w9, [x10, #UART_DR]
    subs    x20, x20, #4
    b.ge    .Ldh_lp
    movz    x10, #0x0000
    movk    x10, #0x0900, lsl #16
    mov     w9, #13
    str     w9, [x10, #UART_DR]
    mov     w9, #10
    str     w9, [x10, #UART_DR]
    ldp     x19, x20, [sp], #16
    ret

// ----------------------------------------------------------------------------
// fdt_scan(x0 = dtb physical addr)
// Finds /chosen/linux,initrd-start, /chosen/linux,initrd-end,
// /chosen/bootargs, /memory/reg. Assumes 2 addr cells + 2 size cells.
// Exports: g_initrd_start, g_initrd_end, g_ram_end, cmdline_buf
// ----------------------------------------------------------------------------
fdt_scan:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]

    mov     x19, x0                     // dtb
    ldr     w9, [x19]
    rev     w9, w9
    movz    w10, #0xFEED
    movk    w10, #0xD00D, lsl #16
    cmp     w9, w10
    b.ne    .Lfdt_done                  // not a DTB -> leave defaults

    ldr     w20, [x19, #8]              // off_dt_struct
    rev     w20, w20
    add     x20, x19, x20
    ldr     w21, [x19, #12]             // off_dt_strings
    rev     w21, w21
    add     x21, x19, x21

    mov     x22, xzr                    // depth
    mov     x23, xzr                    // in_chosen
    mov     x24, xzr                    // in_memory
.Lfdt_loop:
    ldr     w9, [x20]
    rev     w9, w9
    add     x20, x20, #4
    cmp     w9, #1                      // FDT_BEGIN_NODE
    b.eq    .Lfdt_begin
    cmp     w9, #2                      // FDT_END_NODE
    b.eq    .Lfdt_end
    cmp     w9, #3                      // FDT_PROP
    b.eq    .Lfdt_prop
    cmp     w9, #4                      // FDT_NOP
    b.eq    .Lfdt_loop
    b       .Lfdt_done                  // FDT_END or garbage

.Lfdt_begin:
    // node name at x20 (nul-terminated, 4-aligned)
    mov     x25, x20
    // strlen
    mov     x9, x25
.Lfdt_nl:
    ldrb    w10, [x9], #1
    cbnz    w10, .Lfdt_nl
    sub     x9, x9, x25                 // len+1
    add     x9, x9, #3
    and     x9, x9, #-4
    add     x20, x20, x9                // advance past name
    // root children (depth == 1): check name
    cmp     x22, #1
    b.ne    .Lfdt_begin_deep
    // "chosen"?
    mov     x0, x25
    adr     x1, fdt_s_chosen
    bl      fdt_streq
    cbz     w0, .Lfdt_chk_mem
    mov     x23, #1
    b       .Lfdt_begin_deep
.Lfdt_chk_mem:
    // startswith "memory@" ?
    mov     x0, x25
    adr     x1, fdt_s_memory
    bl      fdt_streq_prefix
    cbz     w0, .Lfdt_begin_deep
    mov     x24, #1
.Lfdt_begin_deep:
    add     x22, x22, #1
    b       .Lfdt_loop

.Lfdt_end:
    sub     x22, x22, #1
    cmp     x22, #2
    b.hs    .Lfdt_loop                  // still inside a root child
    mov     x23, xzr                    // left a root child -> clear flags
    mov     x24, xzr
    b       .Lfdt_loop

.Lfdt_prop:
    ldr     w9, [x20]                   // len (BE)
    rev     w9, w9
    ldr     w10, [x20, #4]              // nameoff (BE)
    rev     w10, w10
    add     x11, x21, x10               // name ptr
    add     x12, x20, #8                // value ptr
    // advance cursor: 8 + align4(len)
    add     w13, w9, #3
    and     w13, w13, #-4
    add     x13, x13, #8
    add     x14, x20, x13               // next token (save)
    mov     x20, x14

    cbz     x23, .Lfdt_prop_mem
    // in /chosen: linux,initrd-start / linux,initrd-end / bootargs
    mov     x0, x11
    adr     x1, fdt_s_istart
    bl      fdt_streq
    cbz     w0, .Lfdt_p_iend
    bl      fdt_read_u64
    adr     x9, g_initrd_start
    str     x0, [x9]
    b       .Lfdt_loop
.Lfdt_p_iend:
    mov     x0, x11
    adr     x1, fdt_s_iend
    bl      fdt_streq
    cbz     w0, .Lfdt_p_boot
    bl      fdt_read_u64
    adr     x9, g_initrd_end
    str     x0, [x9]
    b       .Lfdt_loop
.Lfdt_p_boot:
    mov     x0, x11
    adr     x1, fdt_s_bootargs
    bl      fdt_streq
    cbz     w0, .Lfdt_loop
    // copy string (x12 = value, w9 = len) into cmdline_buf (max 1023)
    adr     x10, cmdline_buf
    mov     x13, xzr
.Lfdt_cp:
    cmp     x13, x9
    b.hs    .Lfdt_cp_done
    cmp     x13, #1023
    b.hs    .Lfdt_cp_done
    ldrb    w11, [x12, x13]
    strb    w11, [x10, x13]
    add     x13, x13, #1
    b       .Lfdt_cp
.Lfdt_cp_done:
    strb    wzr, [x10, x13]
    b       .Lfdt_loop

.Lfdt_prop_mem:
    cbz     x24, .Lfdt_loop
    mov     x0, x11
    adr     x1, fdt_s_reg
    bl      fdt_streq
    cbz     w0, .Lfdt_loop
    // reg = <base(u64 BE), size(u64 BE)> (2+2 cells, 4-aligned: use 32-bit loads)
    ldr     w9, [x12]                   // base high
    rev     w9, w9
    ldr     w10, [x12, #4]              // base low
    rev     w10, w10
    orr     x9, x10, x9, lsl #32        // base
    ldr     w10, [x12, #8]              // size high
    rev     w10, w10
    ldr     w11, [x12, #12]             // size low
    rev     w11, w11
    orr     x10, x11, x10, lsl #32      // size
    add     x9, x9, x10                 // ram_end = base + size
    adr     x10, g_ram_end
    str     x9, [x10]
    b       .Lfdt_loop

.Lfdt_done:
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// fdt_read_u64: x12 = value ptr, w9 = len (4 or 8) -> x0 (host endian)
fdt_read_u64:
    cmp     w9, #8
    b.eq    .Lfr64_8
    ldr     w0, [x12]
    rev     w0, w0
    ret
.Lfr64_8:
    ldr     w2, [x12]                   // high 32 (BE, 4-aligned)
    rev     w2, w2
    ldr     w3, [x12, #4]               // low 32 (BE)
    rev     w3, w3
    orr     x0, x3, x2, lsl #32
    ret

// fdt_streq(x0, x1) -> w0 = 1 if equal
fdt_streq:
.Lfs_lp:
    ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    .Lfs_ne
    cbnz    w2, .Lfs_lp
    mov     w0, #1
    ret
.Lfs_ne:
    mov     w0, wzr
    ret

// fdt_streq_prefix(x0 = str, x1 = prefix) -> w0 = 1 if str starts with prefix
fdt_streq_prefix:
.Lfsp_lp:
    ldrb    w3, [x1], #1
    cbz     w3, .Lfsp_yes
    ldrb    w2, [x0], #1
    cmp     w2, w3
    b.eq    .Lfsp_lp
    mov     w0, wzr
    ret
.Lfsp_yes:
    mov     w0, #1
    ret

// ============================================================================
.section .rodata
fdt_s_chosen:   .asciz "chosen"
fdt_s_memory:   .asciz "memory@"
fdt_s_istart:   .asciz "linux,initrd-start"
fdt_s_iend:     .asciz "linux,initrd-end"
fdt_s_bootargs: .asciz "bootargs"
fdt_s_reg:      .asciz "reg"

// ============================================================================
.section .bss
.balign 16
.global g_initrd_start, g_initrd_end, g_ram_end, cmdline_buf

g_initrd_start: .skip 8
g_initrd_end:   .skip 8
g_ram_end:      .skip 8
cmdline_buf:    .skip CMDLINE_BUF_SIZE

.balign 4096
l1_table:       .skip 4096

.balign 16
bsp_stack:      .skip BSP_STACK_SIZE
bsp_stack_top:
