// ============================================================================
// 06-arm-kernel-surgeon — M0 EL2 bootstrap
// Boots as a raw ARM64 Image at EL2 (qemu -M virt,virtualization=on -kernel),
// unpacks a guest bundle (stock arm64 Linux Image + initrd) from -initrd,
// patches the QEMU-generated DTB (memory window, initrd location), and
// ERETs into the unmodified guest at EL1. Stage-2 isolation arrives in M1;
// M0 runs with HCR_EL2.VM=0 (IPA == PA) and reserves the low 32 MiB of RAM
// for the surgeon by shrinking the guest's /memory node.
// ============================================================================

.equ PL011_BASE,        0x09000000
.equ UART_DR,           0x00
.equ UART_FR,           0x18
.equ UART_FR_TXFF,      (1 << 5)

.equ SURG_REGION_END,   0x42000000      // surgeon keeps [RAM base, 32 MiB)
.equ GUEST_DTB_PA,      0x42000000
.equ GUEST_KERNEL_PA,   0x42080000
.equ GUEST_INITRD_PA,   0x50000000

.equ BUNDLE_MAGIC,      0x4E55424752555341   // "ASURGBUN" little-endian

.equ FDT_MAGIC,         0xD00DFEED
.equ FDT_BEGIN_NODE,    1
.equ FDT_END_NODE,      2
.equ FDT_PROP,          3
.equ FDT_NOP,           4
.equ FDT_END,           9

.equ HCR_GUEST,         (1 << 31) | (1 << 56) | (1 << 15) | (1 << 17) | (1 << 16)
                                        // RW (EL1 A64, VM=0) | ATA (MTE) |
                                        // TID3 (bit 15) |
                                        // API+APK (Pointer Authentication)
.equ SPSR_EL1H_MASKED,  0x3C5           // DAIF masked, EL1h
.equ CNTHCTL_GUEST,     0xC03           // EL1P{C,T}EN + EL1V{C,T}EN

.section .head, "ax"
.balign 64
// ARM64 Linux Image header (so QEMU's -kernel loader accepts us)
_start_image:
    b       _start
    .word   0                           // code1 (unused)
    .xword  0x80000                     // text_offset
    .xword  0                           // image_size (filled by header tool; 0 ok for qemu)
    .xword  0                           // flags: LE, 4K pages
    .xword  0                           // res2
    .xword  0                           // res3
    .xword  0                           // res4
    .word   0x644D5241                  // magic "ARM\x64"
    .word   0                           // res5 (no EFI PE)

.section .text
.balign 16
.global _start
_start:
    mov     x19, x0                     // QEMU DTB pointer
    ldr     x9, =_stack_top
    mov     sp, x9

    adr     x0, msg_banner
    bl      puts

    // vectors early: any fault from here on prints instead of hanging
    adr     x9, el2_vectors
    msr     vbar_el2, x9
    isb

    // minimal EL2 MMU: L1 root (T0SZ=32), 1 GiB blocks
    //   [0] 0x00000000 Device-nGnRnE (PL011, GIC)
    //   [1] 0x40000000 Normal WB (RAM)
    ldr     x9, =l1_table
    movz    x10, #0x401                 // device block, AF
    str     x10, [x9]
    movz    x10, #0x705                 // normal block, AttrIndx=1, SH=inner, AF
    movk    x10, #0x4000, lsl #16       // PA 0x40000000
    str     x10, [x9, #8]
    movz    x10, #0x705
    movk    x10, #0x8000, lsl #16       // PA 0x80000000
    str     x10, [x9, #16]
    movz    x10, #0x705
    movk    x10, #0xC000, lsl #16       // PA 0xC0000000
    str     x10, [x9, #24]
    ldr     x9, =0x0000000000023520     // TCR: T0SZ=32, 4K, WB/inner SH, PS=40b
    msr     tcr_el2, x9
    ldr     x9, =0x000000000000FF00     // MAIR: attr0=device, attr1=WB
    msr     mair_el2, x9
    ldr     x9, =l1_table
    msr     ttbr0_el2, x9
    ldr     x9, =HCR_GUEST
    msr     hcr_el2, x9
    isb
    ldr     x9, =0x30C5183D             // SCTLR_EL2 RES1 | M | C | I
    msr     sctlr_el2, x9
    isb

    // ---- validate QEMU DTB ----
    cbz     x19, .Lfail_dtb
    ldr     w9, [x19]
    rev     w9, w9
    movz    x10, #(FDT_MAGIC & 0xFFFF)
    movk    x10, #(FDT_MAGIC >> 16), lsl #16
    cmp     w9, w10
    b.ne    .Lfail_dtb

    // ---- copy DTB into guest RAM, then walk the copy ----
    ldr     w9, [x19, #4]
    rev     w9, w9                      // totalsize
    mov     x20, x9                     // dtb size
    mov     x0, #GUEST_DTB_PA
    mov     x21, x0                     // dtb copy base
    mov     x1, x19
    mov     x2, x20
    bl      memcpy16

    // pass 1: collect bundle start/end from linux,initrd-start/end
    mov     x0, x21
    mov     x1, #1                      // pass 1: collect only
    bl      fdt_walk
    ldr     x9, =bundle_start
    ldr     x9, [x9]
    cbz     x9, .Lfail_bundle
    // pass 2: patch memory node + initrd props in the copy
    mov     x0, x21
    mov     x1, #0
    bl      fdt_walk

    // ---- validate + unpack bundle ----
    ldr     x9, =bundle_start
    ldr     x22, [x9]                   // bundle PA
    ldr     x9, [x22]
    movz    x10, #(BUNDLE_MAGIC & 0xFFFF)
    movk    x10, #((BUNDLE_MAGIC >> 16) & 0xFFFF), lsl #16
    movk    x10, #((BUNDLE_MAGIC >> 32) & 0xFFFF), lsl #32
    movk    x10, #(BUNDLE_MAGIC >> 48), lsl #48
    cmp     x9, x10
    b.ne    .Lfail_bundle

    ldr     x23, [x22, #8]              // kernel off
    ldr     x24, [x22, #16]             // kernel size
    ldr     x25, [x22, #24]             // initrd off
    ldr     x26, [x22, #32]             // initrd size

    adr     x0, msg_kernel
    bl      puts
    mov     x0, x24
    bl      puthex
    bl      newline

    mov     x0, #GUEST_KERNEL_PA
    add     x1, x22, x23
    mov     x2, x24
    bl      memcpy16

    adr     x0, msg_initrd
    bl      puts
    mov     x0, x26
    bl      puthex
    bl      newline

    mov     x0, #GUEST_INITRD_PA
    add     x1, x22, x25
    mov     x2, x26
    bl      memcpy16

    // ---- barriers: make everything visible to the guest ----
    dsb     sy
    ic      ialluis
    dsb     sy
    isb

    // ---- EL2 control state for the guest ----
    ldr     x9, =HCR_GUEST
    msr     hcr_el2, x9                 // VM=0: stage-2 off (M0)
    msr     cptr_el2, xzr               // no FP/SIMD traps
    msr     hstr_el2, xzr
    msr     mdcr_el2, xzr               // no PMU/debug traps (reset is UNKNOWN)
    // FEAT_FGT / FEAT_HCRX trap registers are also UNKNOWN at reset.
    // HCRX_EL2.MSCEN (bit 11) must be SET or FEAT_MOPS (setp/setm/sete)
    // is UNDEFINED at EL0/EL1 (QEMU CheckMOPSEnabled).
    msr     hfgitr_el2, xzr
    msr     hfgwtr_el2, xzr
    msr     hfgrtr_el2, xzr
    movz    x9, #0x800                  // HCRX_EL2.MSCEN
    msr     hcrx_el2, x9
    movz    x9, #CNTHCTL_GUEST
    msr     cnthctl_el2, x9             // guest may use arch timer
    msr     cntvoff_el2, xzr
    adr     x9, el2_vectors
    msr     vbar_el2, x9

    // ---- guest vCPU entry state ----
    mov     x0, #GUEST_DTB_PA
    mov     x9, #GUEST_KERNEL_PA
    msr     elr_el2, x9
    movz    x9, #SPSR_EL1H_MASKED
    msr     spsr_el2, x9
    mov     x1, xzr
    mov     x2, xzr
    mov     x3, xzr

    adr     x0, msg_enter
    bl      puts

    mov     x0, #GUEST_DTB_PA
    eret

.Lfail_dtb:
    adr     x0, msg_fail_dtb
    bl      puts
    b       halt
.Lfail_bundle:
    adr     x0, msg_fail_bundle
    bl      puts
    b       halt

// ============================================================================
// fdt_walk(x0 = dtb, x1 = collect_only)
// Walks the FDT; collects linux,initrd-start/end into globals (pass 1) or
// patches /memory reg + /chosen initrd props in place (pass 2).
// ============================================================================
fdt_walk:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    mov     x19, x0                     // dtb
    mov     x27, x1                     // collect_only
    ldr     w9, [x19, #8]               // off_dt_struct
    rev     w9, w9
    add     x20, x19, x9                // p
    ldr     w9, [x19, #12]              // off_dt_strings
    rev     w9, w9
    add     x24, x19, x9                // strings
    mov     x22, xzr                    // depth
    mov     x23, xzr                    // flags: bit0 in_chosen, bit1 in_memory
.Lw_loop:
    ldr     w9, [x20], #4
    rev     w9, w9
    cmp     w9, #FDT_BEGIN_NODE
    b.eq    .Lw_begin
    cmp     w9, #FDT_END_NODE
    b.eq    .Lw_endnode
    cmp     w9, #FDT_PROP
    b.eq    .Lw_prop
    cmp     w9, #FDT_NOP
    b.eq    .Lw_loop
    b       .Lw_done                    // FDT_END
.Lw_begin:
    mov     x25, x20                    // node name
    cmp     x22, #1                     // children of root only
    b.ne    .Lw_deep
    mov     x0, x25
    adr     x1, s_chosen
    bl      streq
    cbz     w0, .Lw_chk_mem
    orr     x23, x23, #1
    b       .Lw_deep
.Lw_chk_mem:
    mov     x0, x25
    adr     x1, s_memory
    bl      strprefix
    cbz     w0, .Lw_deep
    orr     x23, x23, #2
.Lw_deep:    // skip name (NUL-terminated, 4-aligned)
    mov     x9, x25
.Lw_skipname:
    ldrb    w10, [x9], #1
    cbnz    w10, .Lw_skipname
    add     x20, x9, #3
    and     x20, x20, #-4
    add     x22, x22, #1
    b       .Lw_loop
.Lw_endnode:
    sub     x22, x22, #1
    cmp     x22, #1
    b.ne    .Lw_loop
    mov     x23, xzr                    // left a depth-1 node
    b       .Lw_loop
.Lw_prop:
    ldr     w9, [x20], #4               // len
    rev     w9, w9
    mov     x26, x9                     // len
    ldr     w9, [x20], #4               // nameoff
    rev     w9, w9
    add     x21, x24, x9                // prop name (x21: survives streq)
    mov     x25, x20                    // value ptr
    add     x20, x20, x26
    add     x20, x20, #3
    and     x20, x20, #-4
    // dispatch
    tbz     x23, #0, .Lw_chk_memreg
    // in /chosen
    mov     x0, x21
    adr     x1, s_initrd_start
    bl      streq
    cbz     w0, .Lw_chk_istart_val
    cbnz    x27, .Lw_collect_start
    mov     x10, #GUEST_INITRD_PA
    lsr     x12, x10, #32
    rev     w12, w12
    str     w12, [x25]                  // start_hi (BE)
    rev     w12, w10
    str     w12, [x25, #4]              // start_lo (BE)
    b       .Lw_loop
.Lw_collect_start:
    ldr     w10, [x25]
    rev     w10, w10
    ldr     w11, [x25, #4]
    rev     w11, w11
    lsl     x10, x10, #32
    orr     x10, x10, x11
    adr     x11, bundle_start
    str     x10, [x11]
    b       .Lw_loop
.Lw_chk_istart_val:
    mov     x0, x21
    adr     x1, s_initrd_end
    bl      streq
    cbz     w0, .Lw_loop
    cbnz    x27, .Lw_collect_end
    // write guest initrd end = GUEST_INITRD_PA + bundle initrd size
    ldr     x11, =bundle_start
    ldr     x11, [x11]
    mov     x10, #GUEST_INITRD_PA
    ldr     x12, [x11, #32]
    add     x10, x10, x12
    lsr     x12, x10, #32
    rev     w12, w12
    str     w12, [x25]                  // end_hi (BE)
    rev     w12, w10
    str     w12, [x25, #4]              // end_lo (BE)
    b       .Lw_loop
.Lw_collect_end:
    ldr     w10, [x25]
    rev     w10, w10
    ldr     w11, [x25, #4]
    rev     w11, w11
    lsl     x10, x10, #32
    orr     x10, x10, x11
    adr     x11, bundle_end
    str     x10, [x11]
    b       .Lw_loop
.Lw_chk_memreg:
    tbz     x23, #1, .Lw_loop
    cbnz    x27, .Lw_loop               // patch only in pass 2
    mov     x0, x21
    adr     x1, s_reg
    bl      streq
    cbz     w0, .Lw_loop
    // reg = <addr_hi addr_lo size_hi size_lo> (BE32 x4); shrink to guest window
    movz    w10, #0
    str     w10, [x25]                  // addr_hi = 0
    movz    w10, #(SURG_REGION_END & 0xFFFF)
    movk    w10, #(SURG_REGION_END >> 16), lsl #16
    rev     w10, w10
    str     w10, [x25, #4]              // addr_lo = 0x42000000
    ldr     w10, [x25, #12]             // size_lo (BE)
    rev     w10, w10
    mov     w11, #0x2000000             // 32 MiB
    sub     w10, w10, w11
    rev     w10, w10
    str     w10, [x25, #12]             // size_lo -= 32 MiB
    b       .Lw_loop
.Lw_done:
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ============================================================================
// EL2 exception vectors
// ============================================================================
.balign 2048
el2_vectors:
    b       trap_dump                   // 0x000 sync cur EL (SP0)
    .balign 0x80
    b       trap_dump                   // 0x080 irq cur
    .balign 0x80
    b       trap_dump                   // 0x100 fiq cur
    .balign 0x80
    b       trap_dump                   // 0x180 serror cur
    .balign 0x80
    b       trap_dump                   // 0x200 sync cur EL (SPx)
    .balign 0x80
    b       trap_dump                   // 0x280 irq cur
    .balign 0x80
    b       trap_dump                   // 0x300 fiq cur
    .balign 0x80
    b       trap_dump                   // 0x380 serror cur
    .balign 0x80
    b       guest_sync                  // 0x400 sync lower EL (AArch64)
    .balign 0x80
    b       trap_dump                   // 0x480 irq lower
    .balign 0x80
    b       trap_dump                   // 0x500 fiq lower
    .balign 0x80
    b       trap_dump                   // 0x580 serror lower
    .balign 0x80
    b       trap_dump                   // 0x600 sync lower (A32)
    .balign 0x80
    b       trap_dump
    .balign 0x80
    b       trap_dump
    .balign 0x80
    b       trap_dump
    .balign 0x80

// Guest synchronous exception: forward HVC/SMC (PSCI) to firmware, emulate
// trapped EL1 sysreg accesses QEMU TCG refuses to virtualize (PMU, ID regs),
// else dump. Guest x9-x14 are preserved across the handler.
guest_sync:
    stp     x9, x10, [sp, #-64]!
    stp     x11, x12, [sp, #16]
    stp     x13, x14, [sp, #32]
    stp     x30, x0, [sp, #48]
    mrs     x9, esr_el2
    lsr     x10, x9, #26                // EC
    cmp     x10, #0x16                  // HVC (AArch64)
    b.eq    .Lfwd
    cmp     x10, #0x17                  // SMC (AArch64)
    b.eq    .Lfwd
    cmp     x10, #0x18                  // trapped MSR/MRS
    b.eq    .Lsysreg
    cmp     x10, #0x09                  // trapped PAC instruction
    b.eq    .Lpac
    b       trap_dump
.Lfwd:
    smc     #0                          // QEMU provides PSCI; result in x0
    str     x0, [sp, #56]               // PSCI result survives the restore
    b       .Ldone

.Lpac:
    // QEMU TCG traps PAC ops despite HCR_EL2.API=1. Decode and emulate:
    //  - HINT PAC (paciasp/autiasp/...): skip, clear BTYPE (landing pad)
    //  - RETAA/RETAB: emulate RET x30 (no auth)
    //  - BRAA/BRAB[Z]/BLRAA/BLRAB[Z]: emulate BR/BLR to Xn (no auth),
    //    setting BTYPE so the target's landing pad is still checked
    //  - PACIA/AUTIA/PACIB/AUTIB (register): skip (balanced pairs cancel)
    mrs     x9, elr_el2
    mov     x0, x9
    bl      guest_va_to_pa
    cbz     x0, .Lskip                  // unreadable: best-effort skip
    ldr     w11, [x0]                   // trapped instruction
    ldr     w12, =0xFFFF0000
    and     w12, w11, w12
    ldr     w13, =0xD5030000
    cmp     w12, w13
    b.eq    .Lpac_hint                  // HINT space
    ldr     w12, =0xD65F0BFF
    cmp     w11, w12
    b.eq    .Lpac_ret
    ldr     w12, =0xD65F0FFF
    cmp     w11, w12
    b.eq    .Lpac_ret
    ldr     w12, =0xFFFFFC00
    and     w12, w11, w12
    ldr     w13, =0xD71F0800
    cmp     w12, w13
    b.eq    .Lpac_br                    // BRAA
    ldr     w13, =0xD71F0C00
    cmp     w12, w13
    b.eq    .Lpac_br                    // BRAB
    ldr     w13, =0xD61F0800
    cmp     w12, w13
    b.eq    .Lpac_br                    // BRAAZ
    ldr     w13, =0xD61F0C00
    cmp     w12, w13
    b.eq    .Lpac_br                    // BRABZ
    ldr     w13, =0xD73F0800
    cmp     w12, w13
    b.eq    .Lpac_blr                   // BLRAA
    ldr     w13, =0xD73F0C00
    cmp     w12, w13
    b.eq    .Lpac_blr                   // BLRAB
    ldr     w13, =0xD63F0800
    cmp     w12, w13
    b.eq    .Lpac_blr                   // BLRAAZ
    ldr     w13, =0xD63F0C00
    cmp     w12, w13
    b.eq    .Lpac_blr                   // BLRABZ
    b       .Lpac_hint                  // register PACIA/AUTIA etc.: skip

.Lpac_hint:
    // skip + clear BTYPE (trapped insn was the landing pad / consumes it)
    mrs     x9, spsr_el2
    ldr     x10, =0xFFFFFFFFFCFFFFFF
    and     x9, x9, x10
    msr     spsr_el2, x9
    b       .Lskip

.Lpac_ret:
    ldr     x9, [sp, #48]               // saved guest x30
    msr     elr_el2, x9
    mrs     x9, spsr_el2
    ldr     x10, =0xFFFFFFFFFCFFFFFF
    and     x9, x9, x10                 // RET: BTYPE := 0
    msr     spsr_el2, x9
    b       .Ldone                      // no +4: ELR is the return target

.Lpac_blr:
    mrs     x9, elr_el2
    add     x9, x9, #4
    str     x9, [sp, #48]               // guest x30 := pc+4
    movz    x14, #1                     // BTYPE := BLR
    b       .Lpac_brt
.Lpac_br:
    movz    x14, #2                     // BTYPE := BR
.Lpac_brt:
    ubfx    x12, x11, #5, #5            // Rn (branch target register)
    adr     x10, .Lrd_table
    add     x10, x10, x12, lsl #2
    br      x10                         // -> x13 = X(Rn)
.Lrd_done:
    cbz     x14, .Lsctlr_val            // value read (SCTLR path)
    msr     elr_el2, x13                // branch to target (no auth)
    mrs     x9, spsr_el2
    ldr     x10, =0xFFFFFFFFFCFFFFFF
    and     x9, x9, x10
    orr     x9, x9, x14, lsl #24        // faithful BTYPE for target check
    msr     spsr_el2, x9
    b       .Ldone

.balign 4
.Lrd_table:
    b .Lrd0
    b .Lrd1
    b .Lrd2
    b .Lrd3
    b .Lrd4
    b .Lrd5
    b .Lrd6
    b .Lrd7
    b .Lrd8
    b .Lrd9
    b .Lrd10
    b .Lrd11
    b .Lrd12
    b .Lrd13
    b .Lrd14
    b .Lrd15
    b .Lrd16
    b .Lrd17
    b .Lrd18
    b .Lrd19
    b .Lrd20
    b .Lrd21
    b .Lrd22
    b .Lrd23
    b .Lrd24
    b .Lrd25
    b .Lrd26
    b .Lrd27
    b .Lrd28
    b .Lrd29
    b .Lrd30
    b .Lrd_done_xzr
.Lrd0:  mov x13, x0
        b .Lrd_done
.Lrd1:  mov x13, x1
        b .Lrd_done
.Lrd2:  mov x13, x2
        b .Lrd_done
.Lrd3:  mov x13, x3
        b .Lrd_done
.Lrd4:  mov x13, x4
        b .Lrd_done
.Lrd5:  mov x13, x5
        b .Lrd_done
.Lrd6:  mov x13, x6
        b .Lrd_done
.Lrd7:  mov x13, x7
        b .Lrd_done
.Lrd8:  mov x13, x8
        b .Lrd_done
.Lrd9:  ldr x13, [sp, #0]
        b .Lrd_done
.Lrd10: ldr x13, [sp, #8]
        b .Lrd_done
.Lrd11: ldr x13, [sp, #16]
        b .Lrd_done
.Lrd12: ldr x13, [sp, #24]
        b .Lrd_done
.Lrd13: ldr x13, [sp, #32]
        b .Lrd_done
.Lrd14: ldr x13, [sp, #40]
        b .Lrd_done
.Lrd15: mov x13, x15
        b .Lrd_done
.Lrd16: mov x13, x16
        b .Lrd_done
.Lrd17: mov x13, x17
        b .Lrd_done
.Lrd18: mov x13, x18
        b .Lrd_done
.Lrd19: mov x13, x19
        b .Lrd_done
.Lrd20: mov x13, x20
        b .Lrd_done
.Lrd21: mov x13, x21
        b .Lrd_done
.Lrd22: mov x13, x22
        b .Lrd_done
.Lrd23: mov x13, x23
        b .Lrd_done
.Lrd24: mov x13, x24
        b .Lrd_done
.Lrd25: mov x13, x25
        b .Lrd_done
.Lrd26: mov x13, x26
        b .Lrd_done
.Lrd27: mov x13, x27
        b .Lrd_done
.Lrd28: mov x13, x28
        b .Lrd_done
.Lrd29: mov x13, x29
        b .Lrd_done
.Lrd30: ldr x13, [sp, #48]
        b .Lrd_done
.Lrd_done_xzr:
    mov x13, xzr
    b .Lrd_done

.Lsysreg:
    mrs     x9, elr_el2
    mov     x12, #0x80000000
    cmp     x9, x12
    b.hs    .Lva_read
    ldr     w11, [x9]                   // faulting instruction (phys, identity)
    b       .Ldecode
.Lva_read:
    mov     x14, x9                     // keep VA (x9 is walk scratch)
    mov     x0, x9
    bl      guest_va_to_pa              // translate guest VA via its own tables
    cbnz    x0, .Lva_ok
    stp     x9, x10, [sp, #-16]!
    ldr     x0, =msg_walkfail
    bl      puts
    mov     x0, x14
    bl      puthex
    bl      walk_debug
    ldp     x9, x10, [sp], #16
    b       .Lskip
.Lva_ok:
    ldr     w11, [x0]
.Ldecode:
    lsr     w12, w11, #22
    cmp     w12, #0x354                 // MSR/MRS (register) major opcode
    b.ne    trap_dump
    tbnz    w11, #21, .Lmrs             // MRS (read)
    // MSR SCTLR_EL1: emulate at EL2 with BT0/BT1 (BTI) stripped — QEMU's
    // BTI tracking conflicts with our PAC-skip ERETs, so keep BTI off.
    and     w14, w11, #0xFFFFFFE0
    ldr     w9, =0xD5181000             // MSR SCTLR_EL1, x0
    cmp     w14, w9
    b.ne    .Lskip                      // other MSR writes: ignorable
    and     x12, x11, #31               // source Rt
    mov     x14, xzr                    // x14=0: value read (no branch)
    adr     x10, .Lrd_table
    add     x10, x10, x12, lsl #2
    br      x10                         // -> x13 = source value
.Lsctlr_val:
    ldr     x9, =0xFFFFFFE7FFFFFFFF   // clear BT1(36), BT0(35)
    and     x13, x13, x9
    adr     x10, emu_scratch
    ldr     w9, =0xD5181000
    add     w9, w9, #0xD                // MSR SCTLR_EL1, x13
    str     w9, [x10]
    ldr     w9, =0xD65F03C0             // ret
    str     w9, [x10, #4]
    dsb     ish
    ic      ivau, x10
    dsb     ish
    isb
    blr     x10                         // msr sctlr_el1, x13 ; ret
    b       .Lskip
.Lskip:
    mrs     x9, elr_el2
    add     x9, x9, #4
    msr     elr_el2, x9
    b       .Ldone
.Ldone:
    ldp     x30, x0, [sp, #48]
    ldp     x13, x14, [sp, #32]
    ldp     x11, x12, [sp, #16]
    ldp     x9, x10, [sp], #64
    eret
.Lmrs:
    // ID_AA64PFR1_EL1: hide PAC (APA/API/GPA/GPI) and BTI from the guest so
    // it never enables them — avoids the whole PAC/BTI trap surface.
    and     w14, w11, #0xFFFFFFE0
    ldr     w9, =0xD5380420             // MRS x0, ID_AA64PFR1_EL1
    cmp     w14, w9
    b.eq    .Lmrs_pfr1
    ldr     w9, =0xD5380640             // MRS x0, ID_AA64ISAR2_EL1
    cmp     w14, w9
    b.eq    .Lmrs_isar2
    b       .Lmrs_real
.Lmrs_pfr1:
    mrs     x13, id_aa64pfr1_el1
    ldr     x9, =0xFFFFFFF0000FFFF0     // keep all but BTI/APA/API/GPA/GPI
    and     x13, x13, x9
    b       .Lrt_write
.Lmrs_isar2:
    mrs     x13, id_aa64isar2_el1
    ldr     x9, =0xFFFFFFFFFFF0FFFF     // clear MOPS[19:16]
    and     x13, x13, x9
    b       .Lrt_write
.Lmrs_real:
    // Execute the guest's MRS for real at EL2 (identical encoding; EL1/EL0
    // registers read the same from EL2). Rewrite Rt -> x13, run it from a
    // scratch pad, then write x13 back to the guest's Rt.
    and     w14, w11, #0xFFFFFFE0
    add     w14, w14, #0xD              // Rt := x13 (field was masked to 0)
    adr     x10, emu_scratch
    str     w14, [x10]
    ldr     w9, =0xD65F03C0             // ret
    str     w9, [x10, #4]
    dsb     ish
    ic     ivau, x10
    dsb     ish
    isb
    blr     x10                         // mrs x13, <sysreg> ; ret
    b       .Lrt_write
.Lrt_write:
    and     x12, x11, #31               // Rt
    adr     x10, .Lrt_table
    add     x10, x10, x12, lsl #2
    br      x10
.balign 4
.Lrt_table:
    b .Lrt0
    b .Lrt1
    b .Lrt2
    b .Lrt3
    b .Lrt4
    b .Lrt5
    b .Lrt6
    b .Lrt7
    b .Lrt8
    b .Lrt9
    b .Lrt10
    b .Lrt11
    b .Lrt12
    b .Lrt13
    b .Lrt14
    b .Lrt15
    b .Lrt16
    b .Lrt17
    b .Lrt18
    b .Lrt19
    b .Lrt20
    b .Lrt21
    b .Lrt22
    b .Lrt23
    b .Lrt24
    b .Lrt25
    b .Lrt26
    b .Lrt27
    b .Lrt28
    b .Lrt29
    b .Lrt30
    b .Lrt_done                         // Rt=31 (xzr): discard
.Lrt0:  str x13, [sp, #56]              // saved x0 slot
        b .Lrt_done
.Lrt1:  mov x1, x13
        b .Lrt_done
.Lrt2:  mov x2, x13
        b .Lrt_done
.Lrt3:  mov x3, x13
        b .Lrt_done
.Lrt4:  mov x4, x13
        b .Lrt_done
.Lrt5:  mov x5, x13
        b .Lrt_done
.Lrt6:  mov x6, x13
        b .Lrt_done
.Lrt7:  mov x7, x13
        b .Lrt_done
.Lrt8:  mov x8, x13
        b .Lrt_done
.Lrt9:  str x13, [sp, #0]               // saved x9 slot
        b .Lrt_done
.Lrt10: str x13, [sp, #8]               // saved x10 slot
        b .Lrt_done
.Lrt11: str x13, [sp, #16]              // saved x11 slot
        b .Lrt_done
.Lrt12: str x13, [sp, #24]              // saved x12 slot
        b .Lrt_done
.Lrt13: str x13, [sp, #32]              // saved x13 slot
        b .Lrt_done
.Lrt14: str x13, [sp, #40]              // saved x14 slot
        b .Lrt_done
.Lrt15: mov x15, x13
        b .Lrt_done
.Lrt16: mov x16, x13
        b .Lrt_done
.Lrt17: mov x17, x13
        b .Lrt_done
.Lrt18: mov x18, x13
        b .Lrt_done
.Lrt19: mov x19, x13
        b .Lrt_done
.Lrt20: mov x20, x13
        b .Lrt_done
.Lrt21: mov x21, x13
        b .Lrt_done
.Lrt22: mov x22, x13
        b .Lrt_done
.Lrt23: mov x23, x13
        b .Lrt_done
.Lrt24: mov x24, x13
        b .Lrt_done
.Lrt25: mov x25, x13
        b .Lrt_done
.Lrt26: mov x26, x13
        b .Lrt_done
.Lrt27: mov x27, x13
        b .Lrt_done
.Lrt28: mov x28, x13
        b .Lrt_done
.Lrt29: mov x29, x13
        b .Lrt_done
.Lrt30: str x13, [sp, #48]              // saved x30 slot
.Lrt_done:
    mrs     x9, elr_el2
    add     x9, x9, #4
    msr     elr_el2, x9
    b       .Ldone

trap_dump:
    stp     x0, x1, [sp, #-32]!
    stp     x2, x30, [sp, #16]
    adr     x0, msg_trap
    bl      puts
    mrs     x0, esr_el2
    bl      puthex
    adr     x0, msg_elr
    bl      puts
    mrs     x0, elr_el2
    bl      puthex
    adr     x0, msg_far
    bl      puts
    mrs     x0, far_el2
    bl      puthex
    adr     x0, msg_spsr
    bl      puts
    mrs     x0, spsr_el2
    bl      puthex
    adr     x0, msg_insn
    bl      puts
    mrs     x0, elr_el2
    mov     x12, #0x80000000
    cmp     x0, x12
    b.lo    .Ltd_phys
    bl      guest_va_to_pa              // x0 = VA -> x0 = PA or 0
    cbz     x0, .Ltd_skip
.Ltd_phys:
    ldr     w0, [x0]                    // instruction word at trap PC
    bl      puthex
.Ltd_skip:
    bl      newline
    b       halt

// guest_va_to_pa(x0 = guest VA) -> x0 = PA, or 0 on walk failure.
// Assumes 4 KiB pages, 48-bit VA, 4-level tables (Debian arm64 defconfig).
guest_va_to_pa:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0                     // VA
    tbnz    x19, #63, .Lgv_t1
    mrs     x20, ttbr0_el1
    b       .Lgv_start
.Lgv_t1:
    mrs     x20, ttbr1_el1
.Lgv_start:
    ldr     x21, =0x0000FFFFFFFFF000
    and     x20, x20, x21               // table base
    // LPA2: with T0SZ/T1SZ < 16 the walk starts at level -1 (VA[51:48])
    mrs     x10, tcr_el1
    tbnz    x19, #63, .Lgv_t1sz
    and     x10, x10, #0x3F             // T0SZ
    b       .Lgv_szchk
.Lgv_t1sz:
    lsr     x10, x10, #16
    and     x10, x10, #0x3F             // T1SZ
.Lgv_szchk:
    cmp     x10, #16
    b.hs    .Lgv_l0                     // normal 48-bit 4-level walk
    lsr     x11, x19, #48
    and     x11, x11, #0xF
    ldr     x12, [x20, x11, lsl #3]     // level -1 descriptor
    and     x10, x12, #3
    cmp     x10, #3
    b.ne    .Lgv_fail
    ldr     x21, =0x0000FFFFFFFFF000
    and     x20, x12, x21
.Lgv_l0:
    mov     x9, #0                      // level
.Lgv_lvl:
    // index = (VA >> (39 - 9*level)) & 0x1FF
    mov     x10, #9
    mul     x10, x10, x9
    mov     x11, #39
    sub     x10, x11, x10
    lsr     x11, x19, x10
    and     x11, x11, #0x1FF
    ldr     x12, [x20, x11, lsl #3]     // descriptor
    and     x10, x12, #3
    cmp     x10, #3
    b.eq    .Lgv_table
    cmp     x10, #1
    b.eq    .Lgv_block
.Lgv_fail:
    mov     x0, xzr                     // invalid descriptor
    b       .Lgv_ret
.Lgv_table:
    cmp     x9, #3
    b.eq    .Lgv_page                   // at L3, 0b11 = 4K page
    ldr     x21, =0x0000FFFFFFFFF000
    and     x20, x12, x21
    add     x9, x9, #1
    b       .Lgv_lvl
.Lgv_block:
    cmp     x9, #3
    b.eq    .Lgv_page
    cmp     x9, #2
    b.eq    .Lgv_2m
    cmp     x9, #1
    b.eq    .Lgv_1g
    mov     x0, xzr
    b       .Lgv_ret
.Lgv_page:
    ldr     x21, =0x0000FFFFFFFFF000
    and     x0, x12, x21
    and     x21, x19, #0xFFF
    orr     x0, x0, x21
    b       .Lgv_ret
.Lgv_2m:
    ldr     x21, =0x0000FFFFFFFE00000
    and     x0, x12, x21
    ldr     x21, =0x1FFFFF
    and     x21, x19, x21
    orr     x0, x0, x21
    b       .Lgv_ret
.Lgv_1g:
    ldr     x21, =0x0000FFFFC0000000
    and     x0, x12, x21
    ldr     x21, =0x3FFFFFFF
    and     x21, x19, x21
    orr     x0, x0, x21
.Lgv_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ============================================================================
// Utilities
// ============================================================================

// memcpy16(x0=dst, x1=src, x2=len) — copies ceil(len/16)*16 bytes
memcpy16:
    add     x2, x2, #15
    and     x2, x2, #-16
    cbz     x2, .Lmc_done
.Lmc:
    ldr     q0, [x1], #16
    str     q0, [x0], #16
    subs    x2, x2, #16
    b.ne    .Lmc
.Lmc_done:
    ret

// streq(x0=a, x1=b) -> w0 1/0 (NUL-terminated)
streq:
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

// strprefix(x0=s, x1=prefix) -> w0 1/0 (s starts with prefix)
strprefix:
.Lsp:
    ldrb    w10, [x1], #1
    cbz     w10, .Lsp_yes
    ldrb    w9, [x0], #1
    cmp     w9, w10
    b.eq    .Lsp
    mov     w0, #0
    ret
.Lsp_yes:
    mov     w0, #1
    ret

// puts(x0 = NUL-terminated string)
puts:
    stp     x19, x30, [sp, #-16]!
    mov     x19, x0
.Lpu:
    ldrb    w0, [x19], #1
    cbz     w0, .Lpu_done
    bl      putc
    b       .Lpu
.Lpu_done:
    ldp     x19, x30, [sp], #16
    ret

newline:
    mov     w0, #'\n'
    b       putc

// putc(w0)
putc:
    ldr     x9, =PL011_BASE
.Lpc_wait:
    ldr     w10, [x9, #UART_FR]
    tbnz    w10, #5, .Lpc_wait          // TXFF
    str     w0, [x9, #UART_DR]
    ret

// puthex(x0 = 64-bit value) — prints 16 hex digits
puthex:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0
    mov     x20, #16
.Lph:
    lsr     x9, x19, #60
    cmp     x9, #10
    add     x9, x9, #'0'
    b.lo    .Lph_dig
    add     x9, x9, #('a' - '0' - 10)
.Lph_dig:
    mov     w0, w9
    bl      putc
    lsl     x19, x19, #4
    subs    x20, x20, #1
    b.ne    .Lph
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

halt:
    wfi
    b       halt

// ============================================================================
.section .rodata
msg_banner:      .asciz "ARM-SURGEON M0: EL2 alive, unpacking guest\n"
msg_kernel:      .asciz "ARM-SURGEON: guest kernel bytes = "
msg_initrd:      .asciz "ARM-SURGEON: guest initrd bytes = "
msg_enter:       .asciz "ARM-SURGEON: ERET -> guest EL1\n"
msg_fail_dtb:    .asciz "ARM-SURGEON: FATAL no valid DTB in x0\n"
msg_fail_bundle: .asciz "ARM-SURGEON: FATAL bad guest bundle\n"
msg_dbg_bs:      .asciz "ARM-SURGEON: dbg bundle_start="
msg_dbg_copy:    .asciz "ARM-SURGEON: dbg dtb copied\n"
msg_dbg_walk:    .asciz "ARM-SURGEON: dbg walk done\n"
msg_dbg_istart:  .asciz "ARM-SURGEON: dbg patched initrd-start lo="
msg_walkfail:    .asciz "ARM-SURGEON: WALKFAIL va="
msg_tcr:         .asciz " tcr1="
msg_ttbr1:       .asciz " ttbr1="
msg_pfr1:        .asciz "ARM-SURGEON: PFR1 sanitized\n"
msg_m1:          .asciz " m1="
msg_l0:          .asciz " l0="
msg_trap:        .asciz "ARM-SURGEON: TRAP esr="
msg_elr:         .asciz " elr="
msg_far:         .asciz " far="
msg_spsr:        .asciz " spsr="
msg_insn:        .asciz " insn@"
s_chosen:        .asciz "chosen"
s_memory:        .asciz "memory@"
s_initrd_start:  .asciz "linux,initrd-start"
s_initrd_end:    .asciz "linux,initrd-end"
s_reg:           .asciz "reg"

.section .bss
.balign 8
bundle_start:    .skip 8
bundle_end:      .skip 8
emu_scratch:     .skip 16
.balign 4096
l1_table:        .skip 4096
.balign 16
_stack_bottom:   .skip 65536
_stack_top:

.section .text
// walk_debug: print LPA2 level -1 and L0 descriptors for VA in x14
walk_debug:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mrs     x19, ttbr1_el1
    ldr     x21, =0x0000FFFFFFFFF000
    and     x19, x19, x21
    lsr     x9, x14, #48
    and     x9, x9, #0xF
    ldr     x20, [x19, x9, lsl #3]      // level -1 desc
    ldr     x0, =msg_m1
    bl      puts
    mov     x0, x20
    bl      puthex
    and     x19, x20, x21
    lsr     x9, x14, #39
    and     x9, x9, #0x1FF
    ldr     x20, [x19, x9, lsl #3]      // L0 desc
    ldr     x0, =msg_l0
    bl      puts
    mov     x0, x20
    bl      puthex
    bl      newline
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret
