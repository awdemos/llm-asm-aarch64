// ============================================================================
// l3_harness.S — bare-metal arm64 L3 verifier harness (EL1, qemu -M virt).
//
// Boots as a raw ARM64 Image, turns the MMU on with ONLY the harness/RAM
// region mapped (so a NULL/wild pointer in a stub really takes a translation
// fault), then runs a patched stub and reports the result on the PL011:
//   L3 PASS   — the patched stub returned the expected sentinel
//   L3 FAIL   — it still faulted, or returned the wrong value
//   L3 NOPATCH— run with patch_word == 0xFFFFFFFF: expect the fault (used to
//               confirm the unpatched stub really does fault)
//
// The verifier writes a blob into the reserved `blob` area before booting:
//   [0]  stub_len   (bytes)
//   [8]  patch_off  (byte offset of the faulting word within the stub)
//   [16] patch_word (u32; 0xFFFFFFFF = leave unpatched)
//   [24] expect_out (u64 sentinel the patched stub must return)
//   [32] stub bytes (self-contained A64 function: sets up its own bad pointer,
//                    does the faulting op at patch_off, returns the sentinel)
// ============================================================================

.equ PL011_BASE, 0x09000000
.equ UART_DR,    0x00
.equ UART_FR,    0x18
.equ EXEC_BUF,   0x40400000          // mapped RAM scratch for the patched stub
.equ MAGIC_NOPATCH, 0xFFFFFFFF

.section .head, "ax"
.balign 64
_start_image:
    b       _start
    .word   0
    .xword  0x80000
    .xword  0
    .xword  0
    .xword  0
    .xword  0
    .xword  0
    .word   0x644D5241
    .word   0

.section .text
.balign 16
_start:
    ldr     x9, =_stack_top
    mov     sp, x9
    adr     x0, msg_boot
    bl      puts

    // vectors first: a fault in the stub must be caught, not hang
    adr     x9, vectors
    msr     vbar_el1, x9
    isb

    // Minimal EL1 MMU (values proven by 02-baremetal-os/aarch64/boot.S):
    // TTBR0, 4K granule, L1 of 1 GiB blocks.
    //   L1[0] -> L2 table: only the PL011 2 MiB block is mapped (device);
    //            page 0 / NULL and the rest stay unmapped so stubs fault.
    //   L1[1]/L1[2] map RAM Normal.
    ldr     x9, =l1_table
    mov     x11, x9
    mov     x12, #1024                      // zero l1_table + l2_low (2 * 512)
.Lzt:
    str     xzr, [x11], #8
    subs    x12, x12, #1
    b.ne    .Lzt
    // L1[0] -> l2_low (table descriptor)
    ldr     x10, =l2_low
    orr     x10, x10, #3
    str     x10, [x9]
    // L1[1]/L1[2] Normal 1 GiB blocks
    movz    x10, #0x0705
    movk    x10, #0x4000, lsl #16
    str     x10, [x9, #8]
    movz    x10, #0x0705
    movk    x10, #0x8000, lsl #16
    str     x10, [x9, #16]
    // l2_low[72] = PL011 (0x09000000) device 2 MiB block (index 0x09000000>>21)
    ldr     x11, =l2_low
    movz    x10, #0x0401                     // device block, AF
    movk    x10, #0x0900, lsl #16            // PA 0x09000000
    str     x10, [x11, #(72*8)]

    movz    x10, #0x00FF                    // MAIR_EL1
    msr     MAIR_EL1, x10
    movz    x10, #0x3519                     // TCR_EL1 = 0x00023519 (T0SZ=25, 4K,
    movk    x10, #0x0002, lsl #16            //   WB walks, inner SH)
    msr     TCR_EL1, x10
    msr     TTBR0_EL1, x9
    dsb     sy
    isb
    movz    x10, #0x0800                     // SCTLR_EL1 = 0x30D01805 (RES1|I|C|M)
    movk    x10, #0x30D0, lsl #16
    movz    x11, #0x1005
    orr     x10, x10, x11
    msr     SCTLR_EL1, x10
    dsb     sy
    isb
    adr     x0, msg_mmu
    bl      puts

    // load the blob
    ldr     x19, =blob
    ldr     x20, [x19, #0]                  // stub_len
    ldr     x21, [x19, #8]                  // patch_off
    ldr     w22, [x19, #16]                 // patch_word
    ldr     x23, [x19, #24]                 // expect_out

    // copy stub to the executable buffer
    ldr     x24, =EXEC_BUF
    add     x1, x19, #32
    mov     x0, x24
    mov     x2, x20
.Lcopy:
    cbz     x2, .Lcopied
    ldrb    w9, [x1], #1
    strb    w9, [x0], #1
    sub     x2, x2, #1
    b       .Lcopy
.Lcopied:
    // apply the patch (unless NOPATCH sentinel = 0xFFFFFFFF)
    movn    w9, #0                          // 0xFFFFFFFF
    cmp     w22, w9
    b.eq    .Lno_patch
    str     w22, [x24, x21]
.Lno_patch:
    // make the patched stub visible to instruction fetch
    dsb     sy
    ic      ialluis
    dsb     sy
    isb

    // run the stub; a fault vectors to sync_handler which sets fault_flag
    ldr     x9, =fault_flag
    str     xzr, [x9]
    mov     x30, xzr
    blr     x24                             // call the patched stub -> x0
    // returned without faulting
    ldr     x9, =fault_flag
    ldr     x9, [x9]
    cbnz    x9, .Lfail_fault
    cmp     x0, x23
    b.ne    .Lfail_value
    adr     x0, msg_pass
    b       .Lprint_halt
.Lfail_fault:
    adr     x0, msg_fail_fault
    b       .Lprint_halt
.Lfail_value:
    adr     x0, msg_fail_value
    b       .Lprint_halt

// sync exception from the stub (data abort etc.): record and unwind to the
// "faulted" path by returning to after the blr with fault_flag set.
.balign 2048
vectors:
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80
    b       sync_handler
    .balign 0x80

sync_handler:
    ldr     x9, =fault_flag
    movz    x10, #1
    str     x10, [x9]
    // return to the instruction after `blr x24` (elr was the faulting PC;
    // we instead resume at the saved post-call label)
    ldr     x9, =after_call
    msr     elr_el1, x9
    eret
after_call:
    adr     x0, msg_fail_fault
    b       .Lprint_halt

.Lprint_halt:
    bl      puts
    b       halt

// ----------------------------------------------------------------------------
puts:
.Lpu:
    ldrb    w1, [x0], #1
    cbz     w1, .Lpd
    ldr     x2, =PL011_BASE
.Lpw:
    ldr     w3, [x2, #UART_FR]
    tbnz    w3, #5, .Lpw
    str     w1, [x2, #UART_DR]
    b       .Lpu
.Lpd:
    ret

halt:
    // No clean PSCI poweroff at EL1 under qemu -M virt; just idle. The verifier
    // reads the marker off the serial line and kills qemu.
.Lh:
    wfi
    b       .Lh

// ----------------------------------------------------------------------------
.section .rodata
msg_boot:        .asciz "L3 boot\n"
msg_mmu:         .asciz "L3 mmu-on\n"
msg_pass:        .asciz "L3 PASS\n"
msg_fail_fault:  .asciz "L3 FAIL fault\n"
msg_fail_value:  .asciz "L3 FAIL value\n"

.section .bss
.balign 8
fault_flag:  .skip 8
.balign 4096
l1_table:    .skip 4096
l2_low:      .skip 4096
.balign 16
_stack_bottom: .skip 16384
_stack_top:

// Reserved blob area the verifier overwrites in the image file before boot.
// Must be initialized (.data) so objcopy keeps it in the flat binary.
.section .data
.balign 64
.global blob
blob:        .skip 4096
