// ============================================================================
// 06-arm-kernel-surgeon — M3 EL2 bootstrap: stage-2 isolation, serial HUD mux,
// Mode-B fault interception (hardware-breakpoint watch), and the Qwen3
// inference engine in the loop on a second vCPU (guest frozen).
// Boots as a raw ARM64 Image at EL2 (qemu -M virt,virtualization=on -kernel),
// unpacks a guest bundle (stock arm64 Linux Image + initrd) from -initrd,
// patches the QEMU-generated DTB (memory window, initrd location), and
// ERETs into the unmodified guest at EL1 with HCR_EL2.VM=1.
//
// Stage-2 map (4K granule, 40-bit IPA, VMID=1):
//   [0x00000000, 1 GiB)      Device (GIC, virtio-mmio, PCIe MMIO, PL011...)
//   [0x09000000, +4K)        PL011 page READ-ONLY: guest TX writes fault to
//                            EL2 and are emulated -> every console byte is
//                            muxed through the surgeon (serial HUD)
//   [0x40000000, 0x42000000) UNMAPPED — the surgeon's own 32 MiB (code,
//                            tables, stack, future model/arena). Any guest
//                            touch = stage-2 violation dump + halt.
//   [0x42000000, 4 GiB)      guest RAM, Normal RW (IPA == PA)
//   [0x4010000000, +256 MiB) PCIe ECAM, Device
//   [0x8000000000, +512 GiB) PCIe 64-bit MMIO window, Device (guest BARs)
//
// M2 watch: if the bundle carries a watch VA, a hardware execute breakpoint
// (DBGBVR0/DBGBCR0_EL1, PMC=EL1) is armed on it and MDCR_EL2.TDE routes the
// breakpoint exception to EL2. On hit: full guest state dump, then policy —
// PASS disarms and resumes the guest into the trapped path; HALT freezes
// the guest until a UART key arrives, then PASSes.
// ============================================================================

.equ PL011_BASE,        0x09000000
.equ UART_DR,           0x00
.equ UART_FR,           0x18
.equ UART_FR_TXFF,      (1 << 5)

.include "constants.inc"

.equ SURG_REGION_END,   0x80000000      // surgeon keeps [RAM base, 1 GiB):
                                        // image, model, arena (M3)
.equ MODEL_PA,          0x50000000      // Q8 model via QEMU -device loader
                                        // (above QEMU's initrd staging at
                                        // 0x48000000 to avoid overlap)
.equ ARENA_BASE,        0x77000000      // engine heap (KV cache + scratch)
.equ GUEST_DTB_PA,      0x80000000
.equ GUEST_KERNEL_PA,   0x80080000
.equ GUEST_INITRD_PA,   0x90000000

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
.equ HCR_GUEST_S2,      HCR_GUEST | (1 << 0)    // + VM: stage-2 translation on
.equ VTCR_S2,           0x80033598      // T0SZ=24 (40-bit IPA), SL0=start L0,
                                        // 4K granule, WB-WB inner-shareable,
                                        // PS=42-bit, bit31 RES1
.equ S2_VMID,           1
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
    mrs     x9, mpidr_el1
    and     x9, x9, #0xFF               // Aff0
    cbnz    x9, worker_entry            // CPU1+ -> surgeon worker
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

    // ---- online the surgeon worker (CPU1) via PSCI CPU_ON ----
    // QEMU holds secondaries in reset; CPU_ON starts CPU1 at EL2 (MMU off).
    movz    x0, #0x0003
    movk    x0, #0x8400, lsl #16        // PSCI CPU_ON
    movz    x1, #1                      // mpidr 1
    ldr     x2, =worker_entry
    movz    x3, #0
    smc     #0

    // ---- M1: build stage-2 translation tables (4K granule, 40-bit IPA) ----
    // Zero all six tables (L0, L1, L2-low, L2-ecam, L3-uart, L1-high = 24 KiB).
    ldr     x9, =s2_l0
    movz    x10, #0x600                 // 24 KiB / 16
.Lz_s2:
    stp     xzr, xzr, [x9], #16
    subs    x10, x10, #1
    b.ne    .Lz_s2

    // L0 root: [0] -> L1 (low 512 GiB), [1] -> L1-high (PCIe 64-bit window)
    ldr     x9, =s2_l0
    ldr     x10, =s2_l1
    orr     x10, x10, #3
    str     x10, [x9]
    ldr     x10, =s2_l1_high
    orr     x10, x10, #3
    str     x10, [x9, #8]

    // L1 (512 x 1 GiB)
    ldr     x9, =s2_l1
    ldr     x10, =s2_l2_low
    orr     x10, x10, #3                // table descriptor
    str     x10, [x9]                   // L1[0]   -> low 1 GiB (device)
    // L1[1] stays ZERO: [0x40000000, 0x80000000) is the surgeon hole
    // (image, model, arena) — unmapped to the guest (M3)
    movz    x10, #0x7FD                 // Normal RW block (AF, SH=inner, S2AP=RW)
    movk    x10, #0x8000, lsl #16
    str     x10, [x9, #16]              // L1[2]   = PA 0x80000000 guest RAM
    movz    x10, #0x7FD
    movk    x10, #0xC000, lsl #16
    str     x10, [x9, #24]              // L1[3]   = PA 0xC0000000 guest RAM
    ldr     x10, =s2_l2_ecam
    orr     x10, x10, #3
    str     x10, [x9, #(256*8)]         // L1[256] -> PCIe ECAM

    // L2-low: [0, 1 GiB) as Device 2 MiB blocks, except L2[72] -> L3-uart
    ldr     x9, =s2_l2_low
    movz    x11, #0
.Ls2_low:
    lsl     x10, x11, #21               // PA = i * 2 MiB
    movz    x12, #0x4C1                 // Device-nGnRnE RW block (AF, S2AP=RW)
    orr     x10, x10, x12
    str     x10, [x9, x11, lsl #3]
    add     x11, x11, #1
    cmp     x11, #512
    b.ne    .Ls2_low
    ldr     x10, =s2_l3_uart
    orr     x10, x10, #3
    str     x10, [x9, #(72*8)]          // L2[72]: 0x09000000 -> L3 page table

    // L3-uart: [0x09000000, +2 MiB) as Device 4K pages; page 0 (PL011) is
    // READ-ONLY so every guest TX write stage-2-faults into the HUD mux.
    ldr     x9, =s2_l3_uart
    movz    x11, #0
    movz    x13, #0x0900, lsl #16       // 0x09000000
.Ls2_u:
    add     x10, x13, x11, lsl #12
    movz    x12, #0x4C3                 // Device RW page
    orr     x10, x10, x12
    str     x10, [x9, x11, lsl #3]
    add     x11, x11, #1
    cmp     x11, #512
    b.ne    .Ls2_u
    movz    x10, #0x0900, lsl #16
    movz    x12, #0x443                 // Device RO page (S2AP=01)
    orr     x10, x10, x12
    str     x10, [x9]                   // L3[0]: PL011 page read-only

    // (L2-mid removed in M3: the whole [0x40000000, 0x80000000) surgeon
    // region is a stage-2 hole via L1[1]=0; guest RAM is L1[2]/L1[3])

    // L2-ecam: [0x4010000000, +256 MiB) as Device 2 MiB blocks (L2[8..135])
    ldr     x9, =s2_l2_ecam
    movz    x11, #8
.Ls2_ecam:
    movz    x10, #0x40, lsl #32         // 0x4000000000
    add     x10, x10, x11, lsl #21      // + i * 2 MiB
    movz    x12, #0x4C1
    orr     x10, x10, x12
    str     x10, [x9, x11, lsl #3]
    add     x11, x11, #1
    cmp     x11, #136
    b.ne    .Ls2_ecam

    // L1-high: [0x8000000000, +512 GiB) PCIe 64-bit MMIO window, all Device
    // 1 GiB blocks (only ever touched through assigned BARs)
    ldr     x9, =s2_l1_high
    movz    x11, #0
.Ls2_hi:
    movz    x10, #0x80, lsl #32         // 0x8000000000
    add     x10, x10, x11, lsl #30      // + i * 1 GiB
    movz    x12, #0x4C1
    orr     x10, x10, x12
    str     x10, [x9, x11, lsl #3]
    add     x11, x11, #1
    cmp     x11, #512
    b.ne    .Ls2_hi

    // Program VTCR/VTTBR now; VM=1 only takes effect at the final HCR write.
    ldr     x9, =VTCR_S2
    msr     vtcr_el2, x9
    ldr     x9, =s2_l0
    movz    x10, #S2_VMID, lsl #48
    orr     x9, x9, x10
    msr     vttbr_el2, x9
    dsb     sy
    tlbi    vmalls12e1
    dsb     sy
    isb

    adr     x0, msg_s2map
    bl      puts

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

    // ---- M2: arm watch point (if the bundle carries one) ----
    // Hardware execute breakpoint on the watched guest symbol, routed to
    // EL2 via MDCR_EL2.TDE. (An HVC patch was tried first: QEMU TCG treats
    // non-PSCI HVC from EL1 as UNDEF delivered to the *guest*, and services
    // all SMC as PSCI internally — so debug registers are the trap.)
    ldr     x9, [x22, #40]              // watch_va
    cbz     x9, .Lno_watch
    ldr     x11, [x22, #56]             // policy (0=PASS, 1=HALT, 2=PATCH)
    ldr     x12, =watch_policy
    str     x11, [x12]
    ldr     x11, =watch_va
    str     x9, [x11]
    ldr     x11, [x22, #48]             // text_va (for watch PA computation)
    ldr     x12, =watch_text_va
    str     x11, [x12]
    msr     dbgbvr0_el1, x9             // break on execute at watch_va
    movz    x10, #0x1E3                 // E | PMC=EL1 (0b01) | BAS=0b1111
    msr     dbgbcr0_el1, x10
    mrs     x10, mdscr_el1
    orr     x10, x10, #0x8000           // MDSCR_EL1.MDE (bit 15): debug exc on
    msr     mdscr_el1, x10
    msr     oslar_el1, xzr              // clear OS lock
    movz    x10, #0x100                 // MDCR_EL2.TDE: debug exc -> EL2
    msr     mdcr_el2, x10
    adr     x0, msg_watch_arm
    bl      puts
    ldr     x9, =watch_va
    ldr     x0, [x9]
    bl      puthex
    bl      newline
.Lno_watch:

    // ---- barriers: make everything visible to the guest ----
    dsb     sy
    ic      ialluis
    dsb     sy
    isb

    // ---- EL2 control state for the guest ----
    ldr     x9, =HCR_GUEST_S2
    msr     hcr_el2, x9                 // VM=1: stage-2 isolation on (M1)
    msr     cptr_el2, xzr               // no FP/SIMD traps
    msr     hstr_el2, xzr
    ldr     x9, =watch_va               // MDCR_EL2: TDE only when a watch is
    ldr     x9, [x9]                    // armed (debug exceptions -> EL2);
    cbz     x9, .Lmdcr_clear            // reset value is UNKNOWN so always
    movz    x9, #0x100                  // write it
    b       .Lmdcr_set
.Lmdcr_clear:
    movz    x9, #0
.Lmdcr_set:
    msr     mdcr_el2, x9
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
// Surgeon worker (CPU1+): onlined via PSCI CPU_ON at EL2, MMU off. Sets up
// its own stack/vectors/MMU (sharing the boot CPU's l1_table), then parks
// waiting for work. (M3: engine init + mailbox loop arrive here.)
// ============================================================================
worker_entry:
    ldr     x9, =_worker_stack_top
    mov     sp, x9
    adr     x9, el2_vectors
    msr     vbar_el2, x9
    isb
    ldr     x9, =0x0000000000023520     // TCR: same as boot CPU
    msr     tcr_el2, x9
    ldr     x9, =0x000000000000FF00     // MAIR
    msr     mair_el2, x9
    ldr     x9, =l1_table
    msr     ttbr0_el2, x9
    msr     cptr_el2, xzr               // FP/SIMD on
    isb
    ldr     x9, =0x30C5183D             // SCTLR_EL2 RES1 | M | C | I
    msr     sctlr_el2, x9
    isb
    // ---- M3: initialize the inference engine on the worker ----
    ldr     x0, =ARENA_BASE
    ldr     x1, =SURG_REGION_END
    bl      shim_mem_init
    ldr     x0, =MODEL_PA
    ldr     x1, =MODEL_SIZE
    mov     x2, #512                    // max_seq
    bl      model_init
    tst     x0, x0
    b.mi    .Lwp_engine_fail
    mov     x0, #1                      // single-threaded pool
    bl      tp_init
    adr     x9, opt_max_tok
    movz    x10, #64
    str     x10, [x9]
    adr     x0, msg_engine
    bl      puts
    b       .Lwp_ready
.Lwp_engine_fail:
    adr     x0, msg_engine_fail
    bl      puts
.Lwp_ready:
    adr     x9, worker_ready
    movz    x10, #1
    str     x10, [x9]
    dsb     sy
    // ---- mailbox loop: wait for an inference request from the boot CPU ----
.Lwp_park:
    adr     x9, mbox_cmd
    ldr     x10, [x9]
    cmp     x10, #1
    b.ne    .Lwp_park
    adr     x9, mbox_cmd
    str     xzr, [x9]                   // ack the command
    dsb     sy
    // frame the decision on the HUD
    adr     x0, msg_decision
    bl      puts
    // tokenize the prompt (chat template) and run greedy inference
    adr     x0, mbox_prompt
    bl      str_len
    mov     x1, x0
    adr     x0, mbox_prompt
    adr     x1, g_prompt_toks
    mov     x2, #MAX_PROMPT_TOKENS
    mov     x3, xzr                     // chat mode
    mov     x4, xzr
    bl      tok_build_chat_prompt
    cbz     x0, .Lwp_infer_done
    adr     x9, g_chat_pos
    str     xzr, [x9]                   // fresh KV-cache
    bl      run_inference
.Lwp_infer_done:
    adr     x0, msg_decision_end
    bl      puts
    adr     x9, mbox_done
    movz    x10, #1
    str     x10, [x9]
    dsb     sy
    b       .Lwp_park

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
    cmp     x22, #1                     // children of root: chosen/memory
    b.eq    .Lw_d1
    cmp     x22, #2                     // grandchildren: /cpus/cpu@N
    b.ne    .Lw_deep
    bic     x23, x23, #4                // clear cpu flag at each depth-2 node
    mov     x0, x25
    adr     x1, s_cpu
    bl      strprefix
    cbz     w0, .Lw_deep
    ldrb    w9, [x25, #4]               // char after "cpu@"
    cmp     w9, #'0'
    b.eq    .Lw_deep                    // cpu@0 = the guest's CPU, leave it
    orr     x23, x23, #4                // cpu@N (N>0): surgeon worker
    b       .Lw_deep
.Lw_d1:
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
    tbz     x23, #2, .Lw_not_cpu
    // in a cpu@N node (N>0): neutralize enable-method so the guest never
    // onlines it (the surgeon keeps it as an EL2 worker)
    cbnz    x27, .Lw_loop               // patch only in pass 2
    mov     x0, x21
    adr     x1, s_enameth
    bl      streq
    cbz     w0, .Lw_loop
    movz    w9, #0x6F6E
    movk    w9, #0x656E, lsl #16        // "none" (LE)
    str     w9, [x25]
    movz    w9, #0
    strb    w9, [x25, #4]               // "none\0" over "psci\0"
    b       .Lw_loop
.Lw_not_cpu:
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
    // [SURG_REGION_END, RAM top): addr = SURG_REGION_END,
    // size = orig_size - (SURG_REGION_END - RAM base 0x40000000)
    movz    w10, #0
    str     w10, [x25]                  // addr_hi = 0
    movz    w10, #(SURG_REGION_END & 0xFFFF)
    movk    w10, #(SURG_REGION_END >> 16), lsl #16
    rev     w10, w10
    str     w10, [x25, #4]              // addr_lo = SURG_REGION_END
    ldr     w10, [x25, #12]             // size_lo (BE)
    rev     w10, w10
    movz    w11, #((SURG_REGION_END - 0x40000000) & 0xFFFF)
    movk    w11, #((SURG_REGION_END - 0x40000000) >> 16), lsl #16
    sub     w10, w10, w11
    rev     w10, w10
    str     w10, [x25, #12]             // size_lo -= surgeon region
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
    cmp     x10, #0x30                  // breakpoint from lower EL (watch hit)
    b.eq    .Lwatch_hit
    cmp     x10, #0x18                  // trapped MSR/MRS
    b.eq    .Lsysreg
    cmp     x10, #0x09                  // trapped PAC instruction
    b.eq    .Lpac
    cmp     x10, #0x24                  // data abort (stage-2 fault)
    b.eq    .Ls2_data
    cmp     x10, #0x20                  // instruction abort (stage-2 fault)
    b.eq    .Ls2_fault
    b       trap_dump
.Lfwd:
    ldr     x9, [sp, #56]               // guest x0 = PSCI function id
    bic     x9, x9, #1
    movz    x10, #0x0008
    movk    x10, #0x8400, lsl #16
    cmp     x9, x10                     // SYSTEM_OFF / SYSTEM_RESET?
    b.ne    .Lfwd_smc
    ldr     x9, =stats_printed          // (real HW only: QEMU TCG handles
    ldr     x10, [x9]                   //  guest PSCI internally, never traps)
    cbnz    x10, .Lfwd_smc
    movz    x10, #1
    str     x10, [x9]
    bl      print_stats
.Lfwd_smc:
    ldr     x0, [sp, #56]               // restore function id for the call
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
    cmp     x14, #3
    b.eq    .Luart_store                // value read (UART TX emulation)
    msr     elr_el2, x13                // PAC branch: branch to target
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
    b.ne    .Lsys_skipprint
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
.Lsys_skipprint:
    // Trapped EC 0x18 that isn't MSR/MRS-major (e.g. a SYS op QEMU TCG
    // refuses to virtualize): log the raw instruction and skip it.
    stp     x9, x10, [sp, #-16]!
    ldr     x0, =msg_sysinsn
    bl      puts
    mov     w0, w11
    bl      puthex
    bl      newline
    ldp     x9, x10, [sp], #16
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

// ============================================================================
// Stage-2 faults (M1). The only *expected* stage-2 fault is a guest write to
// the read-only PL011 page: the serial HUD mux. It is emulated here and the
// guest is resumed. Every other stage-2 fault is an isolation event (e.g. a
// guest touch of the unmapped surgeon region) -> dump + halt.
// ============================================================================
.Ls2_data:
    mrs     x9, hpfar_el2
    ldr     x10, =0x000000FFFFFFFFF0
    and     x9, x9, x10
    lsl     x9, x9, #8                  // IPA[47:12] << 12
    mrs     x10, far_el2
    and     x10, x10, #0xFFF
    orr     x9, x9, x10                 // faulting IPA
    ldr     x10, =PL011_BASE
    sub     x10, x9, x10
    cmp     x10, #0x1000
    b.hs    .Ls2_fault                  // not the UART page: isolation breach
    mrs     x10, esr_el2
    tbz     x10, #6, .Ls2_fault         // WnR=0 (read of RO page): unexpected
    // fetch the faulting store instruction (guest VA -> PA via guest tables)
    mrs     x9, elr_el2
    mov     x12, #0x80000000
    cmp     x9, x12
    b.hs    .Ls2u_walk
    mov     x0, x9                      // low VA: already a physical address
    b       .Ls2u_fetch
.Ls2u_walk:
    mov     x0, x9
    bl      guest_va_to_pa
    cbz     x0, .Ls2_fault
.Ls2u_fetch:
    ldr     w11, [x0]                   // faulting store
    ldr     w12, =0x3FE00000
    and     w12, w11, w12
    ldr     w13, =0x39000000
    cmp     w12, w13                    // STR(B/H/W/X) imm unsigned offset
    b.eq    .Ls2u_rt
    ldr     w12, =0x3FE00C00
    and     w12, w11, w12
    ldr     w13, =0x38200800
    cmp     w12, w13                    // STR(B/H/W/X) register offset
    b.eq    .Ls2u_rt
    b       .Ls2_fault                  // unhandled store form: dump
.Ls2u_rt:
    and     x12, x11, #31               // Rt
    movz    x14, #3                     // continuation: .Luart_store
    adr     x10, .Lrd_table
    add     x10, x10, x12, lsl #2
    br      x10                         // -> x13 = X(Rt) -> .Lrd_done

.Luart_store:
    // x13 = store value, w11 = faulting STR. Recompute the device IPA and
    // perform the write for real (EL2 maps the low 1 GiB 1:1 as device).
    mrs     x9, hpfar_el2
    ldr     x10, =0x000000FFFFFFFFF0
    and     x9, x9, x10
    lsl     x9, x9, #8
    mrs     x10, far_el2
    and     x10, x10, #0xFFF
    orr     x9, x9, x10                 // device PA of the access
    adr     x10, uart_wr_count
    ldr     x12, [x10]
    add     x12, x12, #1
    str     x12, [x10]                  // HUD stat: emulated UART writes
    lsr     w12, w11, #30               // size
    cmp     w12, #0
    b.eq    .Lus_b
    cmp     w12, #1
    b.eq    .Lus_h
    cmp     w12, #2
    b.eq    .Lus_w
    str     x13, [x9]
    b       .Lus_count
.Lus_b:
    strb    w13, [x9]
    b       .Lus_count
.Lus_h:
    strh    w13, [x9]
    b       .Lus_count
.Lus_w:
    str     w13, [x9]
.Lus_count:
    ldr     x10, =PL011_BASE
    cmp     x9, x10
    b.ne    .Lus_done
    adr     x10, uart_tx_count
    ldr     x12, [x10]
    add     x12, x12, #1
    str     x12, [x10]                  // HUD stat: guest console bytes
    // snoop the TX stream for "Power down" -> print the M1 HUD stats once
    ldr     x10, =pdn_idx
    ldr     x11, [x10]                  // rolling match position
    adr     x12, s_powerdown
    ldrb    w14, [x12, x11]             // expected char
    cmp     w14, w13, uxtb
    b.ne    .Lus_snooprst
    add     x11, x11, #1
    str     x11, [x10]
    cmp     x11, #10                    // strlen("Power down")
    b.ne    .Lus_done
    ldr     x11, =stats_printed
    ldr     x12, [x11]
    cbnz    x12, .Lus_done
    movz    x12, #1
    str     x12, [x11]
    bl      print_stats
    b       .Lus_done
.Lus_snooprst:
    movz    x11, #0                     // restart match ('P' only at index 0)
    and     w14, w13, #0xFF
    cmp     w14, #'P'
    b.ne    .Lus_snoopstore
    movz    x11, #1
.Lus_snoopstore:
    str     x11, [x10]
.Lus_done:
    b       .Lskip                      // ELR += 4, restore, ERET

.Ls2_fault:
    adr     x0, msg_s2fault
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
    adr     x0, msg_hpfar
    bl      puts
    mrs     x0, hpfar_el2
    bl      puthex
    bl      newline
    b       halt

// ============================================================================
// M2 watch point hit (hvc #HVC_WATCH_IMM executed at the watched symbol).
// Capture the full guest state, then apply the policy: PASS restores the
// patched instruction and resumes the guest into the trapped path; HALT
// freezes the guest until a UART key arrives, then PASSes.
// ============================================================================
.Lwatch_hit:
    // gather x0-x30 + sp_el1 into regdump (live regs first-hand; x0/x9-x14/
    // x30 come from the guest_sync frame). puts/puthex preserve x19-x21/x30,
    // so nothing live is lost before it is stored.
    adr     x9, regdump
    ldr     x10, [sp, #56]              // guest x0
    str     x10, [x9]
    str     x1, [x9, #8]
    str     x2, [x9, #16]
    str     x3, [x9, #24]
    str     x4, [x9, #32]
    str     x5, [x9, #40]
    str     x6, [x9, #48]
    str     x7, [x9, #56]
    str     x8, [x9, #64]
    ldr     x10, [sp, #0]               // saved x9
    str     x10, [x9, #72]
    ldr     x10, [sp, #8]               // saved x10
    str     x10, [x9, #80]
    ldr     x10, [sp, #16]              // saved x11
    str     x10, [x9, #88]
    ldr     x10, [sp, #24]              // saved x12
    str     x10, [x9, #96]
    ldr     x10, [sp, #32]              // saved x13
    str     x10, [x9, #104]
    ldr     x10, [sp, #40]              // saved x14
    str     x10, [x9, #112]
    str     x15, [x9, #120]
    str     x16, [x9, #128]
    str     x17, [x9, #136]
    str     x18, [x9, #144]
    str     x19, [x9, #152]
    str     x20, [x9, #160]
    str     x21, [x9, #168]
    str     x22, [x9, #176]
    str     x23, [x9, #184]
    str     x24, [x9, #192]
    str     x25, [x9, #200]
    str     x26, [x9, #208]
    str     x27, [x9, #216]
    str     x28, [x9, #224]
    str     x29, [x9, #232]
    ldr     x10, [sp, #48]              // saved x30
    str     x10, [x9, #240]
    mrs     x10, sp_el1
    str     x10, [x9, #248]

    adr     x0, msg_watch
    bl      puts
    adr     x19, regdump
    movz    x20, #0
.Lwd_loop:
    adr     x0, msg_x
    bl      puts
    lsr     x0, x20, #4
    bl      putnib
    and     x0, x20, #15
    bl      putnib
    adr     x0, msg_eq
    bl      puts
    ldr     x0, [x19], #8
    bl      puthex
    add     x20, x20, #1
    and     x9, x20, #3
    cbnz    x9, .Lwd_nonl
    bl      newline
.Lwd_nonl:
    cmp     x20, #31
    b.ne    .Lwd_loop
    bl      newline
    adr     x0, msg_spel1
    bl      puts
    ldr     x0, [x19]                   // regdump[31] = sp_el1
    bl      puthex
    adr     x0, msg_elr
    bl      puts
    mrs     x0, elr_el2
    bl      puthex
    adr     x0, msg_spsr
    bl      puts
    mrs     x0, spsr_el2
    bl      puthex
    adr     x0, msg_far
    bl      puts
    mrs     x0, far_el2
    bl      puthex
    bl      newline

    // ---- M3: hand the captured fault to the engine on the worker CPU ----
    bl      prompt_build                // format mbox_prompt from the state
    adr     x9, mbox_done
    str     xzr, [x9]
    adr     x9, mbox_cmd
    movz    x10, #1
    str     x10, [x9]                   // signal the worker
    dsb     sy
.Lengine_wait:
    adr     x9, mbox_done
    ldr     x10, [x9]
    cbz     x10, .Lengine_wait          // guest frozen while the engine thinks
    dsb     sy

    ldr     x9, =watch_policy
    ldr     x9, [x9]
    cbz     x9, .Lwatch_pass
    cmp     x9, #2
    b.eq    .Lwatch_patch
    adr     x0, msg_halt
    bl      puts
    // drain any stale RX bytes (chardev connect events etc.) before waiting
.Lhalt_drain:
    ldr     x9, =PL011_BASE
    ldr     w10, [x9, #UART_FR]
    tbnz    w10, #4, .Lhalt_wait        // RXFE: FIFO empty -> start waiting
    ldr     w10, [x9, #UART_DR]         // discard stale byte
    b       .Lhalt_drain
.Lhalt_wait:
    ldr     x9, =PL011_BASE
    ldr     w10, [x9, #UART_FR]
    tbnz    w10, #4, .Lhalt_wait        // RXFE: wait for a key
    ldr     w10, [x9, #UART_DR]         // consume it
.Lwatch_pass:
    adr     x0, msg_pass
    bl      puts
    msr     dbgbcr0_el1, xzr            // disarm the watch breakpoint
    isb
    b       .Ldone                      // ELR = watch VA: execute it for real

// M4 PATCH: validate the patch words, write them over the faulting
// instruction(s) in guest text, and resume so the guest executes the patch.
.Lwatch_patch:
    ldr     w0, =PATCH0
    bl      a64_validate_patch
    cbz     w0, .Lwatch_reject
    ldr     w0, =PATCH1
    bl      a64_validate_patch
    cbz     w0, .Lwatch_reject
    // watch PA = watch_va - text_va + GUEST_KERNEL_PA
    ldr     x9, =watch_va
    ldr     x9, [x9]
    ldr     x10, =watch_text_va
    ldr     x10, [x10]
    sub     x9, x9, x10
    mov     x11, #GUEST_KERNEL_PA
    add     x9, x9, x11
    ldr     w10, =PATCH0
    str     w10, [x9]
    ldr     w10, =PATCH1
    str     w10, [x9, #4]
    dc      cvau, x9                    // clean D-cache to PoU
    dsb     ish
    ic      ivau, x9                    // invalidate I-cache to PoU
    dsb     ish
    isb
    msr     dbgbcr0_el1, xzr            // disarm the watch breakpoint
    isb
    adr     x0, msg_patched
    bl      puts
    b       .Ldone                      // ELR = watch VA: execute the patch
.Lwatch_reject:
    adr     x0, msg_reject
    bl      puts
    b       halt                        // hostile patch: freeze, keep surgeon

// ----------------------------------------------------------------------------
// a64_validate_patch(w0 = instruction word) -> w0 = 1 safe / 0 hostile.
// Whitelist of patches that cannot affect memory or control flow: NOP, RET,
// the LDP epilogue, and MOVZ/MOVN/MOVK wide-immediate (any register). Anything
// else (branches, loads/stores, system ops, ...) is rejected.
// ----------------------------------------------------------------------------
a64_validate_patch:
    ldr     w9, =0xD503201F             // NOP
    cmp     w0, w9
    b.eq    .Lvp_ok
    ldr     w9, =0xD65F03C0             // RET
    cmp     w0, w9
    b.eq    .Lvp_ok
    ldr     w9, =0xA8C17BFD             // LDP x29, x30, [sp], #16
    cmp     w0, w9
    b.eq    .Lvp_ok
    and     w9, w0, #0x7F800000         // MOVZ/MOVN/MOVK (sf stripped)
    ldr     w10, =0x52800000
    cmp     w9, w10
    b.eq    .Lvp_ok
    ldr     w10, =0x12800000
    cmp     w9, w10
    b.eq    .Lvp_ok
    ldr     w10, =0x72800000
    cmp     w9, w10
    b.eq    .Lvp_ok
    mov     w0, #0
    ret
.Lvp_ok:
    mov     w0, #1
    ret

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

// putnib(w0 = 0..15) — print one hex digit
putnib:
    cmp     w0, #10
    add     w0, w0, #'0'
    b.lo    .Lpn
    add     w0, w0, #('a' - '0' - 10)
.Lpn:
    b       putc

// print_stats: M1 HUD poweroff line (guest console bytes / emulated UART
// writes / stage-2 violations). Clobbers x0/x9; safe from any trap context.
print_stats:
    stp     x30, xzr, [sp, #-16]!
    adr     x0, msg_stats1
    bl      puts
    adr     x9, uart_tx_count
    ldr     x0, [x9]
    bl      puthex
    adr     x0, msg_stats2
    bl      puts
    adr     x9, uart_wr_count
    ldr     x0, [x9]
    bl      puthex
    adr     x0, msg_stats3
    bl      puts
    ldp     x30, xzr, [sp], #16
    ret

// ----------------------------------------------------------------------------
// prompt_build: format the engine prompt into mbox_prompt from the trapped
// guest state (elr/esr + regdump). Uses x19 as the write cursor.
// ----------------------------------------------------------------------------
prompt_build:
    stp     x19, x30, [sp, #-16]!
    adr     x19, mbox_prompt
    adr     x1, p_intro
    bl      strcat_to
    adr     x1, p_elr
    bl      strcat_to
    mrs     x0, elr_el2
    bl      hex_to
    adr     x1, p_esr
    bl      strcat_to
    mrs     x0, esr_el2
    bl      hex_to
    adr     x1, p_x0
    bl      strcat_to
    adr     x9, regdump
    ldr     x0, [x9]
    bl      hex_to
    adr     x1, p_x30
    bl      strcat_to
    adr     x9, regdump
    ldr     x0, [x9, #240]
    bl      hex_to
    adr     x1, p_ask
    bl      strcat_to
    movz    w9, #0
    strb    w9, [x19]
    ldp     x19, x30, [sp], #16
    ret

strcat_to:                              // x1 = cstr -> append at cursor x19
.Lst:
    ldrb    w9, [x1], #1
    cbz     w9, .Lstd
    strb    w9, [x19], #1
    b       .Lst
.Lstd:
    ret

hex_to:                                 // x0 = value -> 16 hex digits at x19
    stp     x21, x22, [sp, #-16]!
    mov     x21, x0
    movz    x22, #16
.Lht:
    lsr     x9, x21, #60
    cmp     x9, #10
    add     x9, x9, #'0'
    b.lo    .Lhtd
    add     x9, x9, #('a' - '0' - 10)
.Lhtd:
    strb    w9, [x19], #1
    lsl     x21, x21, #4
    subs    x22, x22, #1
    b.ne    .Lht
    ldp     x21, x22, [sp], #16
    ret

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
msg_banner:      .asciz "ARM-SURGEON M1: EL2 alive, unpacking guest\n"
msg_s2map:       .asciz "ARM-SURGEON M1: stage-2 ON (VMID=1): surgeon [0x40000000,0x42000000) UNMAPPED | guest RAM RW | PL011 RO (TX trapped -> HUD) | ECAM device\n"
msg_s2fault:     .asciz "ARM-SURGEON M1: S2 VIOLATION esr="
msg_hpfar:       .asciz " hpfar="
msg_stats1:      .asciz "\nARM-SURGEON M1: guest poweroff: console bytes="
msg_stats2:      .asciz " uart-writes="
msg_stats3:      .asciz " s2-violations=0\n"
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
msg_sysinsn:     .asciz "ARM-SURGEON: SYS-SKIP insn="
msg_watch_arm:   .asciz "ARM-SURGEON M2: watch armed va="
msg_watch:       .asciz "\nARM-SURGEON M2: WATCH HIT - guest state:\n"
msg_x:           .asciz " x"
msg_eq:          .asciz "="
msg_spel1:       .asciz " sp_el1="
msg_halt:        .asciz "ARM-SURGEON M2: POLICY=HALT - guest frozen; press any key to PASS\n"
msg_pass:        .asciz "ARM-SURGEON M2: POLICY=PASS - restored insn, resuming\n"
msg_engine:      .asciz "ARM-SURGEON M3: engine ready on worker CPU1 (Qwen3-0.6B Q8)\n"
msg_engine_fail: .asciz "ARM-SURGEON M3: FATAL engine model_init failed\n"
msg_decision:    .asciz "ARM-SURGEON M3: engine decision:\n"
msg_decision_end: .asciz "\nARM-SURGEON M3: decision complete\n"
msg_patched:     .asciz "ARM-SURGEON M4: PATCH applied - resuming patched guest\n"
msg_reject:      .asciz "ARM-SURGEON M4: PATCH REJECTED by validator - guest frozen\n"
p_intro: .asciz "A Linux kernel fault was intercepted by the hypervisor at a watched symbol.\n"
p_elr:   .asciz "elr=0x"
p_esr:   .asciz " esr=0x"
p_x0:    .asciz "\nx0=0x"
p_x30:   .asciz " x30=0x"
p_ask:   .asciz "\nYou are a kernel surgeon. Choose ONE action: PATCH_WORD, PASS_TO_LINUX, or HALT_FOR_DUMP. Reply in exactly 3 lines: ACTION, REASON, CONFIDENCE.\n"
s_powerdown:     .asciz "Power down"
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
s_cpu:           .asciz "cpu@"
s_enameth:       .asciz "enable-method"
s_initrd_start:  .asciz "linux,initrd-start"
s_initrd_end:    .asciz "linux,initrd-end"
s_reg:           .asciz "reg"

.section .bss
.balign 8
bundle_start:    .skip 8
bundle_end:      .skip 8
emu_scratch:     .skip 16
uart_tx_count:   .skip 8
uart_wr_count:   .skip 8
pdn_idx:         .skip 8
stats_printed:   .skip 8
watch_va:        .skip 8
watch_policy:    .skip 8
watch_text_va:   .skip 8
regdump:         .skip 256
mbox_cmd:        .skip 8
mbox_done:       .skip 8
mbox_prompt:     .skip 4096
.balign 4096
s2_l0:           .skip 4096
s2_l1:           .skip 4096
s2_l2_low:       .skip 4096
s2_l2_ecam:      .skip 4096
s2_l3_uart:      .skip 4096
s2_l1_high:      .skip 4096
.balign 4096
l1_table:        .skip 4096
.balign 16
_stack_bottom:   .skip 65536
_stack_top:
.balign 16
_worker_stack_bottom: .skip 65536
_worker_stack_top:
worker_ready:    .skip 8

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
