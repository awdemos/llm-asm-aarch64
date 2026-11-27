/* Phase 2 AArch64 bare-metal boot (QEMU virt, qemu-system-aarch64 -kernel) */

.text
.section .text.boot,"ax"

.extern kernel_main

.global _start
_start:
    /* SP is undefined at EL1 entry — set it to the top of the .bss region */
    ldr     x1, =_bss_end
    mov     sp, x1

    /* Zero .bss (from _bss_start to _bss_end) */
    ldr     x0, =_bss_start
    ldr     x2, =_bss_end
    mov     x3, xzr
    cmp     x0, x2
    b.ge    .Lzero_done
.Lzero_lp:
    stp     xzr, xzr, [x0], #16
    cmp     x0, x2
    b.lt    .Lzero_lp
.Lzero_done:

    /* Set up scratch vectors? Not needed: we run single-core, no MMU */
    b       kernel_main

    /* Shutdown loop */
.Lhalt:
    wfe
    b       .Lhalt
