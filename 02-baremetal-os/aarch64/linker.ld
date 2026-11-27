/* Phase 2 AArch64 bare-metal linker script (QEMU `virt` machine) */
/* Kernel loaded at 0x40080000 by qemu-system-aarch64 -kernel */

OUTPUT_ARCH(aarch64)
ENTRY(_start)

/* QEMU virt default kernel load address (physical = virtual, identity map) */
KERNEL_LOAD = 0x40080000;

SECTIONS
{
    . = KERNEL_LOAD;

    .text : {
        *(.text.boot)
        *(.text)
        *(.text.*)
    }

    . = ALIGN(4K);
    .rodata : { *(.rodata*) }

    . = ALIGN(4K);
    .data : { *(.data*) }
    . = ALIGN(4K);
    _data_end = .;

    .bss : {
        _bss_start = .;
        *(.bss*)
        *(COMMON)
        . = ALIGN(4K);
        _bss_end = .;
    }
    _kernel_end = .;
}
