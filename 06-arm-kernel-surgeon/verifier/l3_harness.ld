SECTIONS
{
    . = 0x40080000;
    .text : {
        *(.head)
        *(.text*)
        *(.rodata*)
        *(.data*)
    }
    .bss : {
        *(.bss*)
    }
    /DISCARD/ : { *(.comment) *(.note*) }
}
