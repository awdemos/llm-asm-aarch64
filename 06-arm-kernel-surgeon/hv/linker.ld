SECTIONS
{
    . = 0x40080000;
    .text : {
        *(.head)
        *(.text*)
        *(.rodata*)
    }
    .bss : {
        *(.bss*)
    }
    /DISCARD/ : { *(.comment) *(.note*) }
}
