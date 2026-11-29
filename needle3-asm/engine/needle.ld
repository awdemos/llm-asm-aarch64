ENTRY(_start)
PHDRS
{
    text PT_LOAD FLAGS(5);   /* RX */
    data PT_LOAD FLAGS(6);   /* RW */
}
SECTIONS
{
    . = 0x40000000;
    .text : { *(.text*) } :text
    . = ALIGN(4096);
    .rodata : { *(.rodata*) } :text
    . = ALIGN(4096);
    .bss : { *(.bss*) } :data
    . = ALIGN(16);
    _bss_end = .;
    _heap_start = .;
    _heap_end = 0x80000000;   /* end of RAM with -m 1G */
}
