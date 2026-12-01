// ============================================================================
// fs.S — FS-neutral read-only filesystem layer (pure AArch64 asm)
//
// Vtable-dispatched interface. Kernel never calls a backend directly.
// v1 backends: initrd-index (default), linear-record (validated, library-only).
// Network FS: interface slot only, unimplemented (see docs/superpowers/plans).
// ============================================================================

.include "fs_constants.inc"

.extern g_initrd_start
.extern g_initrd_end

.section .bss
.global fs_handle
.balign 8
fs_handle:
    .skip FS_HANDLE_SIZE

.section .data
.global fs_vtable
.balign 8
fs_vtable:
    .quad fs_open_initrd        // open
    .quad fs_read_initrd       // read(offset, buf, len)
    .quad fs_stat_initrd       // stat

.section .text

// ----------------------------------------------------------------------------
// fs_mount_default — select the default initrd-index backend.
// Idempotent; returns 0.
// ----------------------------------------------------------------------------
.global fs_mount_default
fs_mount_default:
    adr     x9, fs_vtable
    ldr     x8, =fs_open_initrd
    str     x8, [x9, #0]
    ldr     x8, =fs_read_initrd
    str     x8, [x9, #8]
    ldr     x8, =fs_stat_initrd
    str     x8, [x9, #16]
    mov     x0, #FS_ERR_OK
    ret

// ----------------------------------------------------------------------------
// fs_open — dispatch to the mounted backend. Returns error code (0 = ok).
// The backend fills fs_handle.
// ----------------------------------------------------------------------------
.global fs_open
fs_open:
    adr     x9, fs_vtable
    ldr     x9, [x9]
    br      x9

// ----------------------------------------------------------------------------
// fs_read — fs_read(x0=offset, x1=buf, x2=len) via vtable.
// Returns bytes read (>=0) or negative error code.
// ----------------------------------------------------------------------------
.global fs_read
fs_read:
    adr     x9, fs_vtable
    ldr     x9, [x9, #8]
    br      x9

// ----------------------------------------------------------------------------
// fs_stat — stat via vtable. Returns base in x0, size in x1.
// ----------------------------------------------------------------------------
.global fs_stat
fs_stat:
    adr     x9, fs_vtable
    ldr     x9, [x9, #16]
    br      x9

// ----------------------------------------------------------------------------
// initrd-index backend (default)
// fs_open_initrd: fills fs_handle from g_initrd_start/end. Returns 0 / error.
// ----------------------------------------------------------------------------
.global fs_open_initrd
fs_open_initrd:
    adr     x9, g_initrd_start
    ldr     x0, [x9]
    cbz     x0, .Linitrd_no_fs
    adr     x9, g_initrd_end
    ldr     x1, [x9]
    sub     x1, x1, x0
    cbz     x1, .Linitrd_no_fs
    adr     x8, fs_handle
    str     x0, [x8, #FS_H_BASE]
    str     x1, [x8, #FS_H_SIZE]
    str     xzr, [x8, #FS_H_COUNT]
    str     xzr, [x8, #FS_H_RECSIZE]
    mov     x0, #FS_ERR_OK
    ret
.Linitrd_no_fs:
    mov     x0, #0
    sub     x0, x0, #1
    ret

// fs_read_initrd(x0=offset, x1=buf, x2=len): bounds-check then byte-copy.
.global fs_read_initrd
fs_read_initrd:
    cbz     x1, .Linitrd_bad_args
    cbz     x2, .Linitrd_bad_args
    adr     x9, fs_handle
    ldr     x10, [x9, #FS_H_BASE]
    ldr     x11, [x9, #FS_H_SIZE]
    add     x12, x0, x2
    cmp     x12, x11
    b.gt     .Linitrd_range
    mov     x13, x1               // write cursor
    mov     x14, x10              // read cursor
    mov     x15, x2               // remaining
.Linitrd_loop:
    cbz     x15, .Linitrd_done
    ldrb    w16, [x14], #1
    strb    w16, [x13], #1
    subs    x15, x15, #1
    b.ne    .Linitrd_loop
.Linitrd_done:
    mov     x0, x2
    ret
.Linitrd_bad_args:
    mov     x0, #0
    sub     x0, x0, #4
    ret
.Linitrd_range:
    mov     x0, #0
    sub     x0, x0, #3
    ret

// fs_stat_initrd: x0=base, x1=size
.global fs_stat_initrd
fs_stat_initrd:
    adr     x9, fs_handle
    ldr     x0, [x9, #FS_H_BASE]
    ldr     x1, [x9, #FS_H_SIZE]
    ret

// ----------------------------------------------------------------------------
// Linear-record backend (library; selected by future fs_mount_record).
// Header: [0..4) magic, [4..8) record_size, [8..16) record_count.
// Region = base + FS_HEADER_SIZE, size = record_count * record_size.
// ----------------------------------------------------------------------------
.global fs_open_record
fs_open_record:
    cbz     x0, .Lrec_open_args
    ldr     w9, [x0, #FS_HEADER_MAGIC_OFF]
    ldr     w10, =FS_MAGIC
    cmp     w9, w10
    b.ne    .Lrec_open_magic
    ldr     w10, [x0, #FS_HEADER_RECSIZE_OFF]
    cbz     w10, .Lrec_open_magic
    ldr     x11, [x0, #FS_HEADER_COUNT_OFF]
    cbz     x11, .Lrec_open_magic
    mul     x12, x11, x10
    add     x12, x12, #FS_HEADER_SIZE
    cmp     x12, x1
    b.ne    .Lrec_open_range
    // fill handle: base=x0+16, size=count*recsize, count, recsize
    adr     x8, fs_handle
    add     x13, x0, #FS_HEADER_SIZE
    str     x13, [x8, #FS_H_BASE]
    mul     x13, x11, x10
    str     x13, [x8, #FS_H_SIZE]
    str     x11, [x8, #FS_H_COUNT]
    str     x10, [x8, #FS_H_RECSIZE]
    mov     x0, #FS_ERR_OK
    ret
.Lrec_open_args:
    mov     x0, #0
    sub     x0, x0, #4
    ret
.Lrec_open_magic:
    mov     x0, #0
    sub     x0, x0, #2
    ret
.Lrec_open_range:
    mov     x0, #0
    sub     x0, x0, #3
    ret

// fs_read_record(x0=idx, x1=offset_in_record, x2=buf, x3=len)
.global fs_read_record
fs_read_record:
    cbz     x2, .Lrec_rd_args
    cbz     x3, .Lrec_rd_args
    adr     x9, fs_handle
    ldr     x10, [x9, #FS_H_COUNT]
    cmp     x0, x10
    b.hs    .Lrec_rd_range
    ldr     x10, [x9, #FS_H_RECSIZE]
    add     x11, x1, x3
    cmp     x11, x10
    b.gt    .Lrec_rd_range
    ldr     x12, [x9, #FS_H_BASE]
    mul     x13, x0, x10
    add     x14, x12, x13
    add     x14, x14, x1
    mov     x15, x2
    mov     x16, x3
.Lrec_rd_loop:
    cbz     x16, .Lrec_rd_done
    ldrb    w17, [x14], #1
    strb    w17, [x15], #1
    subs    x16, x16, #1
    b.ne    .Lrec_rd_loop
.Lrec_rd_done:
    mov     x0, x3
    ret
.Lrec_rd_args:
    mov     x0, #0
    sub     x0, x0, #4
    ret
.Lrec_rd_range:
    mov     x0, #0
    sub     x0, x0, #3
    ret
