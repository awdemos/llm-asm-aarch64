// ============================================================================
// fs_constants.inc — FS-neutral read-only filesystem constants
// ============================================================================

// --- Linear-record FS header layout (16 bytes) ---
.equ FS_MAGIC,           0x464E4C4D   // "FNLMS"

// header: [0..4)   u32 magic
//         [4..8)   u32 record_size
//         [8..16)  u64 record_count
.equ FS_HEADER_MAGIC_OFF, 0
.equ FS_HEADER_RECSIZE_OFF, 4
.equ FS_HEADER_COUNT_OFF, 8
.equ FS_HEADER_SIZE,     16

// --- Error codes (returned in x0; 0 = success) ---
.equ FS_ERR_OK,            0
.equ FS_ERR_NO_FS,         -1    // no backing store / empty initrd
.equ FS_ERR_BAD_MAGIC,     -2    // record FS header magic mismatch
.equ FS_ERR_RANGE,         -3    // out-of-range read / bad record index
.equ FS_ERR_BAD_ARGS,      -4    // null pointer, zero length, etc.
.equ FS_ERR_NO_SUCH_BACKEND, -5

// --- Handle struct offsets (32 bytes) ---
.equ FS_H_BASE,           0      // u64 base of record region (or initrd blob)
.equ FS_H_SIZE,           8      // u64 total bytes of record region
.equ FS_H_COUNT,          16     // u64 record count (linear-record FS)
.equ FS_H_RECSIZE,        24     // u64 record size (linear-record FS)
.equ FS_HANDLE_SIZE,      32
