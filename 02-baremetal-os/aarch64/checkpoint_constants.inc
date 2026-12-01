// ============================================================================
// checkpoint_constants.inc — Checkpoint write-path constants (Option C)
// ============================================================================

// Slot arena layout
.equ CK_MAGIC,           0x4B4F51444D4C48   // "CKDLM H"-ish; exact value is arbitrary, keep consistent
.equ CK_VERSION,         1
.equ CK_SLOT_SIZE,       0x100000            // 1 MiB per slot
.equ CK_SLOT_COUNT,      8                   // live slots
.equ CK_SHADOW_SIZE,     0x100000            // shadow slot size
.equ CK_HDR_SIZE,        32

// Header field offsets (32 bytes total)
.equ CK_H_MAGIC,         0                   // u64
.equ CK_H_VERSION,       8                   // u32
.equ CK_H_SEQ,           12                  // u32
.equ CK_H_LENGTH,        16                  // u64
.equ CK_H_HASH,          24                  // u64 (FNV-1a over header minus hash + payload)

// Payload starts at CK_HDR_SIZE (32). Commit marker (u32 "OK1") is written LAST,
// at offset CK_HDR_SIZE + length.
.equ CK_MARKER_OK1,      0x314B4F4F           // "OK1" little-endian

// Error codes (returned in x0; 0 = ok)
.equ CK_OK,              0
.equ CK_ERR_RANGE,      -1                   // slot index out of range
.equ CK_ERR_MAGIC,      -2                   // wrong magic / torn header
.equ CK_ERR_HASH,       -3                   // checksum mismatch
.equ CK_ERR_MARKER,     -4                   // missing / wrong commit marker
.equ CK_ERR_LEN,        -5                   // payload too large / out of bounds
.equ CK_ERR_VERSION,    -6                   // unsupported version

// Audit block layout (24 bytes): attempts(0), failures(8), last_seq(16)
.equ CK_AUDIT_ATTEMPTS,  0
.equ CK_AUDIT_FAILURES,  8
.equ CK_AUDIT_LAST_SEQ,  16
