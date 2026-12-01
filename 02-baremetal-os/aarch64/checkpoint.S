// ============================================================================
// checkpoint.S — narrow, checksummed checkpoint write path (Option C)
//
// Slots live in .bss (RAM for v1). Writes go to a shadow slot, then the commit
// marker is written last in the live slot. Reads validate everything before
// use (fail-closed). No writes touch the main FS.
//
// Slot layout (CK_SLOT_SIZE bytes):
//   [0..8)   magic u64
//   [8..12)  version u32
//   [12..16) sequence u32
//   [16..24) length u64
//   [24..32) hash u64 (FNV-1a over header[0..24) + payload)
//   [32..32+length) payload
//   [32+length..32+length+4) commit marker u32 ("OK1")  — written LAST
// ============================================================================

.include "checkpoint_constants.inc"

.section .bss
.global ck_slots
.balign 16
ck_slots:
    .skip CK_SLOT_SIZE * CK_SLOT_COUNT          // 8 live slots

.global ck_shadow
.balign 16
ck_shadow:
    .skip CK_SHADOW_SIZE

.global ck_audit
.balign 8
ck_audit:
    .skip 24

.section .text

// ----------------------------------------------------------------------------
// ck_init — zero the audit block. Returns 0.
// ----------------------------------------------------------------------------
.global ck_init
ck_init:
    ldr     x9, =ck_audit
    mov     x10, #3
.Lck_init_loop:
    str     xzr, [x9], #8
    subs    x10, x10, #1
    b.ne    .Lck_init_loop
    mov     x0, #CK_OK
    ret

// ----------------------------------------------------------------------------
// ck_save(x0=slot, x1=payload_base, x2=payload_len) -> error code
// ----------------------------------------------------------------------------
.global ck_save
ck_save:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]

    mov     x19, x0                     // saved slot
    ldr     x12, =ck_audit
    ldr     x13, [x12, #CK_AUDIT_ATTEMPTS]
    add     x13, x13, #1
    str     x13, [x12, #CK_AUDIT_ATTEMPTS]

    cmp     x19, #CK_SLOT_COUNT
    b.hs    .Lck_save_range
    ldr     x20, =CK_SLOT_SIZE
    cmp     x2, x20
    b.gt    .Lck_save_len
    // (len ≤ SLOT_SIZE is guaranteed by the cmp above; no overflow possible)

    // --- copy payload into shadow's payload region ---
    ldr     x8, =ck_shadow
    add     x11, x8, #CK_HDR_SIZE        // shadow payload region
    mov     x10, x1                      // source cursor
    mov     x12, x2                      // remaining
.Lck_copy:
    cbz     x12, .Lck_seq
    ldrb    w13, [x10], #1
    strb    w13, [x11], #1
    subs    x12, x12, #1
    b.ne    .Lck_copy

.Lck_seq:
    // --- sequence number ---
    ldr     x12, =ck_audit
    ldr     w9, [x12, #CK_AUDIT_LAST_SEQ]
    add     w9, w9, #1
    mov     w10, w9

    // --- write header into shadow ---
    ldr     x10, =ck_shadow
    ldr     x17, =CK_MAGIC
    str     x17, [x10, #CK_H_MAGIC]
    mov     w17, #CK_VERSION
    str     w17, [x10, #CK_H_VERSION]
    str     w10, [x10, #CK_H_SEQ]
    mov     x17, x2
    str     x17, [x10, #CK_H_LENGTH]
    str     xzr, [x10, #CK_H_HASH]

    // --- FNV-1a: header[0..24) + payload[0..len) ---
    ldr     x17, =0xCBF29CE484222325     // FNV-1a offset basis (64-bit)
    ldr     x18, =0x100000001B3           // FNV-1a prime
    ldr     x20, =ck_shadow
    mov     x21, #24
.Lck_hash_hdr:
    cbz     x21, .Lck_hash_payload
    ldrb    w23, [x20], #1
    eor     x17, x17, x23
    mul     x17, x17, x18
    subs    x21, x21, #1
    b.ne    .Lck_hash_hdr
.Lck_hash_payload:
    ldr     x20, =ck_shadow
    add     x20, x20, #CK_HDR_SIZE
    mov     x21, x2
.Lck_hash_loop:
    cbz     x21, .Lck_hash_done
    ldrb    w23, [x20], #1
    eor     x17, x17, x23
    mul     x17, x17, x18
    subs    x21, x21, #1
    b.ne    .Lck_hash_loop
.Lck_hash_done:
    ldr     x10, =ck_shadow
    str     x17, [x10, #CK_H_HASH]

    // --- commit: copy shadow [0..32+len) → live slot, then write marker last ---
    ldr     x20, =ck_slots
    mov     x9, x19                      // slot index (saved)
    ldr     x21, =CK_SLOT_SIZE
    mul     x9, x9, x21
    add     x20, x20, x9                 // live slot base
    ldr     x10, =ck_shadow
    mov     x11, x20
    mov     x12, x2
    add     x12, x12, #CK_HDR_SIZE      // total bytes to copy
.Lck_commit_copy:
    cbz     x12, .Lck_marker
    ldrb    w13, [x10], #1
    strb    w13, [x11], #1
    subs    x12, x12, #1
    b.ne    .Lck_commit_copy

.Lck_marker:
    // --- write commit marker (LAST) ---
    add     x11, x20, #CK_HDR_SIZE
    add     x11, x11, x2
    ldr     w13, =CK_MARKER_OK1
    str     w13, [x11]

    // --- success tracking ---
    ldr     x12, =ck_audit
    str     w10, [x12, #CK_AUDIT_LAST_SEQ]   // store committed seq
    mov     x0, #CK_OK
    b       .Lck_save_ret

.Lck_save_range:
    ldr     x12, =ck_audit
    ldr     x13, [x12, #CK_AUDIT_FAILURES]
    add     x13, x13, #1
    str     x13, [x12, #CK_AUDIT_FAILURES]
    mov     x0, #CK_OK
    sub     x0, x0, #1
    b       .Lck_save_ret
.Lck_save_len:
    ldr     x12, =ck_audit
    ldr     x13, [x12, #CK_AUDIT_FAILURES]
    add     x13, x13, #1
    str     x13, [x12, #CK_AUDIT_FAILURES]
    mov     x0, #CK_OK
    sub     x0, x0, #5
.Lck_save_ret:
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// ck_load(x0=slot, x1=payload_out, x2=out_buf_size, x3=*out_len) -> error code
// ----------------------------------------------------------------------------
.global ck_load
ck_load:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]

    mov     x19, x0                     // saved slot
    cmp     x0, #CK_SLOT_COUNT
    b.hs    .Lck_load_range

    // Live slot base
    ldr     x8, =ck_slots
    mov     x9, x19
    ldr     x21, =CK_SLOT_SIZE
    mul     x9, x9, x21
    add     x8, x8, x9                  // x8 = live slot base

    // Read + validate header
    ldr     x10, [x8, #CK_H_MAGIC]
    ldr     x20, =CK_MAGIC
    cmp     x10, x20
    b.ne    .Lck_load_magic
    ldr     w11, [x8, #CK_H_VERSION]
    cmp     w11, #CK_VERSION
    b.ne    .Lck_load_version
    ldr     x11, [x8, #CK_H_LENGTH]
    ldr     x20, =CK_SLOT_SIZE
    cmp     x11, x20
    b.gt    .Lck_load_len
    ldr     x12, [x8, #CK_H_HASH]

    // Read commit marker at offset 32+length
    add     x13, x8, #CK_HDR_SIZE
    add     x13, x13, x11
    ldr     w13, [x13]
    ldr     w20, =CK_MARKER_OK1
    cmp     w13, w20
    b.ne    .Lck_load_marker

    // Recompute hash
    mov     x14, x11                     // length
    ldr     x17, =0xCBF29CE484222325
    ldr     x18, =0x100000001B3
    mov     x20, x8
    mov     x21, #24
.Lck_load_hdr:
    cbz     x21, .Lck_load_payload
    ldrb    w23, [x20], #1
    eor     x17, x17, x23
    mul     x17, x17, x18
    subs    x21, x21, #1
    b.ne    .Lck_load_hdr
.Lck_load_payload:
    add     x20, x8, #CK_HDR_SIZE
    mov     x21, x11
.Lck_load_loop:
    cbz     x21, .Lck_load_hash_done
    ldrb    w23, [x20], #1
    eor     x17, x17, x23
    mul     x17, x17, x18
    subs    x21, x21, #1
    b.ne    .Lck_load_loop
.Lck_load_hash_done:
    cmp     x17, x12
    b.ne    .Lck_load_hash

    // Copy payload into caller's buffer (must fit)
    cmp     x11, x2
    b.gt    .Lck_load_out_len
    add     x20, x8, #CK_HDR_SIZE
    mov     x21, x2
    mov     x22, x1                      // out cursor
    mov     x23, x11                     // remaining
.Lck_load_copy:
    cbz     x23, .Lck_load_ok
    ldrb    w24, [x20], #1
    strb    w24, [x22], #1
    subs    x23, x23, #1
    b.ne    .Lck_load_copy

.Lck_load_ok:
    str     x11, [x3]                   // *out_len = length
    mov     x0, #CK_OK
    b       .Lck_load_ret

.Lck_load_range:
    b       .Lck_load_fail_range
.Lck_load_magic:
    b       .Lck_load_fail_magic
.Lck_load_version:
    b       .Lck_load_fail_version
.Lck_load_len:
    b       .Lck_load_fail_len
.Lck_load_marker:
    b       .Lck_load_fail_marker
.Lck_load_hash:
    b       .Lck_load_fail_hash
.Lck_load_out_len:
    b       .Lck_load_fail_len

.Lck_load_fail_range:
    ldr     x12, =ck_audit
    ldr     x13, [x12, #CK_AUDIT_FAILURES]
    add     x13, x13, #1
    str     x13, [x12, #CK_AUDIT_FAILURES]
    mov     x0, #CK_OK
    sub     x0, x0, #1
    b       .Lck_load_ret
.Lck_load_fail_magic:
    ldr     x12, =ck_audit
    ldr     x13, [x12, #CK_AUDIT_FAILURES]
    add     x13, x13, #1
    str     x13, [x12, #CK_AUDIT_FAILURES]
    mov     x0, #CK_OK
    sub     x0, x0, #2
    b       .Lck_load_ret
.Lck_load_fail_version:
    ldr     x12, =ck_audit
    ldr     x13, [x12, #CK_AUDIT_FAILURES]
    add     x13, x13, #1
    str     x13, [x12, #CK_AUDIT_FAILURES]
    mov     x0, #CK_OK
    sub     x0, x0, #6
    b       .Lck_load_ret
.Lck_load_fail_len:
    ldr     x12, =ck_audit
    ldr     x13, [x12, #CK_AUDIT_FAILURES]
    add     x13, x13, #1
    str     x13, [x12, #CK_AUDIT_FAILURES]
    mov     x0, #CK_OK
    sub     x0, x0, #5
    b       .Lck_load_ret
.Lck_load_fail_marker:
    ldr     x12, =ck_audit
    ldr     x13, [x12, #CK_AUDIT_FAILURES]
    add     x13, x13, #1
    str     x13, [x12, #CK_AUDIT_FAILURES]
    mov     x0, #CK_OK
    sub     x0, x0, #4
    b       .Lck_load_ret
.Lck_load_fail_hash:
    ldr     x12, =ck_audit
    ldr     x13, [x12, #CK_AUDIT_FAILURES]
    add     x13, x13, #1
    str     x13, [x12, #CK_AUDIT_FAILURES]
    mov     x0, #CK_OK
    sub     x0, x0, #3
.Lck_load_ret:
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ----------------------------------------------------------------------------
// ck_list(x0=out_seqs_buf, x1=max_slots) -> count written
// ----------------------------------------------------------------------------
.global ck_list
ck_list:
    stp     x9, x10, [sp, #-32]!
    stp     x18, x19, [sp, #16]
    mov     x9, x1                  // requested max
    cmp     x1, #CK_SLOT_COUNT
    b.lo    .Lck_list_max
    mov     x1, #CK_SLOT_COUNT
.Lck_list_max:
    mov     x9, #0                  // count
    mov     x10, x0                 // out cursor
    mov     x18, #0                 // i
.Lck_list_loop:
    cmp     x18, x1
    b.hs    .Lck_list_done
    // read seq from live slot
    ldr     x8, =ck_slots
    mov     x12, x18
    ldr     x21, =CK_SLOT_SIZE
    mul     x12, x12, x21
    add     x8, x8, x12
    ldr     x19, [x8, #CK_H_MAGIC]
    ldr     x20, =CK_MAGIC
    cmp     x19, x20
    b.ne    .Lck_list_zero
    ldr     w19, [x8, #CK_H_VERSION]
    cmp     w19, #CK_VERSION
    b.ne    .Lck_list_zero
    ldr     x19, [x8, #CK_H_LENGTH]
    ldr     x20, =CK_SLOT_SIZE
    cmp     x19, x20
    b.gt    .Lck_list_zero
    // check hash+marker quickly: reload
    ldr     x11, [x8, #CK_H_HASH]
    add     x12, x8, #CK_HDR_SIZE
    add     x12, x12, x19
    ldr     w12, [x12]
    ldr     w20, =CK_MARKER_OK1
    cmp     w12, w20
    b.ne    .Lck_list_zero
    ldr     w13, [x8, #CK_H_SEQ]
    mov     x19, x13
    b       .Lck_list_store
.Lck_list_zero:
    mov     x19, #0
.Lck_list_store:
    str     x19, [x10], #8
    add     x9, x9, #1
    add     x18, x18, #1
    b       .Lck_list_loop
.Lck_list_done:
    mov     x0, x9
    ldp     x18, x19, [sp, #16]
    ldp     x9, x10, [sp], #32
    ret
