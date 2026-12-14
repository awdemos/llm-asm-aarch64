; SPDX-License-Identifier: MIT
reserve_align 64
slot_guard_a: resb 64
slot_a: resb SLOT_BYTES
             resb 64
slot_guard_b: resb 64
slot_b: resb SLOT_BYTES
             resb 64
active_bank: resq 1
slot_saved: resq 1
slot_slice_ms: resq 1
slot_busy: resb 1
slot_offset: resd 1
slot_vm_error: resd 1
slot_expected: resq 32
slot_hash: resb 32
sha256_pad: resb 128
sha256_use_ni: resb 1
