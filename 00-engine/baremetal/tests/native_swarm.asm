; SPDX-License-Identifier: MIT
bits 64
default rel
%define SLOT_NATIVE
global slot_seed, slot_replace, slot_sample, slot_rollback
global active_bank, slot_inject, slot_vm_error, slot_offset
section .text
%include "os/tiny_c.inc"
%include "crc32.inc"
%include "load/sha256.inc"
%include "load/sha256_data.inc"
%include "swarm/slot_tps.inc"
tc_os_call:
    ud2
slot_corrupt:
    movzx eax,byte [slot_inject]
    cmp eax,3
    jne .next
    inc byte [r15-1]
.next:
    cmp eax,4
    jne .ops
    inc byte [r15+SLOT_BYTES]
.ops:
    cmp eax,5
    jb .out
    sub eax,5
    mov [r15+32],eax
.out:
    ret
section .bss align=64
%imacro reserve_align 1
    alignb %1
%endmacro
slot_inject: resb 1
%include "os/tiny_c_state.inc"
%include "swarm/slot_state.inc"
