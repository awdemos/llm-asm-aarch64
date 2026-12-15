; SPDX-License-Identifier: MIT
; GA102 (10de:2204), BAR0 + 0x20460. Accept only the upper field
; observed with the host driver and the guest GSP on this board.
; The legacy bit-29 predicate rejects those samples. No fallback.
; EAX = original register, returns integer degrees C in EAX.
%macro sw_ga102_die 0
    cmp eax,-1
    je sw_bad_therm_read
    mov edx,eax
    and edx,0xfffe0000
    cmp edx,0xc0000000
    jne sw_bad_therm_valid
    and eax,0x1fff8
    shr eax,8
    test eax,eax
    jz sw_bad_therm_zero
    cmp eax,88
    jae sw_bad_therm_limit
%endmacro
