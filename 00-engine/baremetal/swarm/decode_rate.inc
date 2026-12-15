; SPDX-License-Identifier: MIT
; RDI = elapsed TSC ticks in this decode_step, RSI = TSC ticks/ms.
; Accepted MTP tokens can be dequeued without a GPU launch. Count each
; token once and divide by the sum of the last 32 decode intervals.
; Prefill, display, serial and the gap between prompts are excluded.
sw_decode_rate:
    mov ecx,[sw_interval_index]
    lea rdx,[sw_intervals]
    mov [rdx+rcx*8],rdi
    inc ecx
    and ecx,31
    mov [sw_interval_index],ecx
    mov ecx,[sw_interval_count]
    cmp ecx,32
    je .full
    inc ecx
    mov [sw_interval_count],ecx
.full:
    imul rax,rsi,10000
    imul rax,rcx
    xor edi,edi
.sum:
    add rdi,[rdx+rcx*8-8]
    dec ecx
    jnz .sum
    xor edx,edx
    div rdi
    ret
