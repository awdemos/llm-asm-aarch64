; SPDX-License-Identifier: MIT
; RSI, ECX = exact response bytes through EOS (excluding EOS).
; Strip outer ASCII whitespace only. Never invent or fix an expression.
sw_extract:
    mov byte [sw_doc_expr],0
    mov byte [sw_refused],1
.left:
    test ecx,ecx
    jz .out
    mov al,[rsi]
    call .ws
    jne .right
    inc rsi
    dec ecx
    jmp .left
.right:
    mov al,[rsi+rcx-1]
    call .ws
    jne .span
    dec ecx
    jmp .right
.span:
    cmp ecx,64
    ja .long
    xor edx,edx
.check:
    mov al,[rsi+rdx]
    cmp al,'x'
    je .ok
    cmp al,' '
    je .ok
    cmp al,'('
    jb .out
    cmp al,'*'
    jbe .ok
    cmp al,'/'
    jb .out
    cmp al,'9'
    ja .out
.ok:
    inc edx
    cmp edx,ecx
    jb .check
    lea rdi,[sw_doc_expr]
    rep movsb
    mov byte [rdi],0
    mov byte [sw_refused],0
.out:
    ret
.long:
    mov byte [sw_refused],2
    ret
.ws:
    cmp al,32
    je .ret
    sub al,9
    cmp al,4
    ja .nonspace
    xor eax,eax
.ret:
    ret
.nonspace:
    or al,1
    ret
