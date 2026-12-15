; SPDX-License-Identifier: MIT
; RSI, ECX = exact response bytes through EOS (excluding EOS).
; Strip outer ASCII whitespace only. Never invent or fix an expression.
sw_extract:
    mov byte [sw_doc_expr],0
    mov byte [sw_refused],1
    ; Only the live prompt permits prose. Consume one line-initial
    ; PATCH: marker or leave the whole response for the usual parser.
    cmp byte [sw_cfg+7],4
    jne .left
    xor edx,edx
.scan:
    lea eax,[rdx+6]
    cmp eax,ecx
    ja .left
    cmp dword [rsi+rdx],'PATC'
    jne .advance
    cmp word [rsi+rdx+4],'H:'
    jne .advance
    test edx,edx
    jz .found
    cmp byte [rsi+rdx-1],10
    jne .out
.found:
    add rsi,rax
    sub ecx,eax
    jmp .left
.advance:
    inc edx
    jmp .scan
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
