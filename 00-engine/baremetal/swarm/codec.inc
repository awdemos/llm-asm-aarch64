; SPDX-License-Identifier: MIT
; Fixed-schema codec. Output RDI, input [RSI,R15). No parser state on
; the application stack. Literals live in the same RIP-relative section.
%macro put 1-*
    jmp short %%copy
%%val: db %1
%rep %0-1
    %rotate 1
    db %1
%endrep
%%copy:
    lea rsi,[%%val]
    mov ecx,%%copy-%%val
    rep movsb
%endmacro
%macro expect 1-*
    jmp short %%match
%%val: db %1
%rep %0-1
    %rotate 1
    db %1
%endrep
%%match:
    lea rdi,[%%val]
    mov ecx,%%match-%%val
    call sw_match
    jc .bad
%endmacro
%macro number 1
    mov rax,%1
    call sw_decimal
%endmacro
%macro read_num 1
    call sw_parse_num
    jc .bad
    mov %1,rax
%endmacro
%macro hexout 2
    lea rsi,[%1]
    mov ecx,%2
    call sw_hex
%endmacro
sw_match:
    lea rax,[rsi+rcx]
    cmp r15,rax
    jb .out
    repe cmpsb
    je .ok
    stc
.out:
    ret
.ok:
    clc
    ret
sw_decimal:
    xor ecx,ecx
    mov r8d,10
.digit:
    xor edx,edx
    div r8
    add dl,48
    push rdx
    inc ecx
    test rax,rax
    jnz .digit
.emit:
    pop rax
    stosb
    loop .emit
    ret
sw_parse_num:
    xor eax,eax
    mov r8d,10
    mov r9,rsi
.next:
    cmp rsi,r15
    jae .done
    movzx ecx,byte [rsi]
    sub ecx,48
    cmp ecx,9
    ja .done
    mul r8
    jc .out
    add rax,rcx
    jc .out
    inc rsi
    test rax,rax
    jnz .next
.done:
    cmp r9,rsi
    cmc
.out:
    ret
sw_hex:
    lea r8,[sw_digits]
.next:
    lodsb
    movzx edx,al
    and edx,15
    shr al,4
    movzx eax,al
    mov al,[r8+rax]
    stosb
    mov al,[r8+rdx]
    stosb
    loop .next
    ret
sw_digits: db '0123456789abcdef'
sw_unhex:
    xor edx,edx
    add ecx,ecx
.next:
    cmp rsi,r15
    jae .bad
    lodsb
    sub al,'0'
    cmp al,9
    jbe .ok
    sub al,'a'-'0'
    cmp al,5
    ja .bad
    add al,10
.ok:
    shl dl,4
    or dl,al
    test cl,1
    jz .half
    mov al,dl
    stosb
.half:
    loop .next
    clc
    ret
.bad:
    stc
    ret

sw_crc_text:
    bswap eax
    push rax
    mov rsi,rsp
    mov ecx,4
    call sw_hex
    pop rax
    ret

%macro cell 1
%%here: db %1,0
    times 16-($-%%here) db 0
%endmacro
sw_roles:
    cell 'local'
    cell 'doctor'
    cell 'witness'
    cell 'owner'
sw_states:
    cell 'BOOT'
    cell 'HEALTHY'
    cell 'FAULT'
    cell 'PATCHING'
    cell 'HEALED'
    cell 'FAILED'
    cell 'DRAIN'
sw_kinds:
    cell 'ask'
    cell 'reply'
    cell 'note'
    cell 'sos'
    cell 'result'
    cell 'patch'
    cell 'fault'
    cell 'status'
; table in RDX, zero-based index in EAX
sw_cell_text:
    shl eax,4
    lea rsi,[rdx+rax]
sw_string:
    lodsb
    test al,al
    jz .out
    stosb
    jmp sw_string
.out:
    ret
; RDX table, ECX number of entries, leaves quote for schema
sw_enum:
    xor eax,eax
.next:
    xor r8d,r8d
.char:
    lea r9,[rsi+r8]
    cmp r9,r15
    jae .bad
    mov r10b,[rdx+r8]
    test r10b,r10b
    jz .quote
    cmp r10b,[r9]
    jne .advance
    inc r8d
    jmp .char
.quote:
    cmp byte [r9],34
    jne .advance
    mov rsi,r9
    clc
    ret
.advance:
    add rdx,16
    inc eax
    loop .next
.bad:
    stc
    ret
sw_json_done:
    lea rax,[sw_json]
    sub rdi,rax
    cmp rdi,768
    ja sw_counter_end
    mov [sw_length],edi
    mov [sw_body],rax
    mov eax,1
    ret
sw_body_cursor:
    mov rsi,[sw_body]
    mov r15d,[sw_length]
    add r15,rsi
    ret
