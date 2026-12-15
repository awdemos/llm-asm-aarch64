; SPDX-License-Identifier: MIT
; SWM1 canonical request and response authentication. Pair is kept in
; wire order: src, dst, two boot IDs and the request counter.
sw_paths:
    cell '/swarm/status'
    cell '/swarm/msg'
    cell '/swarm/fault'
    cell '/swarm/patch'
sw_path:
    mov eax,[sw_route]
    shl eax,4
    lea rsi,[sw_paths]
    add rsi,rax
    ret
sw_pair_out:
    mov al,[sw_id]
    mov ah,[rbx]
    mov [sw_pair],ax
    mov rax,[sw_boot]
    bswap rax
    mov [sw_pair+2],rax
    mov rax,[rbx+16]
    bswap rax
    mov [sw_pair+10],rax
    mov rax,[rbx+56]
    bswap rax
    mov [sw_pair+18],rax
    ret
sw_sign_q:
    lea rdi,[sw_mac_in]
    put 'SWM1-Q'
    lea rsi,[sw_run]
    mov ecx,16
    rep movsb
    lea rsi,[sw_pair]
    mov ecx,26
    rep movsb
    mov eax,[sw_route]
    and eax,1
    inc eax
    stosb
    call sw_path
    mov r9,rdi
    inc rdi
.copy:
    lodsb
    test al,al
    jz .end
    stosb
    jmp .copy
.end:
    mov rax,rdi
    sub rax,r9
    dec eax
    mov [r9],al
    movzx eax,byte [sw_pair+1]
    call sw_address
    stosd
    mov ax,0x901f
    stosw
    call sw_sign_tail
    lea rsi,[sw_mac_in]
    mov rcx,rdi
    sub rcx,rsi
    push rdi
    lea r8,[sw_qhash]
    call slot_digest
    pop rdi
    jmp sw_sign
sw_sign_r:
    lea rdi,[sw_mac_in]
    put 'SWM1-R'
    lea rsi,[sw_qhash]
    mov ecx,4
    rep movsq
    mov eax,[sw_status]
    rol ax,8
    stosw
    call sw_sign_tail
sw_sign:
    lea rdx,[sw_mac_in]
    mov rcx,rdi
    sub rcx,rdx
    movzx eax,byte [rbx]
    dec eax
    shl eax,5
    lea rdi,[sw_keys]
    add rdi,rax
    mov esi,32
    lea r8,[sw_mac_out]
    call swarm_hmac
    lea rdi,[sw_tag_text]
    hexout sw_mac_out,16
    ret
sw_sign_tail:
    mov ecx,[sw_length]
    mov eax,ecx
    rol ax,8
    stosw
    mov rsi,[sw_body]
    rep movsb
    ret
sw_equal32:
    mov rax,[rsi]
    xor rax,[rdi]
%assign i 8
%rep 3
    mov rcx,[rsi+i]
    xor rcx,[rdi+i]
    or rax,rcx
%assign i i+8
%endrep
    ret
sw_x:
    put 'X-Swarm: '
    mov al,[sw_pair]
    add al,'0'
    stosb
    put '/'
    mov al,[sw_pair+1]
    add al,'0'
    stosb
    put '/'
    hexout sw_pair+2,8
    put '/'
    hexout sw_pair+10,8
    put '/'
    hexout sw_pair+18,8
    put 13,10
    ret
sw_content:
    put 'Content-Type: application/json',13,10,'Content-Length: '
    mov eax,[sw_length]
    call sw_decimal
    put 13,10
    ret
sw_request:
    mov eax,[rbp+L_ROUTE]
    mov [sw_route],eax
    call sw_pair_out
    call sw_sign_q
    lea rdi,[rbp+L_HASH]
    lea rsi,[sw_qhash]
    mov ecx,4
    rep movsq
    lea rdi,[sw_wire]
    test byte [sw_route],1
    jnz .post
    put 'GET '
    jmp .path
.post:
    put 'POST '
.path:
    call sw_path
    call sw_string
    put ' HTTP/1.1',13,10,'Host: 10.77.0.1'
    mov al,[rbx]
    add al,48
    stosb
    put ':8080',13,10,'Connection: close',13,10
    test byte [sw_route],1
    jz .auth
    call sw_content
.auth:
    call sw_x
    put 'Authorization: Bearer '
    call sw_append
    mov [rbp+L_TX],eax
    mov ecx,eax
    lea rdi,[rbp+L_REQUEST]
    lea rsi,[sw_wire]
    rep movsb
    mov eax,[rbp+L_TX]
    ret
sw_append:
    lea rsi,[sw_tag_text]
    mov ecx,4
    rep movsq
    put 13,10,13,10
    lea rdx,[sw_wire]
    mov rax,rdi
    sub rax,rdx
    cmp eax,512
    ja sw_counter_end
    mov ecx,[sw_length]
    add eax,ecx
    mov rsi,[sw_body]
    rep movsb
    ret

; Strict header order in v1. Only optional trailing spaces on Connection.
; Return zero on incomplete input, otherwise exact wire response length.
sw_dispatch:
    cmp esi,1280
    ja .large
    lea r15,[rdi+rsi]
    xor edx,edx
    mov rsi,rdi
    lea rax,[rdi+4]
.scan:
    cmp rax,r15
    ja .more
    mov rdx,rax
    sub rdx,rdi
    cmp edx,512
    ja .large
    cmp dword [rax-4],0x0a0d0a0d
    je .header
    inc rax
    jmp .scan
.more:
    cmp edx,512
    jae .large
    xor eax,eax
    ret
.header:
    mov [sw_body],rax
    mov dword [sw_length],0
    cmp byte [rsi],'G'
    jne .post
    expect 'GET /swarm/'
    mov dword [sw_route],STATUS_GET
    cmp rsi,r15
    jae .bad
    cmp byte [rsi],'s'
    jne .fault
    expect 'status'
    jmp .version
.fault:
    expect 'fault'
    mov dword [sw_route],FAULT_GET
    jmp .version
.post:
    expect 'POST /swarm/'
    mov dword [sw_route],MSG_POST
    cmp rsi,r15
    jae .bad
    cmp byte [rsi],'m'
    jne .patch
    expect 'msg'
    jmp .version
.patch:
    expect 'patch'
    mov dword [sw_route],PATCH_POST
.version:
    expect ' HTTP/1.1',13,10,'Host: 10.77.0.1'
    cmp rsi,r15
    jae .bad
    lodsb
    sub al,48
    cmp al,[sw_id]
    jne .bad
    expect ':8080',13,10,'Connection: close'
.ows:
    cmp rsi,r15
    jae .bad
    cmp byte [rsi],' '
    jne .line
    inc rsi
    jmp .ows
.line:
    expect 13,10
    test byte [sw_route],1
    jz .x
    expect 'Content-Type: '
    cmp rsi,r15
    jae .bad
    cmp byte [rsi],'a'
    jne .type
    expect 'application/json',13,10,'Content-Length: '
    call sw_parse_num
    jc .bad
    cmp rax,768
    ja .large
    mov [sw_length],eax
    expect 13,10
.x:
    expect 'X-Swarm: '
    cmp byte [rbx+1],LIVE
    je .source
    cmp byte [rbx+1],SEEN
    jne .unauth
.source:
    lea rax,[rsi+54]
    cmp rax,r15
    ja .bad
    lodsb
    sub al,48
    cmp al,1
    jb .bad
    cmp al,3
    ja .bad
    cmp al,[rbx]
    jne .unauth
    mov [sw_pair],al
    expect '/'
    lodsb
    sub al,48
    cmp al,[sw_id]
    jne .unauth
    mov [sw_pair+1],al
%assign i 2
%rep 3
    expect '/'
    lea rdi,[sw_pair+i]
    mov ecx,8
    call sw_unhex
    jc .bad
%assign i i+8
%endrep
    mov rax,[sw_pair+2]
    bswap rax
    cmp rax,[rbx+16]
    jne .unauth
    mov rax,[sw_pair+10]
    bswap rax
    cmp rax,[sw_boot]
    jne .unauth
    expect 13,10,'Authorization: Bearer '
    mov [sw_tag_in],rsi
    add rsi,32
    expect 13,10,13,10
    cmp rsi,[sw_body]
    jne .bad
    mov eax,[sw_length]
    add rax,rsi
    cmp rax,r15
    jb .bad
    ja .incomplete
    call sw_sign_q
    mov rsi,[sw_tag_in]
    lea rdi,[sw_tag_text]
    call sw_equal32
    jnz .unauth
    mov rax,[sw_pair+18]
    bswap rax
    test rax,rax
    jz .unauth
    cmp rax,[rbx+48]
    jb .unauth
    je .repeat
    mov [rbx+48],rax
    lea rsi,[sw_qhash]
    lea rdi,[rbx+96]
    mov ecx,4
    rep movsq
    cmp byte [sw_route],STATUS_GET
    jne .job
    call sw_status_body
    mov eax,200
    jmp .cache
.job:
    mov eax,409
    cmp byte [rbx+1],LIVE
    jne .cache
    cmp byte [sw_route],MSG_POST
    jne .incident
    call sw_message
    jmp .cache
.incident:
    call sw_repair_route
.cache:
    mov [sw_status],eax
    cmp eax,400
    jb .valid
    lea rdi,[sw_json]
    put '{}'
    call sw_json_done
.valid:
    call sw_cache_ptr
    mov eax,[sw_status]
    stosd
    mov eax,[sw_length]
    stosd
    mov ecx,eax
    mov rsi,[sw_body]
    rep movsb
    jmp .reply
.repeat:
    lea rdi,[rbx+96]
    lea rsi,[sw_qhash]
    call sw_equal32
    jnz .unauth
    call sw_cache_ptr
    mov eax,[rdi]
    mov [sw_status],eax
    mov eax,[rdi+4]
    mov [sw_length],eax
    add rdi,8
    mov [sw_body],rdi
.reply:
    call sw_sign_r
    lea rdi,[sw_wire]
    put 'HTTP/1.1 '
    mov eax,[sw_status]
    call sw_decimal
    put ' Swarm',13,10,'Connection: close',13,10
    call sw_content
    call sw_x
    put 'X-Swarm-Auth: '
    jmp sw_append
.incomplete:
    xor eax,eax
    ret
.type:
    mov eax,415
    jmp .plain
.large:
    mov eax,413
    jmp .plain
.unauth:
    mov eax,401
    jmp .plain
.bad:
    mov eax,400
.plain:
    push rax
    lea rdi,[sw_wire]
    put 'HTTP/1.1 '
    pop rax
    call sw_decimal
    put ' Error',13,10,'Connection: close',13,10,'Content-Length: 0',13,10,13,10
    lea rax,[sw_wire]
    sub rdi,rax
    mov eax,edi
    ret
sw_cache_ptr:
    movzx eax,byte [rbx]
    dec eax
    shl eax,10
    lea rdi,[sw_cache]
    add rdi,rax
    ret

sw_response:
    call sw_pair_out
    lea rdi,[sw_wire]
    call sw_x
    lea rsi,[rbp+L_RESPONSE]
    mov r15d,[rbp+L_RX]
    add r15,rsi
    expect 'HTTP/1.1 '
    call sw_parse_num
    jc .bad
    cmp rax,599
    ja .bad
    mov [sw_status],eax
    expect ' Swarm',13,10,'Connection: close',13,10
    expect 'Content-Type: application/json',13,10,'Content-Length: '
    call sw_parse_num
    jc .bad
    cmp rax,768
    ja .bad
    mov [sw_length],eax
    expect 13,10
    lea rdi,[sw_wire]
    mov ecx,65                       ; X-Swarm: (9) + 54 + CRLF
    call sw_match
    jc .bad
    expect 'X-Swarm-Auth: '
    mov [sw_tag_in],rsi
    add rsi,32
    expect 13,10,13,10
    mov [sw_body],rsi
    mov eax,[sw_length]
    add rsi,rax
    cmp rsi,r15
    jne .bad
    lea rdi,[sw_qhash]
    lea rsi,[rbp+L_HASH]
    mov ecx,4
    rep movsq
    call sw_sign_r
    mov rsi,[sw_tag_in]
    lea rdi,[sw_tag_text]
    call sw_equal32
    jnz .bad
    cmp dword [sw_status],400
    jae .ok
    cmp dword [rbp+L_ROUTE],STATUS_GET
    je sw_observe
    cmp dword [rbp+L_ROUTE],MSG_POST
    jne sw_repair_reply
    call sw_body_cursor
    expect '{"id":'
    call sw_parse_num
    jc .bad
    cmp rax,[rbp+L_OUT]
    jne .bad
    expect ',"queued":true}'
    cmp rsi,r15
    jne .bad
    inc qword [rbp+L_ACCEPT]
.ok:
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
