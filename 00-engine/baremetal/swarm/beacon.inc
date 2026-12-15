; SPDX-License-Identifier: MIT
%define SW_PORT 41435
%define SEEN 1
%define STALE 2
%define OFFLINE 3
%define REJOIN_REQUIRED 4

; RSI points at first 64 bytes. Compute tag in private scratch.
sw_tag:
    lea rdi,[sw_auth]
    mov dword [rdi],'SWM1'
    mov word [rdi+4],'-B'
    add rdi,6
    mov ecx,8
    rep movsq
    lea rdi,[sw_key]
    mov esi,32
    lea rdx,[sw_auth]
    mov ecx,70
    lea r8,[sw_digest]
    jmp swarm_hmac

sw_beacon:
    lea rdi,[sw_tx]
    mov dword [rdi],'SWM1'
    mov word [rdi+4],0x101
    mov al,[sw_id]
    mov [rdi+6],al
    mov byte [rdi+7],1
    mov word [rdi+52],0
    cmp byte [sw_fault],0
    je .normal
    mov byte [rdi+5],2
    mov byte [rdi+7],2
    mov word [rdi+52],101 << 8
.normal:
%ifndef SLOT_NATIVE
    mov al,[sw_health]
    mov [rdi+7],al
    mov ax,[sw_code]
    rol ax,8
    mov [rdi+52],ax
%endif
    lea rsi,[sw_run]
    add rdi,8
    movsq
    movsq
    mov rax,[sw_boot]
    bswap rax
    stosq
    mov rax,[sw_seq]
    inc rax
    jz .closed
    bswap rax
    stosq
    mov eax,[net_ip]
    stosd
    lea rsi,[net_mac]
    movsd
    movsw
    mov word [rdi],0x901f
    mov word [rdi+4],0x0800
    mov rdx,[active_bank]
    test rdx,rdx
    jz .sign
    mov word [rdi+4],0x0c00
    mov eax,[rdx+S_GEN]
    bswap eax
    mov [rdi+6],eax
    mov eax,[rdx+S_CRC]
    bswap eax
    mov [rdi+10],eax
.sign:
%ifdef SWARM_HW
    and byte [rdi+5],4
    or byte [rdi+5],1
    cmp byte [sw_infer],0
    je .idle
    or byte [rdi+5],2
.idle:
%endif
    lea rsi,[sw_tx]
    call sw_tag
    lea rsi,[sw_digest]
    lea rdi,[sw_tx+64]
    movsq
    movsq
    mov edi,-1
    mov esi,SW_PORT
    mov edx,SW_PORT
    lea rcx,[sw_tx]
    mov r8d,80
    lea r9,[k_eth_bcast]
    call net_udp_send
    test eax,eax
    jz .out
    inc qword [sw_seq]
    call net_now_ms
    add rax,1000
    mov [sw_next],rax
.out:
    ret
.closed:
    mov byte [net_up],0
    ret

; Called before DHCP. R12 holds Ethernet header throughout net_ipv4_rx.
sw_udp:
    inc qword [sw_reject]
    cmp r9d,SW_PORT
    jne .out
    cmp r8d,SW_PORT
    jne .out
    cmp esi,-1
    jne .out
    cmp ecx,88
    jne .out
    cmp eax,88
    jne .out
    cmp word [rdx+6],0
    je .out
    cmp dword [net_rx_cur_len],122
    jne .out
    cmp dword [r12],-1
    jne .out
    cmp word [r12+4],-1
    jne .out
    cmp byte [r12+14],0x45
    jne .out
    cmp byte [r12+22],64
    jne .out
    push rbx
    push r13
    push r14
    lea rbx,[rdx+8]
    mov rcx,rdx
    mov dl,17
    mov r8d,88
    call net_pseudo_cksum
    test ax,ax
    jnz .bad
    cmp dword [rbx],'SWM1'
    jne .bad
    cmp byte [rbx+4],1
    jne .bad
    movzx eax,byte [rbx+6]
    cmp al,[sw_id]
    je .bad
    lea ecx,[rax-1]
    cmp ecx,2
    ja .bad
    movzx edx,byte [sw_mask]
    bt edx,ecx
    jnc .bad
    shl ecx,7
    lea r13,[peer_table]
    add r13,rcx
    cmp byte [rbx+5],1
    je .kind
    cmp byte [rbx+5],2
    jne .reject
    cmp al,3
    jne .reject
    cmp byte [rbx+7],2
    jne .reject
.kind:
    cmp byte [rbx+7],6
    ja .reject
    cmp word [rbx+50],0x901f
    jne .reject
    test word [rbx+54],0xf0ff
    jnz .reject
    test byte [rbx+55],4
    jnz .slot
    cmp qword [rbx+56],0
    jne .reject
    jmp .address
.slot:
    cmp al,3
    jne .reject
    cmp dword [rbx+56],0
    je .reject
.address:
    cmp dword [rbx+44],0x00575302
    jne .reject
    cmp byte [rbx+48],0
    jne .reject
    cmp [rbx+49],al
    jne .reject
    call sw_address
    cmp eax,[rbx+40]
    jne .reject
    cmp eax,[r12+26]
    jne .reject
    lea rsi,[rbx+44]
    lea rdi,[r12+6]
    mov ecx,6
    repe cmpsb
    jne .reject
    lea rsi,[sw_run]
    lea rdi,[rbx+8]
    mov ecx,2
    repe cmpsq
    jne .reject
    mov rsi,rbx
    call sw_tag
    mov rax,[sw_digest]
    mov rcx,[sw_digest+8]
    xor rax,[rbx+64]
    xor rcx,[rbx+72]
    or rax,rcx
    jnz .reject
    mov rdx,[rbx+24]
    bswap rdx
    test rdx,rdx
    jz .reject
    cmp rdx,[sw_boot]
    je .reject
    mov r14,[rbx+32]
    bswap r14
    test r14,r14
    jz .reject
    cmp byte [r13+1],REJOIN_REQUIRED
    je .reject
    cmp qword [r13+16],0
    je .accept
    cmp [r13+16],rdx
    jne .rejoin
    mov rax,[r13+24]
    cmp r14,rax
    jbe .reject
    inc rax
    neg rax
    add rax,r14
    add [sw_gap],rax
.accept:
    mov [r13+16],rdx
    mov [r13+24],r14
    mov al,[rbx+6]
    mov [r13],al
    cmp byte [r13+1],5               ; LIVE only by signed HTTP
    jne .seen
    ; Beacons may expedite a signed observation but never replace it.
    cmp al,3
    jne .timestamp
    mov al,[rbx+7]
    cmp al,[r13+3]
    je .timestamp
    mov [r13+3],al
    mov qword [r13+80],0
    jmp .timestamp
.seen:
    mov byte [r13+1],SEEN
    mov al,[rbx+7]
    mov [r13+2],al
    lea rsi,[rbx+40]
    lea rdi,[r13+4]
    movsq
    movsw
    mov word [r13+14],8080
    mov eax,[rbx+56]
    bswap eax
    mov [r13+64],eax
    mov eax,[rbx+60]
    bswap eax
    mov [r13+68],eax
    mov ax,[rbx+52]
    rol ax,8
    mov [r13+72],ax
    mov ax,[rbx+54]
    rol ax,8
    mov [r13+74],ax
.timestamp:
    call net_now_ms
    mov [r13+32],rax
    dec qword [sw_reject]
    inc qword [sw_accept]
    jmp .bad
.rejoin:
    mov byte [r13+1],REJOIN_REQUIRED
.reject:
    inc dword [r13+76]
.bad:
    pop r14
    pop r13
    pop rbx
.out:
    ret
