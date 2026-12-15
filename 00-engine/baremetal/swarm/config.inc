; SPDX-License-Identifier: MIT
; Read-only QEMU fw_cfg file, private tmpfs on the host.
; SWC2, id, participant mask (bit id-1), demo_fault, mode, run[16],
; group key[32], pair keys[3][32] indexed by ID-1 (zero for self/absent).
; byte 7: 0 discovery, 1 polling, 2 chat CI, 3 armed demo (owner only).
; byte 152 selects a CI scenario, never used as an authorization.
sw_name: db 'opt/swarm',0
sw_config:
    mov dx,0x510
    mov ax,0x19
    out dx,ax
    inc dx
    lea rdi,[sw_dirent]
    mov ecx,4
    rep insb
    mov ebx,[sw_dirent]
    bswap ebx
    cmp ebx,512
    ja .fail
    xor r8d,r8d
.entry:
    test ebx,ebx
    jz .done
    dec ebx
    lea rdi,[sw_dirent]
    mov ecx,64
    rep insb
    lea rdi,[sw_dirent+8]
    lea rsi,[sw_name]
    mov ecx,10
    repe cmpsb
    jne .entry
    test r8d,r8d
    jnz .fail
    cmp dword [sw_dirent],153 << 24
    jne .fail
    mov r8w,[sw_dirent+4]
    jmp .entry
.done:
    test r8d,r8d
    jz .fail
    mov eax,r8d
    rol ax,8
    dec dx
    out dx,ax
    inc dx
    lea rdi,[sw_cfg]
    mov ecx,153
    rep insb
.fail:
    ret

; EAX = node ID -> EAX = NBO IPv4
sw_address:
    add eax,10
    shl eax,24
    or eax,0x4d0a
    ret

sw_static:
    cmp dword [net_pci_id],0x100e8086
    jne .fail
    cmp dword [sw_cfg],'SWC2'
    jne .fail
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
%ifdef SWARM_CINEMA
    jne .fail
%endif
%else
    cmp byte [sw_cfg+7],3
%endif
    ja .fail
%ifndef SWARM_CI
    cmp byte [sw_cfg+7],2
    je .fail
    cmp byte [sw_case],0
    jne .fail
%endif
    cmp byte [sw_cfg+6],1
    ja .fail
    movzx eax,byte [sw_cfg+4]
    lea ecx,[rax-1]
    cmp ecx,2
    ja .fail
    mov [sw_id],al
    cmp dword [net_mac],0x00575302
    jne .fail
    cmp byte [net_mac+4],0
    jne .fail
    cmp byte [net_mac+5],al
    jne .fail
    movzx edx,byte [sw_cfg+5]
    cmp dl,5
    je .pair
    cmp dl,7
    jne .fail
.pair:
    bt edx,ecx
    jnc .fail
    mov [sw_mask],dl
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .legacy
    cmp dl,7
    jne .fail
    cmp al,3
    sete cl
    cmp cl,[sw_cfg+6]
    jne .fail
.legacy:
%endif
    cmp byte [sw_cfg+7],3
    jne .keys
    cmp al,3
    jne .fail
.keys:
    lea rdi,[sw_keys]
    xor ecx,ecx
.key:
    mov r8,[rdi]
    or r8,[rdi+8]
    or r8,[rdi+16]
    or r8,[rdi+24]
    bt edx,ecx
    jnc .absent
    lea r9d,[rcx+1]
    cmp eax,r9d
    je .absent
    test r8,r8
    jz .fail
    jmp .advance
.absent:
    test r8,r8
    jnz .fail
.advance:
    add rdi,32
    inc ecx
    cmp ecx,3
    jb .key
    call sw_address
    mov [sw_ip],eax
    mov rax,[sw_run]
    or rax,[sw_run+8]
    jz .fail
    mov rax,[sw_key]
    or rax,[sw_key+8]
    or rax,[sw_key+16]
    or rax,[sw_key+24]
    jz .fail
    cmp byte [sw_conflict],0         ; includes failed PM calibration
    jne .fail
    mov eax,1
    cpuid
    bt ecx,30
    jnc .fail
    rdrand rax
    jnc .fail
    test rax,rax
    jz .fail
    mov [sw_boot],rax
    mov dword [net_mask],0xffffff
    mov byte [dhcp_state],0
    lea rdi,[net_arp_table]
    xor ecx,ecx
.pin:
    movzx edx,byte [sw_mask]
    bt edx,ecx
    jnc .next
    lea eax,[rcx+1]
    mov [rdi+9],al
    mov dword [rdi+4],0x00575302
    mov word [rdi+10],1
    call sw_address
    mov [rdi],eax
.next:
    add rdi,16
    inc ecx
    cmp ecx,3
    jb .pin
    mov edi,[sw_ip]
    call net_arp_send_request         ; probe with SPA=0
    test eax,eax
    jz .fail
    call net_now_ms
    lea r12,[rax+300]
.wait:
    mov qword [sw_deadline],-1
    mov dword [sw_limit],128
    call net_poll_rx_only
    cmp byte [sw_conflict],0
    jne .fail
    call net_now_ms
    cmp rax,r12
    jb .wait
    mov eax,[sw_ip]
    mov [net_ip],eax
    call net_arp_announce
    mov eax,1
    ret
.fail:
    mov byte [net_up],0
    xor eax,eax
    ret

; ARP RX after HTYPE/PTYPE checks. Validate Ethernet SHA and pinned SPA.
sw_arp:
    mov eax,[rdi+8]
    cmp eax,[rdi-8]
    jne .out
    mov ax,[rdi+12]
    cmp ax,[rdi-4]
    jne .out
    mov eax,[rdi+14]
    cmp eax,[sw_ip]
    jne .remote
    mov byte [sw_conflict],1
    mov byte [net_up],0
    ret
.remote:
    cmp dword [rdi+8],0x00575302
    jne .out
    cmp byte [rdi+12],0
    jne .out
    movzx ecx,byte [rdi+13]
    dec ecx
    cmp ecx,2
    ja .out
    movzx edx,byte [sw_mask]
    bt edx,ecx
    jnc .out
    lea eax,[rcx+1]
    call sw_address
    cmp eax,[rdi+14]
    jne .out
    cmp word [rdi+6],0x100
    jne .out
    mov edx,[net_ip]
    test edx,edx
    jz .out
    cmp edx,[rdi+24]
    jne .out
    mov esi,eax
    add rdi,8
    jmp net_arp_send_reply
.out:
    ret
