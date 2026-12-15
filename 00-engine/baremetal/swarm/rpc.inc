; SPDX-License-Identifier: MIT
; One full-duplex lane per peer. RBX = peer, RBP = private lane,
; R13 = monotonic ms. Only sw_rpc_step owns the JSON and HMAC scratch.
; Outstanding immutable frame, contiguous RX prefix, coalesced work bits.
%define L_STATE 0                 ; idle, SYN, send, wait, FIN, retry
%define L_ROUTE 4
%define L_PORT 8
%define L_TRIES 12
%define L_ISN 16
%define L_RCV 20
%define L_WND 24
%define L_RX 28
%define L_TX 32
%define L_ACK 36
%define L_UNTIL 40
%define L_NEXT 48
%define L_RETRY 56
%define L_HASH 72
%define L_PENDING 104
%define L_OUT 112
%define L_IN 120
%define L_WAIT 128
%define L_DUE 136
%define L_COOL 144
%define L_ASKS 152
%define L_REPLIES 160
%define L_GOT 168
%define L_DONE 176
%define L_LOCAL 184
%define L_KIND 188
%define L_OBS 192
%define L_LASTSHA 384
%define L_ACCEPT 424
%define L_SENT 432
%define L_REQUEST 512
%define L_RESPONSE 2048
%define STATUS_GET 0
%define MSG_POST 1
%define FAULT_GET 2
%define PATCH_POST 3
%define LIVE 5
%include "swarm/codec.inc"
%include "swarm/http.inc"
%include "swarm/messages.inc"
%include "swarm/repair.inc"
%ifdef SWARM_HW
%include "swarm/live_wire.inc"
%endif

; EAX = zero-based ID
sw_lane:
    imul edx,eax,5120
    lea rbp,[sw_lanes]
    add rbp,rdx
    shl eax,7
    lea rbx,[peer_table]
    add rbx,rax
    ret

; Called by the common TCP decoder with verified segment and tuple.
; RDI = decoded fields on caller stack, R12 = TCP, R15 = payload.
sw_client_rx:
    movzx eax,byte [rdi+3]
    sub eax,11
    cmp eax,2
    ja .out
    call sw_lane
    mov eax,[rdi]
    cmp eax,[rbx+4]
    jne .out
    cmp dword [rdi+4],8080
    jne .out
    mov ax,[r12+2]
    rol ax,8
    cmp ax,[rbp+L_PORT]
    jne .out
    mov eax,[rbp+L_STATE]
    dec eax
    cmp eax,2
    ja .out
    test byte [rdi+16],TCP_RST
    jnz .abort
    test byte [rdi+16],TCP_ACK
    jz .out
    mov edx,[rdi+12]
    sub edx,[rbp+L_ISN]
    dec edx
    test eax,eax
    jnz .data
    test edx,edx
    jnz .out
    test byte [rdi+16],TCP_SYN
    jz .out
    cmp dword [rdi+24],0
    jne .abort
    mov eax,[rdi+8]
    inc eax
    mov [rbp+L_RCV],eax
    mov eax,[rdi+20]
    mov [rbp+L_WND],eax
    mov dword [rbp+L_STATE],2
    mov dword [rbp+L_TRIES],0
    mov qword [rbp+L_NEXT],0
    jmp .ack
.data:
    test byte [rdi+16],TCP_SYN
    jnz .ack
    cmp edx,[rbp+L_SENT]
    ja .out
    cmp edx,[rbp+L_ACK]
    jb .out
    mov [rbp+L_ACK],edx
    mov eax,[rdi+20]
    mov [rbp+L_WND],eax
    mov ecx,[rdi+24]
    test ecx,ecx
    jnz .consume
    test byte [rdi+16],TCP_FIN
    jz .out
.consume:
    mov eax,[rdi+8]
    cmp eax,[rbp+L_RCV]
    jne .ack                         ; no speculative placement
    cmp edx,[rbp+L_TX]
    jne .abort
    mov eax,[rbp+L_RX]
    lea edx,[rax+rcx]
    cmp edx,1280
    ja .abort
    mov [rbp+L_RX],edx
    add [rbp+L_RCV],ecx
    mov r8b,[rdi+16]
    lea rdi,[rbp+L_RESPONSE+rax]
    mov rsi,r15
    rep movsb
    test r8b,TCP_FIN
    jz .ack
    inc dword [rbp+L_RCV]
    mov dword [rbp+L_STATE],4
    ret
.abort:
    mov qword [rbp+L_UNTIL],0
.out:
    ret
.ack:
    mov r8d,TCP_ACK
    xor eax,eax
    jmp sw_client_send

; EAX payload length, R8D flags. No waiting, even on TX ring full.
sw_client_send:
    push rax
    lea rcx,[rbp+L_REQUEST]
    mov edx,[rbp+L_ISN]
    test r8b,TCP_SYN
    jnz .send
    inc edx
    add edx,[rbp+L_SENT]
    test eax,eax
    jz .send
    sub edx,[rbp+L_SENT]
    mov eax,[rbp+L_ACK]
    add edx,eax
    add rcx,rax
.send:
    push rcx
    mov ax,[rbp+L_PORT]
    mov [sw_source_port],ax
    mov edi,[rbx+4]
    mov esi,8080
    mov ecx,[rbp+L_RCV]
    mov r9d,2048
    sub r9d,[rbp+L_RX]
    call tcp_send_raw
    mov word [sw_source_port],0
    add rsp,16
    ret

sw_open:
    inc word [sw_ephemeral]
    or word [sw_ephemeral],0xc000
    mov ax,[sw_ephemeral]
    mov [rbp+L_PORT],ax
    rdtsc
    mov [rbp+L_ISN],eax
    mov dword [rbp+L_STATE],1
    mov dword [rbp+L_TRIES],0
    mov qword [rbp+L_RCV],0
    mov dword [rbp+L_RX],0
    mov dword [rbp+L_ACK],0
    mov dword [rbp+L_SENT],0
    lea rax,[r13+3000]
    mov [rbp+L_UNTIL],rax
    mov [rbp+L_NEXT],r13
    ret

sw_progress:
    mov eax,[rbp+L_STATE]
    test eax,eax
    jz .choose
    cmp eax,5
    jne .active
    cmp r13,[rbp+L_NEXT]
    jae sw_open
    ret
.active:
    cmp r13,[rbp+L_UNTIL]
    jae .retry
    cmp eax,4
    je .finish
    cmp r13,[rbp+L_NEXT]
    jb .out
    cmp dword [rbp+L_TRIES],3
    jae .out
    cmp eax,1
    je .syn
    mov eax,[rbp+L_TX]
    sub eax,[rbp+L_ACK]
    jz .out
    cmp eax,[rbp+L_WND]
    ja .out
    mov r8d,TCP_ACK | TCP_PSH
    call sw_client_send
    test eax,eax
    jz .out
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .sent
    cmp dword [rbp+L_SENT],0
    jne .sent
    call sw_live_tx
.sent:
%endif
    mov eax,[rbp+L_TX]
    mov [rbp+L_SENT],eax
    mov dword [rbp+L_STATE],3
    jmp .timer
.syn:
    xor eax,eax
    mov r8d,TCP_SYN
    call sw_client_send
    test eax,eax
    jz .out
.timer:
    inc dword [rbp+L_TRIES]
    lea rax,[r13+500]
    mov [rbp+L_NEXT],rax
.out:
    ret
.finish:
    xor eax,eax
    mov r8d,TCP_FIN | TCP_ACK
    call sw_client_send
    test eax,eax
    jz .out
    call sw_response
    test eax,eax
    jz .retry
.clear:
    mov dword [rbp+L_STATE],0
    ret
.retry:
    inc dword [rbp+L_RETRY]
    cmp dword [rbp+L_RETRY],2
    ja .clear
    imul eax,[rbp+L_RETRY],500
    add rax,r13
    mov [rbp+L_NEXT],rax
    mov dword [rbp+L_STATE],5
    ret
.choose:
%ifdef SWARM_HW
    cmp byte [sw_quiet],0
    jne .out
%endif
    cmp r13,[rbx+80]
    jb .jobs
    lea rax,[r13+2000]
    mov [rbx+80],rax
    mov dword [rbp+L_ROUTE],STATUS_GET
    mov dword [sw_length],0
    jmp .start
.jobs:
    cmp byte [rbx+1],LIVE
    jne .out
    call sw_repair_next
    test eax,eax
    jnz .start
    call sw_message_next
    test eax,eax
    jz .out
.start:
    inc qword [rbx+56]
    jz sw_counter_end
    call sw_request
    test eax,eax
    jz sw_counter_end
    mov dword [rbp+L_RETRY],0
    jmp sw_open
sw_counter_end:
    mov byte [net_up],0
    ret

; Server has no saved TCB references. Unsent bytes live in the unused
; tail of its own TX buffer, distinct from the sliding retransmit head.
%define P_LEFT 2048
%define P_POS 2052
%define P_DATA 2056
sw_server:
    movzx eax,byte [r12+TCB_STATE]
    cmp eax,TCP_ESTABLISHED
    jb .out
    cmp eax,TCP_CLOSE_WAIT
    ja .out
    mov r14,[r12+TCB_TX_PTR]
    test byte [r12+TCB_FLAGS],TCB_F_HTTP_DONE
    jnz .tx
    cmp byte [sw_handled],0
    jne .out
    cmp dword [r12+TCB_RX_LEN],0
    je .out
    movzx eax,byte [r12+TCB_RIP+3]
    sub eax,11
    cmp eax,2
    ja .drop
    call sw_lane
    mov rdi,[r12+TCB_RX_PTR]
    mov esi,[r12+TCB_RX_LEN]
    call sw_dispatch
    test eax,eax
    jnz .have
    cmp byte [r12+TCB_STATE],TCP_CLOSE_WAIT
    je .drop
    ret
.have:
    mov byte [sw_handled],1
    or byte [r12+TCB_FLAGS],TCB_F_HTTP_DONE
    mov [r14+P_LEFT],eax
    mov dword [r14+P_POS],0
    mov ecx,eax
    lea rdi,[r14+P_DATA]
    lea rsi,[sw_wire]
    rep movsb
.tx:
    cmp dword [r12+TCB_TX_UNACKED],0
    jne .out
    mov eax,[r14+P_LEFT]
    test eax,eax
    jz .fin
    cmp eax,[r12+TCB_SND_WND]
    cmova eax,[r12+TCB_SND_WND]
    test eax,eax
    jz .out
    mov [r12+TCB_TX_UNACKED],eax
    mov ecx,eax
    mov edx,[r14+P_POS]
    lea rsi,[r14+P_DATA+rdx]
    mov rdi,r14
    rep movsb
    mov rdi,r12
    call tcp_retransmit_head
    test eax,eax
    jz .busy
    mov eax,[r12+TCB_TX_UNACKED]
    sub [r14+P_LEFT],eax
    add [r14+P_POS],eax
    add [r12+TCB_SND_NXT],eax
    mov [r12+TCB_RTX_MS],r13d
    ret
.busy:
    mov dword [r12+TCB_TX_UNACKED],0
.out:
    ret
.drop:
    mov rdi,r12
    jmp tcp_close_slot
.fin:
    mov rdi,r12
    mov esi,TCP_FIN | TCP_ACK
    mov edx,[r12+TCB_SND_NXT]
    call tcp_send_ctrl
    test eax,eax
    jz .out
    inc dword [r12+TCB_SND_NXT]
    mov al,TCP_FIN_WAIT_1
    cmp byte [r12+TCB_STATE],TCP_CLOSE_WAIT
    jne .set
    mov al,TCP_LAST_ACK
.set:
    mov [r12+TCB_STATE],al
    ret

sw_rpc_step:
    cmp byte [sw_cfg+7],0
    je .out
    push rbp
    push r12
    push r13
    push r14
    push r15
    call net_tcp_tick
    call net_now_ms
    mov r13,rax
    mov byte [sw_handled],0
    mov dword [sw_tcb_count],0
    lea r12,[net_tcp_conns]
.scan:
    cmp byte [r12],0
    je .next
    inc dword [sw_tcb_count]
    call sw_server
.next:
    add r12,TCP_TCB_SIZE
    lea rax,[net_tcp_conns+TCP_MAX_CONNS*TCP_TCB_SIZE]
    cmp r12,rax
    jb .scan
    mov eax,[sw_next_lane]
    lea edx,[rax+1]
    cmp edx,3
    jb .ok
    xor edx,edx
.ok:
    mov [sw_next_lane],edx
    call sw_lane
    cmp byte [rbx+1],LIVE
    je .go
    cmp byte [rbx+1],SEEN
    jne .stop
.go:
    call sw_progress
    jmp .end
.stop:
    mov dword [rbp+L_STATE],0
.end:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
.out:
    ret
