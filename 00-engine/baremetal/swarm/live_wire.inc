; SPDX-License-Identifier: MIT
; Live SWC2/4 hooks. No model calls on the RPC stack. R13 (time),
; RBX (peer), RBP (lane) and the HTTP digest stay live across COM1.
sw_live_finish:
    put 13,10,0
    lea rdi,[sw_live_line]
    jmp puts

sw_live_tx:
    cmp dword [rbp+L_ROUTE],PATCH_POST
    je .patch
    cmp dword [rbp+L_ROUTE],MSG_POST
    jne .out
    mov eax,[rbp+L_KIND]
    jmp .log
.patch:
    mov eax,5
.log:
    lea rdi,[sw_live_line]
    put 'SW TX '
%ifdef SWARM_CINEMA
    cmp dword [rbp+L_ROUTE],PATCH_POST
    jne .notpatch
    mov byte [sc_sent],5
.notpatch:
    cmp eax,3
    jne .not_sos
    mov byte [sc_sent],3
.not_sos:
%endif
    lea rdx,[sw_kinds]
    call sw_cell_text
    put ' '
    movzx eax,byte [rbx]
    call sw_decimal
    jmp sw_live_finish
.out:
    ret

sw_live_rx:
%ifdef SWARM_CINEMA
    call sc_rx
%endif
    cmp dword [sw_kind],3
    jne .ask
    mov byte [sw_sos],1
.ask:
    cmp dword [sw_kind],0
    jne .log
    lea rsi,[sw_text]
    lea rdi,[sw_dialog]
    mov ecx,193
    rep movsb
    mov byte [sw_talk],1
.log:
    lea rdi,[sw_live_line]
    put 'SW RX '
    mov eax,[sw_kind]
    lea rdx,[sw_kinds]
    call sw_cell_text
    put ' '
    movzx eax,byte [rbx]
    call sw_decimal
    put ' '
    lea rsi,[sw_text]
    xor ecx,ecx
.len:
    cmp byte [rsi+rcx],0
    je .end
    inc ecx
    jmp .len
.end:
    test ecx,ecx
    jz sw_live_finish
    call sw_hex
    jmp sw_live_finish

sw_live_verified:
%ifdef SWARM_CINEMA
    mov eax,[sw_values+V_BAR]
    mov [sc_verified_pct],eax
%endif
    lea rdi,[sw_live_line]
    put 'SW VERIFIED '
    number [sw_values+V_GEN]
    put ' '
    mov eax,[sw_values+V_CRC]
    call sw_crc_text
    put ' '
    number [sw_values+V_TPS]
    put ' '
    number [sw_values+V_BAR]
    jmp sw_live_finish

sw_live_send:
    mov qword [sw_inc],1
    mov byte [sw_talk],3
    lea rdi,[sw_text]
    lea rsi,[sw_dialog]
    mov ecx,193
    rep movsb
    jmp sw_enqueue

sw_live_sos:
    lea rsi,[slot_a+S_SRC]
    call sw_string
    put ' x:want:got'
%assign k 0
%rep 5
    put ' '
    mov eax,[sw_inputs+k*4]
    call sw_decimal
    put ':'
    push rdi
    mov edi,[sw_inputs+k*4]
    call slot_ref
    pop rdi
    call sw_decimal
    put ':'
    mov eax,[sw_vectors+k*4]
    call sw_decimal
%assign k k+1
%endrep
    mov byte [rdi],0
    ret
