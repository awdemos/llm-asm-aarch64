; SPDX-License-Identifier: MIT
; Status fields shared by producer and consumer. All numbers are
; canonical unsigned decimal. No dynamic key lookup or JSON escapes.
%define V_HEALTH 0
%define V_CODE 8
%define V_TIME 16
%define V_PEERS 24
%define V_TPS 32
%define V_AGE 40
%define V_SAMPLE 48
%define V_BAR 56
%define V_SGEN 64
%define V_GEN 72
%define V_CRC 80
%define V_TRY 88
%define V_TEST 96
%define V_GAP 104
%macro sw_field 2
%if writing
    number [sw_values+%1]
%else
    read_num [sw_values+%1]
%if %2 != -1
    mov rdx,%2
    cmp rax,rdx
    ja .bad
%endif
%endif
%endmacro
%macro schema 1
%assign writing %1
%if writing
%define part put
%else
%define part expect
%endif
    part '{"v":1,"id":'
%if writing
    movzx eax,byte [sw_id]
    call sw_decimal
    part ',"role":"'
    movzx eax,byte [sw_id]
    lea rdx,[sw_roles]
    call sw_cell_text
    part '","health":"'
    movzx eax,byte [sw_health]
    lea rdx,[sw_states]
    call sw_cell_text
%else
    call sw_parse_num
    jc .bad
    movzx edx,byte [rbx]
    cmp rax,rdx
    jne .bad
    part ',"role":"'
    lea rdx,[sw_roles]
    mov ecx,4
    call sw_enum
    jc .bad
    cmp al,[rbx]
    jne .bad
    part '","health":"'
    lea rdx,[sw_states]
    mov ecx,7
    call sw_enum
    jc .bad
    mov [sw_values+V_HEALTH],rax
%endif
    part '","fault_code":'
    sw_field V_CODE,65535
%ifdef SWARM_HW
    part ',"model_ready":true,"sim":false,"profile":"Qwen4-35B-A3B","infer":'
    sw_field 112,2
    part ',"uptime_ms":'
    sw_field V_TIME,-1
    part ',"peer_count":'
    sw_field V_PEERS,2
    part ',"sample_age_ms":'
    sw_field 120,-1
    part ',"die_c":'
    sw_field 128,100
    part ',"temp_src":"bar0","gpu_busy_pct":'
    sw_field 136,100
    part ',"busy_src":"pgraph","vram_total_mib":'
    sw_field 144,24576
    part ',"vram_used_mib":'
    sw_field 152,24576
    part ',"guest_bdf":'
    sw_field 160,65535
    part ',"ctx_pos":'
    sw_field 168,65536
    part ',"ctx_max":'
    sw_field 176,65536
    part ',"tps10":'
    sw_field V_TPS,-1
    part ',"tps_age_ms":'
    sw_field V_AGE,-1
    part ',"sample_id":'
    sw_field V_SAMPLE,-1
    part ',"bar_pct":'
%if writing
    cmp qword [active_bank],0
    je %%none
%else
    cmp byte [rbx],3
    jne %%none
%endif
%else
    part ',"model_ready":false,"sim":true,"profile":"CPU_SIM","infer":0,"uptime_ms":'
    sw_field V_TIME,-1
    part ',"peer_count":'
    sw_field V_PEERS,2
    part ',"sample_age_ms":null,"die_c":null,"temp_src":null,"pstate":null,"pstate_age_ms":null,'
    part '"gpu_busy_pct":null,"busy_src":null,"vram_total_mib":null,"vram_used_mib":null,"tps10":'
%if writing
    cmp qword [active_bank],0
    je %%none
%else
    cmp byte [rbx],3
    jne %%none
    cmp rsi,r15
    jae .bad
    cmp byte [rsi],'n'
    je %%none
%endif
    sw_field V_TPS,-1
    part ',"tps_age_ms":'
    sw_field V_AGE,-1
    part ',"sample_id":'
    sw_field V_SAMPLE,-1
    part ',"bar_pct":'
%endif
    sw_field V_BAR,100
    part ',"sample_gen":'
    sw_field V_SGEN,0xffffffff
%ifdef SWARM_HW
    part ',"slot":"tps_bar","gen":'
%else
    part ',"ctx_pos":null,"ctx_max":null,"slot":"tps_bar","gen":'
%endif
    sw_field V_GEN,0xffffffff
    part ',"crc32":"'
%if writing
    mov eax,[sw_values+V_CRC]
    call sw_crc_text
%else
    lea rdi,[sw_values+V_CRC]
    mov ecx,4
    call sw_unhex
    jc .bad
    mov eax,[sw_values+V_CRC]
    bswap eax
    mov [sw_values+V_CRC],rax
%endif
    part '","incident":1,"attempt":'
    sw_field V_TRY,3
    part ',"tested":'
    sw_field V_TEST,2501
    jmp %%tail
%%none:
%ifdef SWARM_HW
    part 'null,"sample_gen":null,'
%else
    part 'null,"tps_age_ms":null,"sample_id":null,"bar_pct":null,"sample_gen":null,"ctx_pos":null,"ctx_max":null,'
%endif
    part '"slot":null,"gen":null,"crc32":null,"incident":null,"attempt":null,"tested":null'
%%tail:
    part ',"max_gap_ms":'
    sw_field V_GAP,-1
    part '}'
%undef part
%endmacro

sw_status_body:
    lea rdi,[sw_values]
    xor eax,eax
    mov ecx,24
    rep stosq
    movzx eax,word [sw_code]
    mov [sw_values+V_CODE],rax
    mov [sw_values+V_TIME],r13
    movzx eax,byte [sw_live]
    mov [sw_values+V_PEERS],rax
    mov rax,[sw_max]
    mov [sw_values+V_GAP],rax
%ifdef SWARM_HW
    movzx eax,byte [sw_infer]
    mov [sw_values+112],rax
    mov rax,r13
    sub rax,[sw_hw_stamp]
    mov [sw_values+120],rax
%macro hw_field 2
    mov rax,[%2]
    mov [sw_values+%1],rax
%endmacro
    hw_field 128,sw_die
    hw_field 136,sw_wait_pct
    hw_field 144,sw_total
    hw_field 152,sw_used
    hw_field 160,sw_pci
    hw_field 168,q35_hud_metrics
    hw_field 176,q35_hud_metrics+8
%else
    mov rdx,[active_bank]
    test rdx,rdx
    jz .write
%endif
    mov rax,[sw_raw]
    mov [sw_values+V_TPS],rax
    mov rax,r13
    sub rax,[sw_sample_ms]
    mov [sw_values+V_AGE],rax
    mov rax,[sw_sample]
    mov [sw_values+V_SAMPLE],rax
%ifdef SWARM_HW
    mov rdx,[active_bank]
    test rdx,rdx
    jz .write
%endif
    mov al,[hud_tps_hist+31]
    mov [sw_values+V_BAR],al
    mov eax,[sw_sample_gen]
    mov [sw_values+V_SGEN],eax
    mov eax,[rdx+S_GEN]
    mov [sw_values+V_GEN],eax
    mov eax,[rdx+S_CRC]
    mov [sw_values+V_CRC],eax
    mov eax,[sw_attempt]
    mov [sw_values+V_TRY],eax
    mov eax,[sw_tested]
    mov [sw_values+V_TEST],eax
.write:
    lea rdi,[sw_json]
    schema 1
    jmp sw_json_done

sw_observe:
    cmp dword [sw_status],200
    jne .bad
    lea rdi,[sw_values]
    xor eax,eax
    mov ecx,24
    rep stosq
    call sw_body_cursor
    schema 0
    cmp rsi,r15
    jne .bad
    lea rdi,[rbp+L_OBS]
    lea rsi,[sw_values]
    mov ecx,24
    rep movsq
    mov al,[sw_values+V_HEALTH]
    mov [rbx+2],al
    mov byte [rbx+1],LIVE
    mov [rbx+40],r13
    call sw_verify_observation
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; Log records: from/to, kind, incident, plain text. Never call a shell.
sw_record:
    mov eax,[sw_records]
    and eax,15
    shl eax,8
    lea rdi,[sw_history]
    add rdi,rax
    mov ax,[sw_pair]
    stosw
    mov eax,[sw_kind]
    stosw
    mov eax,[sw_inc]
    stosd
    lea rsi,[sw_text]
    mov ecx,193
    rep movsb
    inc qword [sw_records]
    ret

; Validate UTF-8 scalar values, excluding C0/C1 and DEL.
sw_utf8:
    lea rsi,[sw_text]
.next:
    cmp rsi,rdi
    jae .done
    lodsb
    cmp al,32
    jb .bad
    cmp al,127
    jb .next
    cmp al,0xc2
    jb .bad
    cmp al,0xf4
    ja .bad
    movzx edx,al
    mov ecx,1
    and edx,31
    mov r8d,160
    cmp al,0xe0
    jb .cont
    inc ecx
    and edx,15
    mov r8d,2048
    cmp al,0xf0
    jb .cont
    inc ecx
    and edx,7
    mov r8d,65536
.cont:
    cmp rsi,rdi
    jae .bad
    lodsb
    sub al,128
    cmp al,63
    ja .bad
    shl edx,6
    or dl,al
    loop .cont
    cmp edx,r8d
    jb .bad
    cmp edx,0x10ffff
    ja .bad
    sub edx,0xd800
    cmp edx,0x800
    jae .next
.bad:
    stc
    ret
.done:
    clc
    ret

sw_message:
    call sw_body_cursor
    expect '{"v":1,"from":'
    call sw_parse_num
    jc .bad
    movzx edx,byte [rbx]
    cmp rax,rdx
    jne .bad
    expect ',"to":'
    call sw_parse_num
    jc .bad
    movzx edx,byte [sw_id]
    cmp rax,rdx
    jne .bad
    expect ',"id":'
    read_num [sw_msg_id]
    test rax,rax
    jz .bad
    expect ',"reply_to":'
    read_num [sw_reply]
    expect ',"incident":'
    read_num [sw_inc]
    shr rax,32
    jnz .bad
    expect ',"kind":"'
    lea rdx,[sw_kinds]
    mov ecx,5
    call sw_enum
    jc .bad
    mov [sw_kind],eax
    expect '","hops":'
    call sw_parse_num
    jc .bad
    xor edx,edx
    cmp dword [sw_kind],0
    sete dl
    cmp rax,rdx
    jne .bad
    expect ',"text_hex":"'
    lea rdi,[sw_text]
.hex:
    cmp rsi,r15
    jae .bad
    cmp byte [rsi],34
    je .done
    lea rax,[sw_text+192]
    cmp rdi,rax
    jae .bad
    mov ecx,1
    call sw_unhex
    jc .bad
    jmp .hex
.done:
    mov byte [rdi],0
    mov r10,rdi
    expect '"}'
    cmp rsi,r15
    jne .bad
    mov rdi,r10
    call sw_utf8
    jc .bad
    mov rsi,[sw_body]
    mov ecx,[sw_length]
    lea r8,[sw_mac_out]
    call slot_digest
    mov rax,[sw_msg_id]
    cmp rax,[rbp+L_IN]
    jb .conflict
    je .duplicate
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .allowed
    cmp dword [sw_kind],1
    ja .allowed
    cmp qword [sw_inc],1
    jne .bad
    cmp byte [sw_text],0
    je .bad
    cmp dword [sw_kind],1
    je .answer
    cmp byte [sw_id],3
    jne .role
    cmp byte [rbx],2
    jne .role
    cmp byte [sw_health],4
    jne .role
    cmp byte [sw_talk],0
    jne .limit
    jmp .allowed
.answer:
    cmp byte [sw_id],2
    jne .role
    cmp byte [rbx],3
    jne .role
.allowed:
%endif
    cmp dword [sw_kind],1
    je .reply
    cmp qword [sw_reply],0
    jne .bad
    cmp dword [sw_kind],3
    jb .normal
    cmp byte [rbx],3
    jne .role
    cmp byte [sw_id],1
    jne .role
    cmp qword [sw_inc],1
    jne .bad
    mov qword [rbx+80],0
    jmp .commit
.normal:
    cmp dword [sw_kind],0
    jne .commit
    cmp qword [rbp+L_PENDING],0
    jne .limit
    cmp r13,[rbx+88]
    jb .limit
    mov [rbp+L_PENDING],rax
    lea rax,[r13+5000]
    mov [rbx+88],rax
    inc qword [rbp+L_GOT]
    jmp .commit
.reply:
    mov rax,[sw_reply]
    test rax,rax
    jz .bad
    cmp rax,[rbp+L_WAIT]
    jne .conflict
    cmp r13,[rbp+L_DUE]
    jae .conflict
    mov qword [rbp+L_WAIT],0
    lea rax,[r13+5000]
    mov [rbp+L_COOL],rax
    inc qword [rbp+L_DONE]
.commit:
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .record
    call sw_live_rx
.record:
%endif
    call sw_record
    mov rax,[sw_msg_id]
    mov [rbp+L_IN],rax
    lea rsi,[sw_mac_out]
    lea rdi,[rbp+L_LASTSHA]
    mov ecx,4
    rep movsq
    jmp .receipt
.duplicate:
    lea rdi,[rbp+L_LASTSHA]
    lea rsi,[sw_mac_out]
    call sw_equal32
    jnz .conflict
.receipt:
    lea rdi,[sw_json]
    put '{"id":'
    number [sw_msg_id]
    put ',"queued":true}'
    call sw_json_done
    mov eax,202
    ret
.role:
    mov eax,403
    ret
.limit:
    mov eax,429
    ret
.conflict:
    mov eax,409
    ret
.bad:
    mov eax,422
    ret

sw_message_next:
    mov qword [sw_inc],0
%ifdef SWARM_CINEMA
    call sc_next
    test eax,eax
    jnz .out
%endif
    mov rax,[rbp+L_PENDING]
    mov [sw_reply],rax
    test rax,rax
    jz .ask
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .legacy
    xor eax,eax
    cmp byte [sw_talk],2
    jne .out
.legacy:
%endif
    mov qword [rbp+L_PENDING],0
    inc qword [rbp+L_REPLIES]
    mov dword [sw_kind],1
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    je sw_live_send
%endif
    mov dword [sw_text],'PONG'
    mov byte [sw_text+4],0
    jmp sw_enqueue
.ask:
    xor eax,eax
    cmp qword [rbp+L_WAIT],0
    je .free
    cmp r13,[rbp+L_DUE]
    jb .out
    mov qword [rbp+L_WAIT],0
    lea rdx,[r13+5000]
    mov [rbp+L_COOL],rdx
.free:
    cmp r13,[rbp+L_COOL]
    jb .out
    cmp byte [rbp+L_LOCAL],0
    jne .direct
%ifdef SWARM_CI
    cmp byte [sw_cfg+7],2
    jne .out
    cmp qword [rbp+L_ASKS],100
    jae .out
    cmp r13,2500
    jb .out
%else
    ret
%endif
.direct:
    mov byte [rbp+L_LOCAL],0
    inc qword [rbp+L_ASKS]
    mov rax,[rbp+L_OUT]
    inc rax
    mov [rbp+L_WAIT],rax
    lea rax,[r13+10000]
    mov [rbp+L_DUE],rax
    mov dword [sw_kind],0
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    je sw_live_send
%endif
    mov dword [sw_text],'PING'
    mov byte [sw_text+4],0
    jmp sw_enqueue
.out:
    ret
sw_enqueue:
    inc qword [rbp+L_OUT]
    jz sw_counter_end
    call sw_pair_out
%ifdef SWARM_HW
    mov eax,[sw_kind]
    mov [rbp+L_KIND],eax
%endif
    call sw_record
    mov dword [rbp+L_ROUTE],MSG_POST
    lea rdi,[sw_json]
    put '{"v":1,"from":'
    movzx eax,byte [sw_id]
    call sw_decimal
    put ',"to":'
    movzx eax,byte [rbx]
    call sw_decimal
    put ',"id":'
    number [rbp+L_OUT]
    put ',"reply_to":'
    number [sw_reply]
    put ',"incident":'
    number [sw_inc]
    put ',"kind":"'
    mov eax,[sw_kind]
    lea rdx,[sw_kinds]
    call sw_cell_text
    put '","hops":'
    xor eax,eax
    cmp dword [sw_kind],0
    sete al
    call sw_decimal
    put ',"text_hex":"'
    lea rsi,[sw_text]
    xor ecx,ecx
.len:
    cmp byte [rsi+rcx],0
    je .encode
    inc ecx
    jmp .len
.encode:
    test ecx,ecx
    jz .empty
    call sw_hex
.empty:
    put '"}'
    jmp sw_json_done
