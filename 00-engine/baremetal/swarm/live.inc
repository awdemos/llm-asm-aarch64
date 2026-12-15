; SPDX-License-Identifier: MIT
; SWC2 mode 4. UART records are emitted at the originating instruction
; boundary. No sleeps in decode and no invocation of the model in I/O.
sw_monitor: db 'In English, describe how a GPU processes a stream of tokens and how a live throughput graph tracks it. Write a detailed technical explanation.'
sw_monitor_len equ $-sw_monitor

; RSI/RCX is the unmodified tokenizer piece. Even split UTF-8 and
; embedded control characters are safe to transport as hex.
sw_live_piece:
    cmp rcx,512
    ja sw_bad_piece
    push rsi
    push rcx
    lea rdi,[sw_live_line]
    put 'SW TOK '
    mov al,[sw_tok_tag]
    stosb
    put ' '
    mov eax,[sw_token]
    call sw_decimal
    put ' '
    pop rcx
    pop rsi
    test ecx,ecx
    jz sw_live_finish
    call sw_hex
    jmp sw_live_finish

sw_live_tel:
    cmp byte [sw_cfg+7],4
    jne .out
    ; Refresh BAR0 even while the model is waiting for a message.
    cmp byte [sw_infer],0
    jne .report
    call sw_measure
.report:
    lea rdi,[sw_live_line]
    put 'SW TEL '
    movzx eax,byte [sw_id]
    call sw_decimal
    put ' '
    movzx eax,byte [sw_live]
    call sw_decimal
    put ' '
    movzx eax,byte [sw_health]
    call sw_decimal
    put ' '
    number [sw_die]
    put ' '
    number [sw_wait_pct]
    put ' '
    number [sw_used]
    put ' '
    number [sw_total]
    put ' '
    number [sw_raw]
    put ' '
    movzx eax,byte [hud_tps_hist+31]
    call sw_decimal
    put ' '
    number [sw_sample]
    put ' '
    call net_now_ms
    sub rax,[sw_sample_ms]
    call sw_decimal
    put ' '
    movzx eax,byte [sw_infer]
    call sw_decimal
    put ' '
    mov rax,[active_bank]
    test rax,rax
    jz .peer
    mov eax,[rax+S_CRC]
    jmp .crc
.peer:
    mov eax,[sw_confirm]
    test eax,eax
    jnz .crc
    mov eax,[sw_observed_crc]
.crc:
    call sw_crc_text
    jmp sw_live_finish
.out:
    ret

sw_live_go:
    cmp byte [sw_id],3
    jne .out
    cmp byte [sw_live],2
    jne .out
    cmp byte [sw_go],0
    jne .out
    mov byte [sw_go],1
    call net_now_ms
%ifdef SWARM_CINEMA
    add rax,3200
%else
    add rax,2500
%endif
    mov [sw_due_ms],rax
    xor ebx,ebx
.check:
    mov edi,ebx
    call slot_sample
    test rax,rax
    js sw_bad_sample
    push rax
    mov edi,ebx
    call slot_ref
    pop rdx
    cmp rdx,rax
    je .next
    inc dword [sw_misses]
.next:
    inc ebx
    test bl,7
    jnz .more
    call swarm_io_step
.more:
    cmp ebx,2501
    jb .check
    cmp dword [sw_misses],2475
    jne sw_bad_fault_test
    lea rdi,[sw_live_line]
    put 'SW GO '
    mov eax,[sw_misses]
    call sw_decimal
    put ' '
    lea rsi,[slot_a+S_SRC]
    call sw_string
    jmp sw_live_finish
.out:
    ret

sw_live_step:
%ifdef SWARM_CINEMA
    call sc_step
%endif
    cmp byte [sw_stop],0
    jne .out
    cmp byte [sw_id],2
    je .witness
    cmp byte [sw_id],3
    jne .out
    cmp byte [sw_go],1
    jne .owner
    call net_now_ms
    cmp rax,[sw_due_ms]
    jb .out
    mov byte [sw_go],2
    mov byte [sw_arm],1
    add rax,180000
    mov [sw_expiry],rax
.owner:
    cmp byte [sw_talk],1
    jne .out
%ifdef SWARM_CINEMA
    call net_now_ms
    cmp rax,[sc_answer]
    jb .out
%endif
    mov byte [sw_tok_tag],'R'
    lea rdi,[sw_prompt]
%ifdef SWARM_CINEMA
    put 'You are Node 3. Answer Node 2 naturally in one short plain English sentence '
    put '(under 150 ASCII chars, no labels or markdown) using your runtime state below.',10
    put 'Runtime state: active=Bank '
    lea rax,[slot_b]
    cmp [active_bank],rax
    jne sw_bad_dialog
    put 'B, reboots=0, os=none, Bank A: '
    lea rsi,[slot_a+S_SRC]
    call sw_string
    put ', Bank B: '
    lea rsi,[slot_b+S_SRC]
    call sw_string
    put '.',10,'RAM bank swaps='
    mov eax,[sw_swaps]
    call sw_decimal
    put ', rollbacks='
    mov eax,[sw_rollbacks]
    call sw_decimal
    put ', tests passed='
    mov eax,[sw_tested]
    call sw_decimal
    put 10,'Question from Node 2: '
%else
    put 'You are node 3. Answer this verification question in ONE short English sentence (under 155 ASCII characters). ',10
    put 'Explain the live RAM bank swap and why throughput works now. No labels, formatting or newlines.',10
    put 'Bank A: '
    lea rsi,[slot_a+S_SRC]
    call sw_string
    put 10,'Bank B: '
    lea rsi,[slot_b+S_SRC]
    call sw_string
    put 10,'Question from node 2: '
%endif
    lea rsi,[sw_dialog]
    call sw_string
    jmp .generate
.witness:
    cmp dword [sw_confirm],0
    je .out
    cmp byte [sw_talk],0
    jne .out
    call net_now_ms
    cmp qword [sw_due_ms],0
    jne .due
%ifdef SWARM_CINEMA
    add rax,4500
%else
    add rax,1500
%endif
    mov [sw_due_ms],rax
.out:
    ret
.due:
    cmp rax,[sw_due_ms]
    jb .out
    mov byte [sw_tok_tag],'Q'
    lea rdi,[sw_prompt]
%ifdef SWARM_CINEMA
    put 'You are witness Node 2. You just verified Node 3 is now gen 2 (CRC32 '
    mov eax,[sw_confirm]
    call sw_crc_text
    put ') with a live throughput graph. Send Node 3 one short natural question '
    put '(under 135 ASCII chars, no labels or markdown) asking how it patched itself in RAM without an OS or reboot.'
%else
    put 'As witness node 2 send one short English message to node 3. Confirm you verified gen 2 and its working graph. '
    put 'Ask node 3 to explain in one sentence what changed in RAM without reboot or OS. Under 155 ASCII characters. '
    put 'No labels, formatting or newlines. Verified CRC32 '
    mov eax,[sw_confirm]
    call sw_crc_text
%endif
.generate:
    lea rax,[sw_prompt]
    sub rdi,rax
    mov rsi,rdi
    lea rdi,[sw_prompt]
    call sw_begin
.loop:
    call sw_local_input
    cmp byte [sw_stop],0
    jne sw_shutdown
    mov eax,[sw_token]
    cmp eax,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .eos
    cmp dword [sw_ntok],80
    jae sw_bad_dialog
    call sw_decode
    jc sw_bad_dialog
    call net_now_ms
    cmp rax,[sw_draw]
    jb .loop
    add rax,100
    mov [sw_draw],rax
%ifdef SWARM_CINEMA
    call sc_render
%endif
    call sw_live_tel
    jmp .loop
.eos:
    mov edi,eax
    call llm_hal_commit_last
    mov byte [sw_infer],0
    mov ecx,[sw_out_len]
    test ecx,ecx
    jz sw_bad_dialog
    cmp ecx,192
    ja sw_bad_dialog
    lea rsi,[sw_output]
    lea rdi,[sw_text]
    rep movsb
    mov byte [rdi],0
    call sw_utf8
    jc sw_bad_dialog
    mov ecx,[sw_out_len]
    inc ecx
    lea rsi,[sw_output]
    lea rdi,[sw_dialog]
    rep movsb
%ifdef SWARM_CINEMA
    call sc_ended
    cmp byte [sw_tok_tag],'P'
    je sc_broadcast
%endif
    mov byte [sw_talk],2
    cmp byte [sw_id],2
    jne .end
    mov byte [sw_lanes+2*5120+L_LOCAL],1
.end:
    call sw_live_tel
    jmp llm_hal_reset
