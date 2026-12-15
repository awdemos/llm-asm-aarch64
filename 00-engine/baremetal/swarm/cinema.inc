; SPDX-License-Identifier: MIT
; Single BSP, SWC2/4. No model, UI or Tiny C calls in network callbacks.
; COM1 g belongs to Doctor. Each subsequent turn needs the signed
; predecessor's text, which is also supplied to the local model.
sc_go:
    cmp byte [sw_id],1
    jne .out
    cmp byte [sw_live],2
    jne .out
    cmp byte [sc_phase],0
    jne .out
    mov byte [sc_phase],1
.out:
    ret

sc_rx:
    cmp dword [sw_kind],3
    jne .question
    lea rax,[r13+3200]
    mov [sw_doc_due],rax
.question:
    cmp dword [sw_kind],0
    jne .note
    lea rax,[r13+3000]
    mov [sc_answer],rax
.note:
    cmp dword [sw_kind],2
    jne .out
    cmp byte [sc_phase],0
    jne .out
    mov al,[rbx]
    inc al
    cmp al,[sw_id]
    jne .out
    lea rsi,[sw_text]
    lea rdi,[sc_prior]
    mov ecx,193
    rep movsb
    lea rax,[r13+3400]
    mov [sc_when],rax
    mov byte [sc_phase],1
.out:
    ret

sc_next:
    movzx eax,byte [rbx]
    btr [sc_notes],eax
    jnc .none
    mov dword [sw_kind],2
    mov qword [sw_inc],0
    mov qword [sw_reply],0
    lea rsi,[sw_dialog]
    lea rdi,[sw_text]
    mov ecx,193
    rep movsb
    jmp sw_enqueue
.none:
    xor eax,eax
    ret

sc_step:
    cmp byte [sc_phase],1
    je .greeting
    cmp byte [sc_phase],2
    jne .out
    call net_now_ms
    cmp rax,[sc_when]
    jb .out
    mov byte [sc_phase],3
    mov byte [sw_fault],1
    mov byte [sw_health],2
    mov word [sw_code],101
    mov byte [sw_dirty],1
    jmp sw_live_go
.out:
    ret
.greeting:
    call net_now_ms
    cmp rax,[sc_when]
    jb .out
    mov byte [sc_phase],4
    mov byte [sw_tok_tag],'P'
    call sw_measure
    lea rdi,[sw_prompt]
    put 'Send a friendly roll call chat message to your two peers. One short English line, about 18 words. '
    put 'ASCII only, under 145 characters, no labels or formatting. '
    cmp byte [sw_id],1
    jne .respond
    put 'As Node 1 say hello from a bare metal RTX 3090, no Linux. Ask if the others can hear you.'
    jmp sw_live_step.generate
.respond:
    cmp byte [sw_id],2
    jne .owner
    put 'As Node 2 confirm clear link, mention your temperature and speed, and announce switching to Matrix theme. '
    jmp .metrics
.owner:
    put 'As Node 3 on GPU 3 confirm online. Mention your speed but the HUD graph is stuck at '
    movzx eax,byte [hud_tps_hist+31]
    call sw_decimal
    put '%. Announce self-test. '
.metrics:
    put 'Latest GPU readings: '
    number [sw_die]
    put 'C, '
    mov rax,[sw_raw]
    xor edx,edx
    mov ecx,10
    div rcx
    call sw_decimal
    put ' tok/s. Reply to: '
    lea rsi,[sc_prior]
    call sw_string
    jmp sw_live_step.generate

sc_broadcast:
    call llm_hal_reset
    cmp byte [sw_id],2
    jne .queue
    lea rdi,[k_th_n_matrix]
    mov esi,6
    call sc_theme
    sc_print CTAG_LIME,10,'Swarm> os_theme / MATRIX',10
.queue:
    movzx eax,byte [sw_id]
    mov edx,14
    btr edx,eax
    mov [sc_notes],edx
    cmp eax,3
    jne .out
    call net_now_ms
    add rax,3800
    mov [sc_when],rax
    mov byte [sc_phase],2
    ; Independent throughput workload, never a chat turn.
    jmp sw_story_begin
.out:
    ret

sc_ended:
    sc_print CTAG_TEXT,10
    ret
