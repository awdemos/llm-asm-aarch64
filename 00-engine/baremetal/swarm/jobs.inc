; SPDX-License-Identifier: MIT
; Only the outer scheduler may launch generation or enter the slot VM.
swarm_job_step:
    call sw_local_input
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .normal
    call sw_live_step
.normal:
%endif
    cmp byte [sw_id],1
    je sw_doctor
    cmp byte [sw_id],3
    jne .out
    cmp byte [sw_arm],1
    jne .out
    cmp qword [sw_expiry],0
    je .out
    cmp byte [peer_table+1],REJOIN_REQUIRED
    je sw_timeout
    cmp byte [peer_table+1],OFFLINE
    je sw_timeout
    call net_now_ms
    cmp rax,[sw_expiry]
    jae sw_timeout
    cmp byte [sw_staged],3
    je sw_postcheck
    cmp byte [sw_staged],2
%ifdef SWARM_CINEMA
    jne .unready
    cmp rax,[sc_compile]
    jae sw_run_slot
    ret
.unready:
%else
    je sw_run_slot
%endif
    cmp byte [sw_staged],1
    jne .out
    ; Separate staging from compile. Draw the transition on the outer
    ; turn so no renderer runs inside the compiler or interpreter.
%ifdef SWARM_CINEMA
    add rax,2600
    mov [sc_compile],rax
%endif
    mov byte [sw_staged],2
    mov byte [sw_dirty],1
.out:
    ret

; Local console only: ! cancels, 1..3 address a single PING. This is
; never called from the network dispatcher. One nonblocking UART read.
sw_local_input:
    cmp byte [serial_present],0
    je .out
    mov dx,0x3fd
    in al,dx
    test al,1
    jz .out
    mov dx,0x3f8
    in al,dx
%ifdef SWARM_HW
    cmp al,'q'
    jne .not_stop
    mov byte [sw_stop],1
    ret
.not_stop:
    cmp byte [sw_cfg+7],4
    jne .normal
    cmp al,'g'
%ifdef SWARM_CINEMA
    je sc_go
%else
    je sw_live_go
%endif
    cmp al,'f'
    jne .out
    mov byte [sw_quiet],1
    ret
.normal:
%endif
    cmp al,'!'
    je .cancel
    sub al,'1'
    cmp al,2
    ja .out
    movzx eax,al
    shl eax,7
    lea rdx,[peer_table]
    cmp byte [rdx+rax+1],LIVE
    jne .out
    imul eax,40
    lea rdx,[sw_lanes]
    cmp qword [rdx+rax+L_WAIT],0
    jne .out
    mov byte [rdx+rax+L_LOCAL],1
.out:
    ret
.cancel:
    cmp byte [sw_arm],1
    jne .out
    cmp byte [sw_staged],3
    je sw_rollback
    mov al,106
    jmp sw_failed

sw_doctor:
    cmp byte [sw_doc_state],1
    je .generate
    cmp byte [sw_doc_state],4
    jne .out
    call net_now_ms
    cmp rax,[sw_doc_due]
    jb .out
.generate:
    cmp dword [sw_doc_try],3
    jae .out
    cmp byte [peer_table+256+1],LIVE
    jne .out
    inc dword [sw_doc_try]
%ifdef SWARM_HW
    call sw_generate
%ifdef SWARM_CINEMA
    call net_now_ms
    add rax,4500
    mov [sw_doc_due],rax
%endif
%else
    lea rdi,[sw_doc_expr]
%ifdef SWARM_CI
    movzx eax,byte [sw_case]
    cmp eax,3
    ja .valid
    cmp eax,[sw_doc_try]
    jb .valid
    put 'x / 2500 * 100',0
    jmp .build
.valid:
%endif
    put 'x * 100 / 2500',0
.build:
%endif
    lea rdi,[sw_doc_patch]
    put '{"v":1,"incident":1,"slot":"tps_bar","base_gen":1,"base_crc":"'
    mov eax,[sw_observed_crc]
    call sw_crc_text
    put '","base_sha":"'
    hexout sw_base,32
    put '","attempt":'
    mov eax,[sw_doc_try]
    call sw_decimal
%ifdef SWARM_HW
    cmp byte [sw_refused],0
    je .expr
    put ',"expr":null,"reject":"'
    movzx eax,byte [sw_refused]
    dec eax
    lea rdx,[sw_refusals]
    call sw_cell_text
    put '"}'
    jmp .built
.expr:
%endif
    put ',"expr":"'
    lea rsi,[sw_doc_expr]
    call sw_string
    put '","reject":null}'
 .built:
    lea rsi,[sw_doc_patch]
    sub rdi,rsi
    mov [sw_doc_len],edi
    mov rcx,rdi
    lea r8,[sw_doc_sha]
    call slot_digest
    mov byte [sw_doc_state],2
    mov byte [sw_dirty],1
    mov word [sw_pair],0x301
    mov dword [sw_kind],5
    mov qword [sw_inc],1
    lea rdi,[sw_text]
    lea rsi,[sw_doc_expr]
    call sw_string
    mov byte [rdi],0
    jmp sw_record
.out:
    ret

sw_seal_a:
    lea rsi,[slot_a]
    lea r8,[sw_full_a]
    mov ecx,SLOT_BYTES
    jmp slot_digest
sw_check_a:
    lea rsi,[slot_a]
    lea r8,[sw_scratch_hash]
    mov ecx,SLOT_BYTES
    call slot_digest
    lea rsi,[sw_full_a]
    lea rdi,[sw_scratch_hash]
    jmp sw_equal32

sw_authorized:
    cmp byte [sw_arm],1
    jne .bad
    cmp byte [net_up],1
    jne .bad
    cmp byte [peer_table+1],LIVE
    jne .bad
    cmp byte [sw_staged],2
    jne .bad
    cmp dword [slot_a+S_GEN],1
    jne .bad
    cmp dword [slot_a+S_CRC],0xc88fa686
    jne .bad
    call net_now_ms
    cmp rax,[sw_expiry]
    jae .bad
    cmp rax,[sw_test_end]
    jae .bad
    clc
    ret
.bad:
    stc
    ret

sw_run_slot:
    call sw_authorized
    jc sw_timeout
    cmp byte [sw_reject_kind],0
    jne .grammar
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .compile
    lea rdi,[sw_live_line]
    put 'SW COMPILING B'
    call sw_live_finish
.compile:
%endif
    mov dword [slot_vm_error],0
    lea rdi,[sw_candidate]
    mov esi,[sw_candidate_len]
    call slot_replace
    test eax,eax
    jnz .published
    call sw_check_a
    jne sw_timeout
    call sw_authorized
    jc sw_timeout
    mov al,103
    cmp dword [slot_vm_error],0
    jne .reject
    cmp dword [sw_tested],0
    jne .mismatch
.grammar:
    mov al,102
    jmp .reject
.mismatch:
    mov al,104
.reject:
    mov [sw_reason],al
    cmp dword [sw_attempt],3
    jb .again
    mov al,107
    jmp sw_failed
.again:
    mov byte [sw_staged],0
    mov byte [sw_fault],1
    mov byte [sw_health],2
    mov [sw_code],al
    jmp sw_change
.published:
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .count
    lea rdi,[sw_live_line]
    put 'SW TEST '
    mov eax,[sw_tested]
    call sw_decimal
    put ' '
    mov eax,[slot_b+S_REV]
    call sw_decimal
    put 13,10,'SW SWAP A B '
    mov eax,[slot_a+S_CRC]
    call sw_crc_text
    put ' '
    mov eax,[slot_b+S_CRC]
    call sw_crc_text
    call sw_live_finish
.count:
%endif
    inc dword [sw_swaps]
    mov byte [sw_staged],3
    mov rax,[sw_sample]
    mov [sw_samples_at_swap],rax
    call net_now_ms
    add rax,30000
    mov [sw_post_end],rax
    lea rsi,[slot_b]
    mov ecx,SLOT_BYTES
    lea r8,[sw_full_b]
    call slot_digest
    xor ebx,ebx
.check:
    lea rdx,[sw_inputs]
    mov edi,[rdx+rbx*4]
    call slot_sample
    mov r12,rax
    lea rdx,[sw_inputs]
    mov edi,[rdx+rbx*4]
    call slot_ref
    cmp rax,r12
    jne sw_rollback
    inc ebx
    cmp ebx,5
    jb .check
    jmp sw_change

sw_postcheck:
    cmp rax,[sw_post_end]
    jae sw_rollback
    mov rax,[sw_sample]
    cmp rax,[sw_samples_at_swap]
    jbe .wait
    cmp dword [sw_sample_gen],2
    jne sw_rollback
    mov edi,[sw_raw]
    call slot_ref
    cmp al,[hud_tps_hist+31]
    jne sw_rollback
    call sw_check_a
    jne sw_rollback
    lea rsi,[slot_b]
    mov ecx,SLOT_BYTES
    lea r8,[sw_scratch_hash]
    call slot_digest
    lea rsi,[sw_full_b]
    lea rdi,[sw_scratch_hash]
    call sw_equal32
    jnz sw_rollback
%ifdef SWARM_CI
    cmp byte [sw_case],8
    je sw_rollback
%endif
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .healed
    lea rdi,[sw_live_line]
    put 'SW HEALED '
    number [sw_sample]
    put ' '
    number [sw_raw]
    put ' '
    movzx eax,byte [hud_tps_hist+31]
    call sw_decimal
    call sw_live_finish
.healed:
%endif
    mov byte [sw_health],4
    mov word [sw_code],0
    jmp sw_terminal
.wait:
    ret
sw_timeout:
    cmp byte [sw_staged],3
    je sw_rollback
    mov al,106
    jmp sw_failed
sw_rollback:
    call slot_rollback
    test eax,eax
    jz .unsafe
    inc dword [sw_rollbacks]
    mov al,105
    jmp sw_failed
.unsafe:
    mov qword [active_bank],0
    mov al,103
sw_failed:
    mov [sw_code],al
    mov byte [sw_health],5
sw_terminal:
    mov byte [sw_fault],0
    mov byte [sw_arm],0
    mov byte [sw_staged],0
    mov byte [sw_result],1
sw_change:
    mov byte [sw_dirty],1
    mov qword [sw_next],0
    ret

; Journal only fixed fields. Never emit request headers or keys.
sw_event:
    mov byte [sw_dirty],0
    inc qword [sw_event_seq]
    lea rdi,[sw_log_buf]
    put 'SW EVENT '
    hexout sw_run,16
    put ' '
    movzx eax,byte [sw_id]
    call sw_decimal
    put ' '
    number [sw_boot]
    put ' '
    number [sw_event_seq]
    put ' '
    call net_now_ms
    call sw_decimal
    put ' '
    movzx eax,byte [sw_health]
    call sw_decimal
    put ' '
    xor eax,eax
    cmp qword [active_bank],0
    setne al
    call sw_decimal
    put ' '
    mov eax,[sw_attempt]
    call sw_decimal
    put ' '
    mov rax,[active_bank]
    test rax,rax
    jz .noslot
    mov eax,[rax+S_GEN]
    call sw_decimal
    put ' '
    mov rax,[active_bank]
    mov eax,[rax+S_CRC]
    call sw_crc_text
    jmp .sample
.noslot:
    put '0 00000000'
.sample:
    put ' '
    number [sw_sample]
%macro event_d 1
    put ' '
    mov eax,[%1]
    call sw_decimal
%endmacro
    event_d sw_swaps
    event_d sw_rollbacks
    event_d sw_tested
    event_d slot_b+S_REV
    event_d sw_doc_try
    event_d sw_confirm
    put ' '
    movzx eax,word [sw_code]
    call sw_decimal
    event_d sw_stack
    cmp qword [active_bank],0
    je .end
    push rdi
    lea rsi,[slot_a]
    lea r8,[sw_scratch_hash]
    mov ecx,SLOT_BYTES
    call slot_digest
    pop rdi
    put ' '
    hexout sw_scratch_hash,32
    push rdi
    lea rsi,[slot_b]
    lea r8,[sw_scratch_hash]
    mov ecx,SLOT_BYTES
    call slot_digest
    pop rdi
    put ' '
    hexout sw_scratch_hash,32
.end:
    put 13,10,0
    lea rdi,[sw_log_buf]
    jmp puts
