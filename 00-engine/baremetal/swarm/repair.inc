; SPDX-License-Identifier: MIT
; A single authorized incident on the demo owner. Only the outer job
; consumes staging. No compiler call on this HTTP path.
sw_inputs: dd 0,25,1250,2499,2500
sw_refusals:
    cell 'FORMAT'
    cell 'LENGTH'
    cell 'ABORT'
    cell 'TIMEOUT'

; Owner's public diagnostic points, sampled before serving the report.
sw_baseline:
    push rbx
    push r12
    lea rbx,[sw_inputs]
    xor r12d,r12d
.loop:
    mov edi,[rbx+r12*4]
    call slot_sample
    test rax,rax
    js .bad
    lea rdx,[sw_vectors]
    mov [rdx+r12*4],eax
    inc r12d
    cmp r12d,5
    jb .loop
    cmp byte [sw_cfg+7],3
    jne .ok
    mov byte [sw_arm],1
.ok:
    mov eax,1
    jmp .out
.bad:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

sw_repair_route:
    mov eax,403
    cmp byte [sw_id],3
    jne .out
    cmp byte [rbx],1
    jne .out
    mov eax,404
    cmp qword [active_bank],0
    je .out
    cmp dword [sw_route],PATCH_POST
    je sw_patch
    cmp dword [sw_attempt],0
    jne sw_receipt
    cmp byte [sw_arm],1
    jne .out
    test byte [sw_mask],2
    jz .quorum
    mov eax,409
    cmp qword [peer_table+128+48],0   ; initial witness observation requested
    je .out
.quorum:
    cmp qword [sw_expiry],0
    jne .active
    lea rax,[r13+180000]
    mov [sw_expiry],rax
.active:
    mov eax,409
    cmp r13,[sw_expiry]
    jae .out
    lea rdi,[sw_json]
    put '{"v":1,"incident":1,"state":"FAULT","fault_code":101,"slot":"tps_bar","base_gen":1,"base_crc":"'
    mov eax,[slot_a+S_CRC]
    call sw_crc_text
    put '","base_sha":"'
    hexout slot_a+S_SHA,32
    put '","source":"'
    lea rsi,[slot_a+S_SRC]
    call sw_string
    put '","unit":"tps10","full":2500,"max_pct":100,"round":"floor","vectors":['
%assign k 0
%rep 5
%if k
    put ','
%endif
    put '['
    mov eax,[sw_inputs+k*4]
    call sw_decimal
    put ','
    push rdi
    mov edi,[sw_inputs+k*4]
    call slot_ref
    pop rdi
    call sw_decimal
    put ','
    mov eax,[sw_vectors+k*4]
    call sw_decimal
    put ']'
%assign k k+1
%endrep
%ifdef SWARM_HW
    put '],"live":['
    number [sw_raw]
    put ','
    push rdi
    mov edi,[sw_raw]
    call slot_ref
    pop rdi
    call sw_decimal
    put ','
%else
    put '],"live":[1250,50,'
%endif
    movzx eax,byte [hud_tps_hist+31]
    call sw_decimal
    put '],"attempt":0,"tested":0,"reverse_ok":false,"last_error":null}'
    call sw_json_done
    mov eax,200
.out:
    ret

sw_patch:
    mov rsi,[sw_body]
    mov ecx,[sw_length]
    lea r8,[sw_mac_out]
    call slot_digest
    lea rdi,[sw_ticket]
    lea rsi,[sw_mac_out]
    call sw_equal32
    jz sw_accepted
    cmp byte [sw_arm],1
    jne .denied
    cmp r13,[sw_expiry]
    jae .denied
    cmp byte [sw_health],2
    jne .conflict
    cmp dword [sw_attempt],3
    jae .denied
    call sw_body_cursor
    expect '{"v":1,"incident":1,"slot":"tps_bar","base_gen":1,"base_crc":"'
    lea rdi,[sw_base]
    mov ecx,4
    call sw_unhex
    jc .bad
    mov eax,[sw_base]
    bswap eax
    cmp eax,[slot_a+S_CRC]
    jne .conflict
    expect '","base_sha":"'
    lea rdi,[sw_base]
    mov ecx,32
    call sw_unhex
    jc .bad
    push rsi
    lea rsi,[sw_base]
    lea rdi,[slot_a+S_SHA]
    call sw_equal32
    pop rsi
    jnz .conflict
    expect '","attempt":'
    call sw_parse_num
    jc .bad
    mov edx,[sw_attempt]
    inc edx
    cmp rax,rdx
    jne .conflict
    expect ',"expr":'
    cmp rsi,r15
    jae .bad
    cmp byte [rsi],'n'
    je .refuse
    expect '"'
    mov r10,rsi
.expr:
    cmp rsi,r15
    jae .bad
    lodsb
    cmp al,34
    je .close
    cmp al,32
    jb .bad
    cmp al,126
    ja .bad
    cmp al,92
    je .bad
    jmp .expr
.close:
    mov r11,rsi
    sub r11,r10
    dec r11
    cmp r11,64
    ja .bad
    test r11,r11
    jz .bad
    expect ',"reject":null}'
    cmp rsi,r15
    jne .bad
    mov byte [sw_reject_kind],0
    mov [sw_candidate_len],r11d
    mov rsi,r10
    mov ecx,r11d
    lea rdi,[sw_candidate]
    rep movsb
    mov byte [rdi],0
    jmp .stage
.refuse:
    expect 'null,"reject":"'
    lea rdx,[sw_refusals]
    mov ecx,4
    call sw_enum
    jc .bad
    lea r11d,[rax+1]
    expect '"}'
    cmp rsi,r15
    jne .bad
    mov [sw_reject_kind],r11b
    mov byte [sw_candidate],0
.stage:
    lea rsi,[sw_mac_out]
    lea rdi,[sw_ticket]
    mov ecx,4
    rep movsq
    inc dword [sw_attempt]
    mov dword [sw_tested],0
    mov byte [sw_reason],0
    mov byte [sw_health],3
    mov byte [sw_staged],1
    mov byte [sw_dirty],1
    mov byte [sw_fault],0
    lea rax,[r13+5000]
    mov [sw_test_end],rax
    mov dword [sw_kind],5
    mov qword [sw_inc],1
    lea rdi,[sw_text]
    lea rsi,[sw_candidate]
    call sw_string
    mov byte [rdi],0
    call sw_record
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .accepted
    call sw_live_rx
.accepted:
%endif
    jmp sw_accepted
.denied:
    mov eax,403
    ret
.conflict:
    mov eax,409
    ret
.bad:
    mov eax,422
    ret

sw_ticket_start:
    lea rdi,[sw_json]
    put '{"v":1,"incident":1,"attempt":'
    mov eax,[sw_attempt]
    call sw_decimal
    put ',"state":"'
    movzx eax,byte [sw_health]
    lea rdx,[sw_states]
    call sw_cell_text
    put '","request_sha":"'
    hexout sw_ticket,32
    put '"'
    ret
sw_accepted:
    call sw_ticket_start
    put '}'
    call sw_json_done
    mov eax,202
    ret
sw_receipt:
    call sw_ticket_start
    put ',"fault_code":'
    movzx eax,word [sw_code]
    call sw_decimal
    put ',"tested":'
    mov eax,[sw_tested]
    call sw_decimal
    put ',"reverse_ok":'
    cmp dword [slot_b+S_REV],2501
    jne .no
    put 'true'
    jmp .gen
.no:
    put 'false'
.gen:
    put ',"gen":'
    mov rax,[active_bank]
    mov eax,[rax+S_GEN]
    call sw_decimal
    put ',"crc32":"'
    mov rax,[active_bank]
    mov eax,[rax+S_CRC]
    call sw_crc_text
    put '","last_error":'
    cmp byte [sw_reason],0
    je .null
    cmp byte [sw_reject_kind],0
    je .test
    put '{"stage":"model","detail":"'
    movzx eax,byte [sw_reject_kind]
    dec eax
    lea rdx,[sw_refusals]
    call sw_cell_text
    put '"}'
    jmp .end
.test:
    cmp byte [sw_reason],104
    jne .other
    put '{"stage":"test","index":'
    mov eax,[sw_error_x]
    call sw_decimal
    put ',"x":'
    mov eax,[sw_error_x]
    call sw_decimal
    put ',"expected":'
    number [sw_error_want]
    put ',"actual":'
    number [sw_error_got]
    put ',"vm":0,"offset":null,"line":null,"detail":"mismatch"}'
    jmp .end
.other:
    put '{"stage":"owner","code":'
    movzx eax,byte [sw_reason]
    call sw_decimal
    put ',"offset":'
    mov eax,[slot_offset]
    call sw_decimal
    put ',"vm":'
    mov eax,[slot_vm_error]
    call sw_decimal
    put '}'
    jmp .end
.null:
    put 'null'
.end:
    put '}'
    call sw_json_done
    mov eax,200
    ret

; A witness needs both observations and a sample taken under the new
; generation. Neither beacons nor a result message can confirm a repair.
sw_verify_observation:
    cmp byte [sw_cfg+7],2
    je .out
    cmp byte [rbx],3
    jne .out
    cmp dword [sw_values+V_HEALTH],2
    jne .check
    cmp qword [sw_values+V_GEN],1
    jne .out
    cmp dword [sw_values+V_CRC],0xc88fa686
    jne .out
    mov eax,[sw_values+V_CRC]
    cmp dword [sw_observed_crc],0
    jne .already
    mov [sw_observed_crc],eax
    call sw_observation_record
.already:
    mov rax,[sw_values+V_SAMPLE]
    mov [sw_samples_at_swap],rax
    ret
.check:
    cmp dword [sw_values+V_HEALTH],4
    jne .out
    cmp dword [sw_observed_crc],0
    je .out
    mov eax,[sw_values+V_CRC]
    cmp eax,[sw_observed_crc]
    je .out
    cmp qword [sw_values+V_GEN],2
    jne .out
    cmp qword [sw_values+V_SGEN],2
    jne .out
    cmp qword [sw_values+V_TEST],2501
    jne .out
    mov rdx,[sw_values+V_SAMPLE]
    cmp rdx,[sw_samples_at_swap]
    jbe .out
    mov rax,[sw_values+V_TPS]
    cmp rax,2500
%ifdef SWARM_HW
    mov edx,2500
    cmova rax,rdx
%else
    ja .out
%endif
    imul eax,100
    xor edx,edx
    mov ecx,2500
    div ecx
    cmp rax,[sw_values+V_BAR]
    jne .out
    cmp dword [sw_confirm],0
    jne .out
    mov eax,[sw_values+V_CRC]
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .confirm
    cmp qword [sw_values+V_BAR],0
    je .out
%ifdef SWARM_CINEMA
    cmp eax,0x0fb6e337
    jne .out
%endif
    call sw_live_verified
    mov eax,[sw_values+V_CRC]
.confirm:
%endif
    mov [sw_confirm],eax
    call sw_observation_record
.out:
    ret
sw_observation_record:
    mov byte [sw_dirty],1
    mov byte [sw_pair],3
    mov al,[sw_id]
    mov [sw_pair+1],al
    mov dword [sw_kind],7
    mov qword [sw_inc],1
    lea rdi,[sw_text]
    mov eax,[sw_values+V_HEALTH]
    lea rdx,[sw_states]
    call sw_cell_text
    put '   gen '
    number [sw_values+V_GEN]
    put '   crc '
    mov eax,[sw_values+V_CRC]
    call sw_crc_text
    mov byte [rdi],0
    jmp sw_record

; Doctor state: 0 discover, 1 fetched, 2 reserved/generated, 3 await
; receipt, 4 backoff after a signed rejection, 5 stopped.
sw_repair_next:
    xor eax,eax
    cmp byte [sw_cfg+7],2
    je .out
    cmp byte [sw_id],3
    je .owner
    cmp byte [sw_id],1
    jne .out
    cmp byte [rbx],3
    jne .out
    cmp dword [sw_confirm],0
    jne .out
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .auto
    cmp byte [sw_sos],1
    jne .out
.auto:
%endif
    cmp r13,[sw_doc_due]
    jb .out
    cmp byte [sw_doc_state],2
    je .post
    cmp byte [sw_doc_state],3
    je .fetch
    cmp byte [sw_doc_state],0
    jne .out
    cmp dword [sw_observed_crc],0
    je .out
.fetch:
    lea rax,[r13+500]
    mov [sw_doc_due],rax
    mov dword [rbp+L_ROUTE],FAULT_GET
    mov dword [sw_length],0
    mov eax,1
    ret
.post:
    mov dword [rbp+L_ROUTE],PATCH_POST
    mov byte [sw_doc_state],3
    lea rax,[r13+500]
    mov [sw_doc_due],rax
    lea rax,[sw_doc_patch]
    mov [sw_body],rax
    mov eax,[sw_doc_len]
    mov [sw_length],eax
.out:
    ret
.owner:
    cmp byte [rbx],1
    jne .out
    cmp byte [sw_result],1
    je .result
    cmp byte [sw_arm],1
    jne .out
    cmp byte [sw_sos],0
    jne .out
    ; LIVE is directional. A signed fault read proves that the
    ; doctor has finished its own status exchange. Never race its
    ; SEEN -> LIVE transition with the one-shot SOS.
    cmp qword [sw_expiry],0
    je .out
    mov byte [sw_sos],1
    mov dword [sw_kind],3
    lea rdi,[sw_text]
%ifdef SWARM_HW
    cmp byte [sw_cfg+7],4
    jne .demo
    call sw_live_sos
    jmp .send
.demo:
%endif
    put 'DEMO FAULT / TPS GRAPH',0
    jmp .send
.result:
    mov byte [sw_result],2
    mov dword [sw_kind],4
    lea rdi,[sw_text]
    movzx eax,byte [sw_health]
    lea rdx,[sw_states]
    call sw_cell_text
    put '  gen '
    mov rax,[active_bank]
    mov eax,[rax+S_GEN]
    call sw_decimal
    put '  crc '
    mov rax,[active_bank]
    mov eax,[rax+S_CRC]
    call sw_crc_text
    mov byte [rdi],0
.send:
    mov qword [sw_inc],1
    mov qword [sw_reply],0
    jmp sw_enqueue

sw_repair_reply:
    call sw_body_cursor
    cmp dword [sw_doc_try],0
    jne .ticket
    expect '{"v":1,"incident":1,"state":"FAULT","fault_code":101,"slot":"tps_bar","base_gen":1,"base_crc":"c88fa686",'
    expect '"base_sha":"'
    lea rdi,[sw_base]
    mov ecx,32
    call sw_unhex
    jc .bad
    expect '","source":"int main(int x) { return x / 2500 * 100; }","unit":"tps10","full":2500,"max_pct":100,'
    expect '"round":"floor","vectors":[[0,0,0],[25,1,0],[1250,50,0],[2499,99,0],[2500,100,100]],'
%ifdef SWARM_HW
    expect '"live":['
    call sw_parse_num
    jc .bad
    cmp rax,0xffffffff >> 1
    ja .bad
    mov r11d,eax
    expect ','
    call sw_parse_num
    jc .bad
    push rax
    mov edi,r11d
    call slot_ref
    pop rdx
    cmp rax,rdx
    jne .bad
    expect ','
    call sw_parse_num
    jc .bad
    cmp rax,100
    ja .bad
    expect '],"attempt":0,"tested":0,"reverse_ok":false,"last_error":null}'
%else
    expect '"live":[1250,50,0],"attempt":0,"tested":0,"reverse_ok":false,"last_error":null}'
%endif
    cmp rsi,r15
    jne .bad
    lea rdi,[sw_report]
    mov rsi,[sw_body]
    mov ecx,[sw_length]
    mov [sw_report_len],ecx
    rep movsb
    mov byte [sw_doc_state],1
    mov byte [sw_dirty],1
    jmp .ok
.ticket:
    expect '{"v":1,"incident":1,"attempt":'
    call sw_parse_num
    jc .bad
    mov edx,[sw_doc_try]
    cmp rax,rdx
    jne .bad
    expect ',"state":"'
    lea rdx,[sw_states]
    mov ecx,7
    call sw_enum
    jc .bad
    mov r11d,eax
    expect '","request_sha":"'
    lea rdi,[sw_scratch_hash]
    mov ecx,32
    call sw_unhex
    jc .bad
    expect '"'
    push rsi
    lea rsi,[sw_scratch_hash]
    lea rdi,[sw_doc_sha]
    call sw_equal32
    pop rsi
    jnz .bad
    cmp dword [rbp+L_ROUTE],PATCH_POST
    jne .result
    expect '}'
    cmp rsi,r15
    jne .bad
    jmp .ok
.result:
    cmp r11d,5
    jne .pending
    mov byte [sw_doc_state],5
    jmp .ok
.pending:
    cmp r11d,2
    jne .ok                          ; only a proven rejection can retry
    expect ',"fault_code":'
    call sw_parse_num
    jc .bad
%ifdef SWARM_HW
    cmp rax,102
    je .other_error
    cmp rax,103
    je .other_error
%endif
    cmp rax,104
    jne .bad
    expect ',"tested":'
    call sw_parse_num
    jc .bad
    cmp rax,2501
    ja .bad
    expect ',"reverse_ok":false,"gen":1,"crc32":"c88fa686","last_error":{"stage":"test","index":'
    call sw_parse_num
    jc .bad
    cmp rax,2500
    ja .bad
    mov r11,rax
    expect ',"x":'
    call sw_parse_num
    jc .bad
    cmp rax,r11
    jne .bad
    expect ',"expected":'
    call sw_parse_num
    jc .bad
    cmp rax,100
    ja .bad
    expect ',"actual":'
    call sw_parse_num
    jc .bad
    cmp rax,100
    ja .bad
    expect ',"vm":0,"offset":null,"line":null,"detail":"mismatch"}}'
%ifdef SWARM_HW
    jmp .receipt_end
.other_error:
    expect ',"tested":'
    call sw_parse_num
    jc .bad
    cmp rax,2501
    ja .bad
    expect ',"reverse_ok":false,"gen":1,"crc32":"c88fa686","last_error":{"stage":"'
    cmp rsi,r15
    jae .bad
    cmp byte [rsi],'m'
    jne .owner_error
    expect 'model","detail":"'
    lea rdx,[sw_refusals]
    mov ecx,4
    call sw_enum
    jc .bad
    expect '"}}'
    jmp .receipt_end
.owner_error:
    expect 'owner","code":'
    call sw_parse_num
    jc .bad
    expect ',"offset":'
    call sw_parse_num
    jc .bad
    expect ',"vm":'
    call sw_parse_num
    jc .bad
    expect '}}'
.receipt_end:
%endif
    cmp rsi,r15
    jne .bad
    lea rdi,[sw_doc_last]
    mov rsi,[sw_body]
    mov ecx,[sw_length]
    rep movsb
    mov byte [rdi],0
    mov byte [sw_doc_state],4
    lea rax,[r13+2000]
    mov [sw_doc_due],rax
.ok:
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
