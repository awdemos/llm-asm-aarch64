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
    put '],"live":[1250,50,'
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
    mov byte [sw_fault],0
    lea rax,[r13+5000]
    mov [sw_test_end],rax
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

sw_verify_observation:
    ret
sw_repair_next:
    xor eax,eax
    ret
sw_repair_reply:
    mov eax,1
    ret
