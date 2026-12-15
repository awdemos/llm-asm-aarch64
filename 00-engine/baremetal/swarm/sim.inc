; SPDX-License-Identifier: MIT
%ifdef SWARM_SIM
; No host builtins in the slot profile, even on a compiler regression.
tc_os_call:
    jmp halt
sim_ebs: db 'SWARM CPU_SIM post-EBS',13,10,0
%endif
sim_ready: db 'SW READY 8086:100E ',0
sim_fail: db 'SW OFFLINE',13,10,0
sim_stat: db 'SW STAT',0
%ifdef SWARM_SIM
swarm_main:
    lea rdi,[stack_top-65536]
    mov eax,0xa75bc31d
    mov ecx,16384
    rep stosd
    cmp dword [width],1280
    jb .fail
    cmp dword [height],800
    jb .fail
    cmp dword [pixel_format],1
    jne .fail
    mov byte [sw_health],1
    say sim_ebs
    mov byte [draw_enabled],0
    call net_stack_init
    test eax,eax
    jz .fail
    cmp byte [sw_id],3
    jne .ready
    cmp byte [sw_cfg+6],1
    jne .ready
    call slot_seed
    test eax,eax
    jz .fail
    mov edi,1250
    call slot_sample
    test rax,rax
    js .fail
    mov rbx,rax
    mov edi,1250
    call slot_ref
    cmp rax,rbx
    je .ready
    mov byte [sw_fault],1
    mov byte [sw_health],2
    mov word [sw_code],101
    call sw_new_sample
    call sw_seal_a
    call sw_baseline
    test eax,eax
    jz .fail
.ready:
    mov dword [os_theme+TH_GRID],0x253649
    mov dword [os_theme+TH_DIM],0x9caabb
    mov dword [os_theme+TH_BORDER],0x345566
    call sw_ui_update
    call sim_render
    mov byte [sw_dirty],1
    say sim_ready
    movzx eax,byte [sw_id]
    call print_dec
    call nl
    movzx ecx,byte [sw_id]
    imul ecx,137
    call net_now_ms
    mov [sw_last],rax
    cmp byte [sw_fault],0
    jne .immediate
    add rax,rcx
.immediate:
    mov [sw_next],rax
.loop:
    call swarm_io_step
    call swarm_job_step
    cmp byte [net_up],0
    je .fail
    call net_now_ms
    cmp byte [sw_dirty],0
    jne .redraw
    cmp rax,[sw_draw]
    jb .work
.redraw:
    add rax,100
    mov [sw_draw],rax
    inc qword [sw_rendered]
    cmp qword [active_bank],0
    je .render
    ; Synthetic sample only. No weights, no hardware telemetry.
    call sw_new_sample
.render:
    call sw_ui_update
    call sim_render
    cmp byte [sw_dirty],0
    je .clock
    call sw_event
.clock:
    call net_now_ms
    cmp rax,[sw_log]
    jb .work
    add rax,500
    mov [sw_log],rax
    call sw_stats
.work:
%ifdef SWARM_CI
    ; Simulate a long job sliced at 2ms service boundaries.
    mov ebx,32
.chunk:
    call net_now_ms
    lea r12,[rax+2]
    mov rdx,rax
.compute:
    mov ecx,1024
.spin:
    imul rdx,rdx,1664525
    add rdx,1013904223
    dec ecx
    jnz .spin
    call net_now_ms
    cmp rax,r12
    jb .compute
    call swarm_io_step
    dec ebx
    jnz .chunk
%else
    pause
%endif
    jmp .loop
.fail:
    say sim_fail
    jmp halt

sw_new_sample:
    mov qword [sw_raw],1250           ; synthetic decode source, CPU_SIM
%endif
sw_push_sample:
    mov rdi,[sw_raw]
    call tui_push_tps_sample
    test rax,rax
    js .out
    inc qword [sw_sample]
    mov rax,[active_bank]
%ifdef SWARM_HW
    test rax,rax
    jz .stamp
%endif
    mov eax,[rax+S_GEN]
    mov [sw_sample_gen],eax
.stamp:
    call net_now_ms
    mov [sw_sample_ms],rax
.out:
    ret

; End-to-end sequence in local experimental Ethernet frames, CI only.
%ifdef SWARM_CI
sw_probe_rx:
    cmp esi,64
    jne .out
    mov rax,[rdi+14]
    mov rdx,rax
    sub rdx,[sw_probe_seq]
    dec rdx
    jz .ok
    inc qword [sw_missing]
.ok:
    mov [sw_probe_seq],rax
    inc qword [sw_probes]
.out:
    ret
%endif

; Record time only after complete drains. Residual DD is retried immediately.
; SysV, no recursion, no ordinary HTTP dispatcher.
swarm_io_step:
    cmp byte [net_up],0
    je .out
    cmp byte [sw_io_busy],0
    jne .out
    mov byte [sw_io_busy],1
    push rbx
    mov rbx,[net_mmio]
    mov eax,[rbx+E1000_ICR]
    test eax,1<<6
    jz .drain
    inc qword [sw_overflow]
.drain:
    call net_now_ms
    add rax,4
    mov [sw_deadline],rax
    mov dword [sw_limit],128
.retry:
    call net_poll_rx_only
    mov eax,128
    sub eax,[sw_limit]
    cmp rax,[sw_peak]
    jbe .check
    mov [sw_peak],rax
.check:
    lea rbx,[net_rx_ring]
    mov eax,[net_rx_cur]
    shl eax,4
    test byte [rbx+rax+12],1
    jz .empty
    ; A NIC can set DD between the poller's empty read and this check.
    ; Re-enter only the RX loop, sharing both original bounds.
    inc qword [sw_rechecks]
    cmp dword [sw_limit],0
    je .exhausted
    call net_now_ms
    cmp rax,[sw_deadline]
    jb .retry
.exhausted:
    inc qword [sw_budget]
    jmp .age
.empty:
    call net_now_ms
    mov rdx,rax
    sub rdx,[sw_last]
    mov [sw_last],rax
    cmp rdx,[sw_max]
    jbe .bin
    mov [sw_max],rdx
.bin:
    mov ecx,101
    cmp rdx,rcx
    cmova rdx,rcx
    lea rbx,[sw_hist]
    inc qword [rbx+rdx*8]
.age:
    mov byte [sw_live],0
    call net_now_ms
    lea rbx,[peer_table]
    mov ecx,3
.peer:
    cmp byte [rbx+1],0
    je .next
    cmp byte [rbx+1],REJOIN_REQUIRED
    je .next
    mov rdx,rax
    sub rdx,[rbx+32]
    cmp rdx,3000
    jb .fresh
    cmp byte [rbx+1],LIVE
    je .stale
    cmp byte [rbx+1],SEEN
    jne .offline
.stale:
    mov byte [rbx+1],STALE
    mov [sw_stale_age],rdx
.offline:
    cmp rdx,6000
    jb .next
    cmp byte [rbx+1],OFFLINE
    je .next
    mov byte [rbx+1],OFFLINE
    mov [sw_offline_age],rdx
    jmp .next
.fresh:
    cmp byte [rbx+1],LIVE
    jne .next
    mov rdx,rax
    sub rdx,[rbx+40]
    cmp rdx,6000
    jb .live
    mov byte [rbx+1],SEEN
    jmp .next
.live:
    inc byte [sw_live]
.next:
    add rbx,128
    dec ecx
    jnz .peer
    cmp byte [net_up],0
    je .done
%ifdef SWARM_HW
    cmp byte [sw_quiet],0
    jne .done
%endif
    cmp rax,[sw_next]
    jb .done
    call sw_beacon
.done:
    call sw_rpc_step
    pop rbx
    mov byte [sw_io_busy],0
.out:
    ret

%macro sw_number 1
    mov al,' '
    call emit
    mov rax,%1
    call print_dec
%endmacro
sw_stats:
    push rbx
    push r12
    lea rdi,[stack_top-65536]
    mov eax,0xa75bc31d
    mov ecx,16384
    repe scasd
    lea rax,[rcx*4+4]
    mov [sw_stack],rax
    say sim_stat
    sw_number [sw_last]
    sw_number [sw_dd]
    sw_number [net_rx_pkts]
    sw_number [sw_bad]
    sw_number [sw_overflow]
    sw_number [sw_busy]
    sw_number [sw_budget]
    sw_number [sw_rechecks]
    sw_number [sw_peak]
    sw_number [sw_max]
    sw_number [sw_probes]
    sw_number [sw_probe_seq]
    sw_number [sw_missing]
    sw_number [sw_accept]
    sw_number [sw_reject]
    sw_number [sw_gap]
    sw_number [sw_rendered]
    sw_number [sw_stale_age]
    sw_number [sw_offline_age]
    sw_number [sw_stack]
    sw_number [sw_records]
    mov eax,[sw_tcb_count]
    mov r12,rax
    sw_number r12
    lea rbx,[sw_hist]
    xor eax,eax
    mov ecx,102
.total:
    add rax,[rbx+rcx*8-8]
    loop .total
    imul rax,99
    add rax,99
    xor edx,edx
    mov ecx,100
    div rcx
    xor r12d,r12d
.bin:
    sub rax,[rbx+r12*8]
    jbe .found
    inc r12
    jmp .bin
.found:
    sw_number r12
    lea rbx,[peer_table]
    mov r12d,3
.peer:
    mov al,' '
    call emit
    movzx eax,byte [rbx+1]
    call print_dec
    sw_number [rbx+32]
    sw_number [rbx+24]
    add rbx,128
    dec r12d
    jnz .peer
    pop r12
    pop rbx
    jmp nl
