; SPDX-License-Identifier: MIT
; Q35 + std VGA, one GA102 on its own root port. Validate the actual
; firmware BAR descriptors, before enabling the device or touching MMIO.
sw_aborted: db 'SW NO-GO',13,10,0
sw_fw_ok: db 'SW CFG GOP S5 OK',13,10,0
sw_platform: db 'SW BAR0/1/3 16M/32G/32M GOP separate',13,10,0
sw_smoke: db 'SW SMOKE ',0
sw_draining: db 'SW DRAIN',13,10,0
sw_down: db 'SW FENCES FREE UNLOAD HALTED BME_OFF',13,10,0
sw_check_platform:
    cmp dword [sw_cfg],'SWC2'
    jne fail
    cmp qword [q35_ple_size],0
    je fail
    cmp dword [width],1280
    jne fail
    cmp dword [height],800
    jne fail
    cmp dword [pixel_format],1
    jne fail
    cmp byte [have_s5],1
    jne fail
    cmp word [pm1a],0
    je fail
    cmp dword [gop_owner],0x10       ; VGA, addr=02.0
    jne fail
    say sw_fw_ok
    cmp dword [ga102_count],1
    jne fail
    mov rbx,[gpu_pci_record]
    mov eax,[rbx]
    cmp eax,[gop_owner]
    je fail
    mov [sw_pci],rax
    cmp dword [rbx+4],0x220410de
    jne fail
    lea rsi,[pci_list]
    mov rdi,rbx
    sub rdi,rsi
    lea rdx,[bar_lengths]
    add rdi,rdx
    cmp qword [rdi+8],1<<24
    jne fail
    mov rdx,1<<35
    cmp [rdi+16],rdx
    jne fail
    cmp qword [rdi+32],1<<25
    jne fail
    mov rax,[rbx+8]
    test eax,eax
    jz fail
    test eax,0xffffff
    jnz fail
    mov rax,[rbx+16]
    cmp rax,rdx
    jb fail
    dec rdx
    test rax,rdx
    jnz fail
    mov rcx,[rbx+32]
    test rcx,rcx
    jz fail
    test ecx,0x1ffffff
    jnz fail
    xor rcx,rax
    cmp rcx,rdx
    jbe fail
    mov rdi,[gpu_ecam]
    test dword [rdi+16],15       ; BAR0 is 32-bit non-prefetchable memory
    jnz fail
    mov eax,[rdi+20]
    and eax,15
    cmp eax,12
    jne fail
    mov eax,[rdi+28]
    and eax,15
    cmp eax,12
    jne fail
    ; Direct root port at 00:04.0. Require the GPU on its secondary
    ; bus, BAR0 inside the non-prefetchable window and both 64-bit
    ; BARs fully inside its prefetchable window and CPUID GPA width.
    mov rsi,[mcfg]
    mov rsi,[rsi+44]
    add rsi,0x20000
    cmp word [rsi+10],0x0604
    jne fail
    movzx eax,byte [rsi+25]
    cmp al,[rbx+1]
    jne fail
    cmp byte [rbx],0
    jne fail
    movzx eax,word [rsi+32]
    and eax,0xfff0
    shl eax,16
    cmp [rbx+8],rax
    jb fail
    movzx eax,word [rsi+34]
    shl eax,16
    or eax,0xfffff
    mov rdx,[rbx+8]
    add rdx,0xffffff
    cmp rdx,rax
    ja fail
    mov eax,[rsi+40]
    shl rax,32
    movzx edx,word [rsi+36]
    and edx,0xfff0
    shl edx,16
    or rax,rdx
    cmp [rbx+16],rax
    jb fail
    cmp [rbx+32],rax
    jb fail
    mov eax,[rsi+44]
    shl rax,32
    movzx edx,word [rsi+38]
    shl edx,16
    or edx,0xfffff
    or rax,rdx
    mov rdx,(1<<35)-1
    add rdx,[rbx+16]
    jc fail
    cmp rdx,rax
    ja fail
    mov rdx,[rbx+32]
    add rdx,0x1ffffff
    jc fail
    cmp rdx,rax
    ja fail
    mov rdi,rax
    mov eax,0x80000008
    cpuid
    mov cl,al
    shr rdi,cl
    jnz fail
    say sw_platform
    ret

; Called from engine and fence polling. The only BSP uses a private
; aligned XSAVE frame (x87/SSE/AVX). No job, model or WM entry here.
sw_preserve_io:
    pushfq
    cmp byte [sw_online],1
    jne .out
    push rax
    call net_now_ms
    cmp rax,[sw_last_poll]
    je .early
    mov [sw_last_poll],rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov rbp,rsp
    sub rsp,896
    and rsp,-64
    cld
    lea rdi,[rsp+512]
    xor eax,eax
    mov ecx,8
    rep stosq
    mov eax,7
    xor edx,edx
    xsave64 [rsp]
    call swarm_io_step
    mov eax,7
    xor edx,edx
    xrstor64 [rsp]
    leave
    pop r15
    pop r14
    pop r13
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
.early:
    pop rax
.out:
    popfq
    ret

; Telemetry sampled at a decode boundary. Reject invalid or dangerous
; readings. PGRAPH is a wait-loop sample fraction, not a clock counter.
%include "swarm/ga102_therm.inc"
%include "swarm/decode_rate.inc"
sw_measure:
    mov rdi,[gpu_bar0]
    mov eax,[rdi+0x20460]
    mov [sw_therm_raw],eax       ; retain the exact sample for the error path
    sw_ga102_die
    mov [sw_die],rax
    mov rcx,[hud_wait_tot]
    test rcx,rcx
    jz .instant
    mov rax,[hud_wait_busy]
    imul rax,100
    xor edx,edx
    div rcx
    jmp .busy
.instant:
    mov eax,[rdi+0x400700]
    and eax,1
    imul eax,100
.busy:
    mov [sw_wait_pct],rax
    mov qword [hud_wait_tot],0
    mov qword [hud_wait_busy],0
    mov rax,[m1_usable_fb]
    shr rax,20
    mov [sw_total],rax
    mov rdx,[m2_vram_limit]
    sub rdx,[m2_vram_cur]
    jc sw_bad_vram_range
    shr rdx,20
    sub rax,rdx
    jbe sw_bad_vram_used
    mov [sw_used],rax
    call net_now_ms
    mov [sw_hw_stamp],rax
    ret

; Use the actual ChatML family token IDs. No system history, tools or HTTP
; callback. Prompt bytes <=1400 leave ample room even with byte fallback.
sw_begin:
    mov byte [sw_infer],1
%ifdef SWARM_CINEMA
    inc qword [sc_turns]
%endif
    push rsi
    push rdi
    call llm_hal_reset
    pop rdx
    pop rcx
    cmp rcx,1400
    ja sw_bad_prompt_len
    mov rdi,[agent_fam_ptr]
    mov esi,CHAT_ROLE_USER
    lea r8,[agent_tok_ids]
    mov r9d,16384
    call chat_fam_emit_turn
    mov rbx,rax
    mov rdi,[agent_fam_ptr]
    mov esi,1
    lea rdx,[agent_tok_ids]
    lea rdx,[rdx+rbx*4]
    mov ecx,16384
    sub rcx,rbx
    call chat_fam_emit_asst_open
    lea rsi,[rbx+rax]
    lea rax,[rsi+544]
    cmp rax,[llm_info_cur+LLM_INFO_CTX_MAX]
    ja sw_bad_ctx_limit
    lea rdi,[agent_tok_ids]
    call llm_hal_prefill
    call llm_hal_greedy_head
    mov [sw_token],eax
    mov byte [sw_infer],2
    mov dword [sw_ntok],0
    mov dword [sw_out_len],0
    mov byte [sw_output],0
    ret

; One synchronously fenced decode step. Feed raw bytes into a bounded
; response, and independently into a printable four-line GOP window.
%include "swarm/live.inc"
%ifdef SWARM_CINEMA
%include "swarm/cinema_view.inc"
%include "swarm/cinema.inc"
%endif
sw_decode:
    mov edi,[sw_token]
    call llm_hal_decode_piece
    mov rsi,rax
    mov rcx,rdx
    cmp byte [sw_cfg+7],4
    jne .append
    push rsi
    push rcx
%ifdef SWARM_CINEMA
    call sc_piece
    mov rcx,[rsp]
    mov rsi,[rsp+8]
%endif
    call sw_live_piece
    pop rcx
    pop rsi
    cmp byte [sw_tok_tag],'B'
    jne .append
    mov dword [sw_out_len],0
.append:
    mov eax,[sw_out_len]
    add rax,rcx
    cmp rax,512
    ja .too_long
    mov edi,[sw_out_len]
    mov [sw_out_len],eax
    lea r8,[sw_output]
    add rdi,r8
    mov edx,[sw_display_pos]
    lea r8,[sw_display]
.bytes:
    test rcx,rcx
    jz .end
    lodsb
    stosb
    cmp al,32
    jb .replace
    cmp al,126
    jbe .char
.replace:
    mov al,' '
.char:
    mov [r8+rdx],al
    inc edx
    cmp edx,344
    jb .next
    push rsi
    push rdi
    push rcx
    lea rsi,[r8+86]
    mov rdi,r8
    mov ecx,258
    rep movsb
    mov edx,258
    pop rcx
    pop rdi
    pop rsi
.next:
    dec rcx
    jmp .bytes
.end:
    mov byte [rdi],0
    mov [sw_display_pos],edx
    mov edi,[sw_token]
    lfence
    rdtsc
    shl rdx,32
    or rax,rdx
    mov [sw_decode_start],rax
    call llm_hal_decode_step
    mov [sw_token],eax
    lfence
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,[sw_decode_start]
    jbe sw_bad_decode_tsc
    mov rdi,rax
    mov rsi,[net_tsc_per_ms]
    call sw_decode_rate
    mov [sw_raw],rax
    inc dword [sw_ntok]
    call sw_measure
    call sw_push_sample
    test rax,rax
    js sw_bad_sample
    clc
    ret
.too_long:
    stc
    ret

sw_story: db 'Describe the journey of a photon from the Sun to an ocean reef. Write a detailed narrative in English.'
sw_story_len equ $-sw_story
sw_story_begin:
    cmp byte [sw_cfg+7],4
    jne .legacy
    mov byte [sw_tok_tag],'B'
    lea rdi,[sw_monitor]
    mov esi,sw_monitor_len
    jmp sw_begin
.legacy:
    lea rdi,[sw_story]
    mov esi,sw_story_len
    jmp sw_begin

sw_hardware_run:
    mov byte [draw_enabled],0
    cmp byte [net_up],1
    jne sw_bad_net_init
    call llm_hal_refresh_info
    mov rdi,[llm_info_cur+LLM_INFO_ARCH_PTR]
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    mov edx,[llm_info_cur+LLM_INFO_FAMILY_ID]
    call chat_fam_select
    mov [agent_fam_ptr],rax
    mov byte [agent_no_think],1
    mov dword [os_theme+TH_GRID],0x253649
    mov dword [os_theme+TH_DIM],0x9caabb
    mov dword [os_theme+TH_BORDER],0x345566
    cmp byte [sw_id],3
    jne .smoke
    cmp byte [sw_cfg+6],1
    jne sw_bad_owner_cfg
    call slot_seed
    test eax,eax
    jz sw_bad_seed
    call sw_seal_a
    call sw_baseline
    test eax,eax
    jz sw_bad_baseline
.smoke:
%ifdef SWARM_CINEMA
    call tui_probe_hw_info
%endif
    call sw_story_begin
    mov byte [sw_tok_tag],'S'
.more:
    mov eax,[sw_token]
    cmp eax,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je sw_bad_smoke_eos
    call sw_decode
    jc sw_bad_smoke_len
    cmp dword [sw_ntok],16
    jb .more
    cmp dword [sw_out_len],0
    je sw_bad_smoke_empty
    say sw_smoke
    say sw_output
    call nl
    say sw_sensor
    mov rax,[sw_die]
    call print_dec
    say sw_d_therm
    mov eax,[sw_therm_raw]
    call hex
    say sw_d_raw
    mov rax,[sw_raw]
    call print_dec
    say sw_d_busy
    mov rax,[sw_wait_pct]
    call print_dec
    say sw_d_used
    mov rax,[sw_used]
    call print_dec
    call nl
    mov byte [sw_health],1
    cmp byte [sw_id],3
    jne .ready
    mov edi,[sw_raw]
    call slot_ref
    cmp al,[hud_tps_hist+31]
    je sw_bad_fault_test
%ifdef SWARM_CINEMA
    jmp .ready
%endif
    mov byte [sw_fault],1
    mov byte [sw_health],2
    mov word [sw_code],101
.ready:
    mov byte [sw_dirty],1
    call sw_ui_update
    call sim_render
    say sim_ready
    movzx eax,byte [sw_id]
    call print_dec
    call nl
    call net_now_ms
    mov [sw_last],rax
    mov byte [sw_online],1
    mov byte [sw_tok_tag],'B'
    cmp byte [sw_cfg+7],4
    jne .loop
    mov byte [sw_infer],0
.loop:
    call swarm_io_step
    call swarm_job_step
    cmp byte [sw_stop],0
    jne sw_shutdown
    cmp byte [net_up],1
    jne sw_bad_net_lost
    cmp byte [sw_fence_failed],0
    jne sw_bad_fence
    call net_now_ms
    cmp byte [sw_dirty],0
    jne .draw
    cmp rax,[sw_draw]
    jb .work
.draw:
    add rax,100
    mov [sw_draw],rax
    inc qword [sw_rendered]
    call sw_ui_update
    call sim_render
    cmp byte [sw_dirty],0
    je .stats
    call sw_event
.stats:
    call sw_live_tel
    call net_now_ms
    cmp rax,[sw_log]
    jb .work
    add rax,500
    mov [sw_log],rax
    call sw_stats
.work:
    cmp byte [sw_cfg+7],4
    jne .legacy
    cmp byte [sw_id],3
    jne .loop
%ifdef SWARM_CINEMA
    cmp byte [sc_phase],2
    je .active
%endif
    cmp byte [sw_go],0
    je .loop
    cmp byte [sw_talk],0
    je .active
    mov byte [sw_infer],0
    jmp .loop
.active:
    mov byte [sw_infer],2
.legacy:
    cmp byte [sw_id],1
    jne .non_doctor
    cmp byte [sw_doc_state],0
    jne .loop
.non_doctor:
    cmp byte [sw_staged],1
    je .loop
    cmp byte [sw_staged],2
    je .loop
    mov eax,[sw_token]
    cmp eax,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .again
    call sw_decode
    jnc .loop
.again:
    call sw_story_begin
    jmp .loop

; Only the failed branch writes COM1. Do not re-read MMIO on the
; failure path. bar0_therm is zero until the first sample is taken.
%macro sw_fail_site 1
    %defstr %%code %1
sw_bad_ %+ %1:
    lea rdi,[rel %%msg]
    jmp sw_bad_run
%%msg: db 'SW NO-GO code=',%%code,0
%endmacro
sw_fail_site therm_read
sw_fail_site therm_valid
sw_fail_site therm_zero
sw_fail_site therm_limit
sw_fail_site vram_range
sw_fail_site vram_used
sw_fail_site prompt_len
sw_fail_site ctx_limit
sw_fail_site decode_tsc
sw_fail_site piece
sw_fail_site dialog
sw_fail_site sample
sw_fail_site net_init
sw_fail_site owner_cfg
sw_fail_site seed
sw_fail_site baseline
sw_fail_site smoke_eos
sw_fail_site smoke_len
sw_fail_site smoke_empty
sw_fail_site fault_test
sw_fail_site net_lost
sw_fail_site fence
%unmacro sw_fail_site 1

sw_sensor:   db 'SW SENSOR die_c=',0
sw_d_busy:   db ' busy_pct=',0
sw_d_used:   db ' used_mib=',0
sw_d_net:    db ' net=',0
sw_d_ntok:   db ' ntok=',0
sw_d_raw:    db ' raw=',0
sw_d_therm:  db ' bar0_therm=',0
sw_d_cur:    db ' vram_cur=',0
sw_d_lim:    db ' vram_lim=',0
sw_d_fb:     db ' usable_fb=',0
sw_d_ctx:    db ' ctx=',0
sw_d_id:     db ' node=',0
sw_bad_run:
    call puts
    say sw_d_net
    movzx eax,byte [net_up]
    call print_dec
    say sw_d_ntok
    mov eax,[sw_ntok]
    call print_dec
    say sw_d_raw
    mov rax,[sw_raw]
    call print_dec
    say sw_d_therm
    mov eax,[sw_therm_raw]
    call hex
    field sw_d_cur,[m2_vram_cur]
    field sw_d_lim,[m2_vram_limit]
    field sw_d_fb,[m1_usable_fb]
    say sw_d_ctx
    mov rax,[llm_info_cur+LLM_INFO_CTX_MAX]
    call print_dec
    say sw_d_id
    movzx eax,byte [sw_id]
    call print_dec
    call nl

; Local COM1 'q' is observed only between HAL calls, never inside RX.
sw_shutdown:
    say sw_draining
    mov byte [sw_online],0
    mov byte [net_up],0
    mov byte [sw_arm],0
    mov byte [sw_staged],0
    cmp byte [sw_fence_failed],0
    jne .unsafe
    ; Compute HAL synchronously waits on each forward. Recheck last
    ; copy semaphore and disable the compute group before freeing root.
    lea rdi,[m2_pb_buf+0x8000]
    mov rsi,[m2_sem_seq]
    call m2_wait_u64
    test eax,eax
    jz .unsafe
    mov dword [m2_params],0
    mov edi,M2_H_CLIENT
    mov esi,M2_H_CHGRP
    mov edx,M2_CTRL_GPFIFO_SCHEDULE
    lea rcx,[m2_params]
    mov r8d,3
    call m2_rm_control
    test eax,eax
    jz .unsafe
    lea rdi,[m2_params]
    mov dword [rdi],M2_H_CLIENT
    mov dword [rdi+4],0
    mov dword [rdi+8],M2_H_CLIENT
    mov dword [rdi+12],0
    mov esi,16
    mov edx,10                         ; RM_FREE, NVOS00
    call m2_rpc_call
    test eax,eax
    jz .unsafe
    cmp dword [gsp_rx_wire+60],0
    jne .unsafe
    lea rdi,[m2_params]
    mov qword [rdi],0
    mov esi,8
    mov edx,47                         ; UNLOADING_GUEST_DRIVER
    call m2_rpc_call
    test eax,eax
    jz .unsafe
    mov rbx,[gpu_bar0]
    call net_now_ms
    lea r12,[rax+6000]
.wait:
    call net_now_ms
    cmp rax,r12
    jae .unsafe
    mov eax,[rbx+GSP_FLCN_BASE+FLCN_MAILBOX0]
    cmp eax,-1
    je .unsafe
    bt eax,31
    jnc .wait
    mov eax,[rbx+GSP_RISCV_BASE+RISCV_CPUCTL]
    cmp eax,-1
    je .unsafe
    test al,0x10
    jz .wait
    mov rdi,[net_ecam]
    and word [rdi+4],0xfffb
    mov rdi,[gpu_ecam]
    and word [rdi+4],0xfffb
    test word [rdi+4],4
    jnz .unsafe
    say sw_down
    jmp poweroff
.unsafe:
    say sw_aborted
    jmp halt

; Outside the I/O dispatcher. Keep the original signed report and prior
; receipt separate from all HTTP scratch used during forward.
%include "swarm/prompt.inc"
sw_generate:
    mov byte [sw_tok_tag],'D'
%ifdef SWARM_CINEMA
    call sc_render
%endif
    call sw_prepare_prompt
    call net_now_ms
    add rax,30000
    mov [sw_until],rax
    call sw_begin
.next:
    call net_now_ms
    cmp rax,[sw_until]
    jae .timeout
    mov eax,[sw_token]
    cmp eax,[llm_info_cur+LLM_INFO_TOK_IM_END]
    je .eos
    mov eax,96
    cmp byte [sw_cfg+7],4
    jne .limit
    mov eax,144
.limit:
    cmp dword [sw_ntok],eax
    jae .length
    call sw_decode
    jc .length
    call sw_local_input
    cmp byte [sw_stop],0
    jne sw_shutdown
    call net_now_ms
    cmp rax,[sw_draw]
    jb .next
    add rax,100
    mov [sw_draw],rax
    call sw_ui_update
    call sim_render
    call sw_live_tel
    jmp .next
.eos:
    mov edi,eax
    call llm_hal_commit_last
    lea rsi,[sw_output]
    mov ecx,[sw_out_len]
    call sw_extract
    jmp .done
.timeout:
    mov byte [sw_refused],4
    jmp .done
.length:
    mov byte [sw_refused],2
.done:
    mov byte [sw_infer],0
    lea rdi,[sw_log_buf]
%ifdef SWARM_CINEMA
    push rdi
    sc_print CTAG_TEXT,10
    pop rdi
%endif
    put 'SW ANSWER '
    mov eax,[sw_doc_try]
    call sw_decimal
    put ' '
    mov eax,[sw_ntok]
    call sw_decimal
    put ' '
    movzx eax,byte [sw_refused]
    call sw_decimal
    put ' '
    lea rsi,[sw_doc_expr]
    call sw_string
    put 13,10,0
    say sw_log_buf
    jmp llm_hal_reset

%include "swarm/extract.inc"
