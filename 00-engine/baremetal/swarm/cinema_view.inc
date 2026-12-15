; SPDX-License-Identifier: MIT
; Use the OS log and its semantic replay directly. The ordinary emit
; path is kept serial-only for machine-readable telemetry.
%macro sc_print 2-*
    lea rdi,[sw_ui_buf]
    %rotate 1
    %rep %0-1
        put %1
        %rotate 1
    %endrep
    mov byte [rdi],0
    mov edi,%1
    call sc_line
%endmacro

sc_line:
    call wm_chat_set_tag
    lea rsi,[sw_ui_buf]
    xor ecx,ecx
.len:
    cmp byte [rsi+rcx],0
    je sc_write
    inc ecx
    jmp .len

sc_write:
    push r12
    push r14
    mov r12,rsi
    lea r14,[rsi+rcx]
.loop:
    cmp r12,r14
    jae .out
    mov al,[r12]
    inc r12
    cmp al,10
    je .nl
    cmp al,32
    jb .loop
    cmp al,126
    ja .loop
    cmp al,' '
    jne .glyph
    cmp dword [cursor_x],24
    je .loop
    cmp dword [cursor_x],24+38*16
    jb .glyph
.nl:
    mov al,13
    call glyph
    mov al,10
.glyph:
    call wm_chat_log_push
    call glyph
    jmp .loop
.out:
    pop r14
    pop r12
    ret

sc_piece:
    cmp byte [sw_tok_tag],'S'
    je .out
    cmp byte [sw_tok_tag],'B'
    je .out
    cmp dword [sw_ntok],0
    jne sc_write
    push rsi
    push rcx
    cmp byte [sw_tok_tag],'P'
    jne .prefix
    cmp byte [sw_id],3
    jne .prefix
    mov eax,[chat_log_head]
    mov [sc_chapter],eax
.prefix:
    sc_print CTAG_AI,10,'Qwen4> '
    mov edi,CTAG_TEXT
    call wm_chat_set_tag
    pop rcx
    pop rsi
    jmp sc_write
.out:
    ret

sc_names:
    cell 'LOCAL'
    cell 'DOCTOR'
    cell 'WITNESS'
    cell 'OWNER'
sc_identity:
    put 'SWARM #'
    movzx eax,byte [sw_id]
    call sw_decimal
    put ' '
    movzx eax,byte [sw_id]
    lea rdx,[sc_names]
    call sw_cell_text
    ret

; Replace only the model badge and network detail in the normal WM.
sc_badge:
    line_start
    put 'Qwen4-35B'
    line_end 142,13,[os_theme+TH_TEXT]
    line_start
    call sc_identity
    line_end 142,25,[os_theme+TH_TEXT]
    ret

sc_network:
    line_start
    put 'NET: SWARM 10.77.0.1'
    movzx eax,byte [sw_id]
    call sw_decimal
    cmp byte [sw_live],2
    jne .boot
    put '  LIVE  CRC '
    mov eax,[sw_ui_crc]
    call sw_crc_text
    jmp .state
.boot:
    put '  SYNC'
.state:
    put '  '
    cmp dword [sw_confirm],0
    je .own
    put 'VERIFIED'
    jmp .draw
.own:
    movzx eax,byte [sw_health]
    lea rdx,[sw_states]
    call sw_cell_text
.draw:
    line_end HUD_IN_X,734,[os_theme+TH_ACCENT]
    ret

; Redraw into write-back RAM first. A single sequential transfer to
; the standard VGA surface avoids replaying the log directly in MMIO.
sc_redraw:
    cmp dword [stride],1280
    jne sw_bad_dialog
    push qword [fb]
    lea rax,[sc_surface]
    mov [fb],rax
    mov byte [draw_enabled],1
    call wm_redraw_all
    mov byte [draw_enabled],0
    pop rdi
    mov [fb],rdi
    call sc_clock
    mov [sc_paint],rax
    lea rsi,[sc_surface]
    mov ecx,1280*800/2
    rep movsq
    ret

sc_clock:
    lfence
    rdtsc
    shl rdx,32
    or rax,rdx
    ret

sc_theme:
    call sc_clock
    mov [sc_palette],rax
    call os_theme_apply_preset
    test eax,eax
    jz sw_bad_dialog
    cmp byte [sw_health],4
    jne .changed
    mov dword [os_theme+TH_BG_CHAT],0x04191c
    mov dword [os_theme+TH_BG_PANEL],0x07262b
    mov dword [os_theme+TH_ACCENT],0x48ffe2
    mov dword [os_theme+TH_BORDER_FOCUS],0x48ffe2
    mov dword [os_theme+TH_TPS_BODY],0x1fd8b2
    mov dword [os_theme+TH_AMBER],0x90fff1
.changed:
    call sc_clock
    sub rax,[sc_palette]
    push rax
    call sc_redraw
    sfence
    call sc_clock
    sub rax,[sc_palette]
    push rax
    lea rdi,[sw_live_line]
    put 'SW THEME '
    mov rax,[rsp+8]
    call sw_decimal
    put ' '
    pop rax
    call sw_decimal
    pop rax
    put ' '
    number [net_tsc_per_ms]
    put ' '
    mov rax,[sc_paint]
    sub rax,[sc_palette]
    call sw_decimal
    jmp sw_live_finish

; Only committed records are rendered, never HTTP scratch. Keep the
; raw token log, wire bytes and local status text distinct.
sc_messages:
    mov rax,[sc_seen]
    cmp rax,[sw_records]
    jae .out
    inc qword [sc_seen]
    and eax,15
    shl eax,8
    lea rbx,[sw_history]
    add rbx,rax
    mov al,[sw_id]
    cmp [rbx+1],al
    jne sc_messages
    cmp word [rbx+2],7
    jae sc_messages
    cmp word [rbx+2],3
    jne .incoming
    call sc_page
    call sc_redraw
.incoming:
    cmp word [rbx+2],2
    jne .header
    cmp byte [rbx],3
    jne .header
    mov eax,[chat_log_head]
    mov [sc_chapter],eax
.header:
    line_start
    put 10,'[RX '
    cmp word [rbx+2],3
    jne .patch
    put 'SOS '
.patch:
    cmp word [rbx+2],5
    jne .peer
    put 'PATCH '
.peer:
    put '<- Node '
    movzx eax,byte [rbx]
    call sw_decimal
    put '] HMAC OK',10,0
    mov edi,CTAG_TEAL
    call sc_line
    line_start
    put 'Node '
    movzx eax,byte [rbx]
    call sw_decimal
    put '> ',0
    mov edi,CTAG_YOU
    call sc_line
    line_start
    lea rsi,[rbx+8]
    call sw_string
    put 10,0
    mov edi,CTAG_TEXT
    call sc_line
    cmp word [rbx+2],1
    jne sc_messages
    sc_print CTAG_LIME,10,'Swarm> DIALOG COMPLETE',10
    jmp sc_messages
.out:
    ret

; At the incident boundary start a new WM page with the Owner's
; roll call. Keep old bytes in the log ring. Scrolling multiple full
; screen rows by reading uncached VGA memory can stall e1000 polling.
sc_page:
    mov eax,[chat_log_head]
    sub eax,[sc_chapter]
    and eax,CHAT_LOG_MASK
    mov [chat_log_count],eax
    ret

sc_status:
    mov al,[sw_health]
    cmp al,[sc_phase_ui]
    je .verify
    mov [sc_phase_ui],al
    cmp al,2
    je .fault
    cmp al,3
    je .patching
    cmp al,4
    je .healed
    ret
.fault:
    call sc_page
    lea rdi,[k_th_n_doom]
    mov esi,4
    call sc_theme
    sc_print CTAG_RED,10,'Swarm> FAULT / TPS GRAPH',10
    line_start
    lea rsi,[slot_a+S_SRC]
    call sw_string
    put 10
    mov eax,[sw_misses]
    call sw_decimal
    put ' / 2501 inputs failed',10,0
    mov edi,CTAG_AMBER
    jmp sc_line
.patching:
    lea rdi,[k_th_n_amber]
    mov esi,5
    call sc_theme
    sc_print CTAG_AMBER,10,'Swarm> PATCHING / Tiny C / Bank B',10
    ret
.healed:
    lea rdi,[k_th_n_matrix]
    mov esi,6
    call sc_theme
    line_start
    put 'FORWARD '
    mov eax,[sw_tested]
    call sw_decimal
    put '/2501 PASS',10,'REVERSE '
    mov eax,[slot_b+S_REV]
    call sw_decimal
    put '/2501 PASS',10,'Bank A -> Bank B  |  RAM',10,'CRC32 '
    mov eax,[slot_a+S_CRC]
    call sw_crc_text
    put ' -> '
    mov eax,[slot_b+S_CRC]
    call sw_crc_text
    put 10,'Swarm> HEALED / GRAPH LIVE',10,0
    mov edi,CTAG_TEAL
    jmp sc_line
.verify:
    cmp dword [sw_confirm],0
    je .sent
    cmp byte [sc_verified],0
    jne .sent
    mov byte [sc_verified],1
    cmp byte [sw_id],2
    jne .show
    call sc_page
    call sc_redraw
.show:
    line_start
    put 10,'[VERIFIED] GET /swarm/status',10,'Node 3 / GEN 2 / CRC32 '
    mov eax,[sw_confirm]
    call sw_crc_text
    put 10,'Live throughput bar: '
    mov eax,[sc_verified_pct]
    call sw_decimal
    put '%',10,0
    mov edi,CTAG_LIME
    call sc_line
.sent:
    mov al,[sc_sent]
    mov byte [sc_sent],0
    cmp al,3
    jne .patch
    sc_print CTAG_RED,10,'[TX SOS -> NODE 01] HMAC-SHA256',10
    ret
.patch:
    cmp al,5
    jne .out
    sc_print CTAG_AMBER,10,'[TX PATCH -> NODE 03] HMAC-SHA256',10
.out:
    ret

sc_render:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    cmp byte [sw_ui_started],0
    jne .refresh
    mov byte [sw_ui_started],1
    call os_theme_init
    call app_fs_init
    mov byte [tui_active],1
    call sc_redraw
    line_start
    put 10,'Swarm> '
    call sc_identity
    put '  /  10.77.0.1'
    movzx eax,byte [sw_id]
    call sw_decimal
    put 10,0
    mov edi,CTAG_ACCENT
    call sc_line
    sc_print CTAG_MUTED,'UEFI  /  Qwen4-35B-A3B  /  RTX 3090',10
.refresh:
    call tui_tick_uptime
    mov eax,[sw_die]
    mov [hud_temp_c],eax
    mov al,[sw_wait_pct]
    mov [hud_cur_gpu_pct],al
    lea rsi,[hud_gpu_hist+1]
    lea rdi,[hud_gpu_hist]
    mov ecx,39
    rep movsb
    mov [hud_gpu_hist+39],al
    movzx eax,byte [sw_infer]
    mov [q35_hud_metrics+HM_INFERRING],eax
    mov rax,[sw_sample]
    mov [q35_hud_metrics+HM_TOTAL_GEN],rax
    cmp rax,[sc_prev]
    je .rate
    mov [sc_prev],rax
    ; One actual slot output per HUD refresh that saw fresh decode.
    lea rsi,[sc_plot+1]
    lea rdi,[sc_plot]
    mov ecx,31
    rep movsb
    mov al,[hud_tps_hist+31]
    mov [sc_plot+31],al
.rate:
    mov rax,[sw_raw]
    mov [q35_hud_metrics+HM_CUR_TPS10],rax
    cmp rax,[q35_hud_metrics+HM_PEAK_TPS10]
    jbe .turn
    mov [q35_hud_metrics+HM_PEAK_TPS10],rax
.turn:
    mov rax,[sc_turns]
    mov [q35_hud_metrics+HM_TURNS],rax
    cmp byte [sw_live],2
    jne .events
    cmp byte [sc_ready],0
    jne .events
    mov byte [sc_ready],1
    sc_print CTAG_LIME,10,'Swarm> LIVE / 3 nodes / e1000',10
    sc_print CTAG_TEAL,'SWM1 HTTP / HMAC-SHA256',10
.events:
    call sc_messages
    call sc_status
    call wm_draw_topbar
    call tui_hud_refresh_cards
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
