; SPDX-License-Identifier: MIT
; SWARM split view, 1280x800 BGR GOP. All event strings are composed
; from typed records. No format, markup or command interpreter.
%define BG 0x080f1c
%define CARD 0x101d2d
%define SUBTLE 0x8faac0
%define INK 0xeff6ff
%define MINT 0x45ffe1
%define SKY 0x74baff
%define AMBER 0xffbe50
%define RED 0xff6779
sw_colors: dd SUBTLE,0x75ee99,RED,AMBER,MINT,RED,SUBTLE
sw_links:
    cell 'EMPTY'
    cell 'SEEN'
    cell 'STALE'
    cell 'OFFLINE'
    cell 'REJOIN'
    cell 'LIVE'

%macro block 5
    mov edi,%1
    mov esi,%2
    mov edx,%3
    mov ecx,%4
    mov r8d,%5
    call fb_rect
%endmacro
%macro line_start 0
    lea rdi,[sw_ui_buf]
%endmacro
%macro line_end 3-4 1
    mov byte [rdi],0
    mov edi,%1
    mov esi,%2
    lea rdx,[sw_ui_buf]
    mov ecx,%3
    mov r8d,0xff000000
%if %4 = 2
    call fb_text2x
%else
    call fb_text1x
%endif
%endmacro
%macro label 4-5 1
    line_start
    put %4
    line_end %1,%2,%3,%5
%endmacro

sw_ui_update:
    mov rdx,[active_bank]
    test rdx,rdx
    jz .peer
    mov eax,[rdx+S_GEN]
    mov [sw_ui_gen],eax
    mov eax,[rdx+S_CRC]
    mov [sw_ui_crc],eax
    mov eax,[sw_attempt]
    mov [sw_ui_try],eax
    mov eax,[sw_tested]
    mov [sw_ui_tested],eax
    jmp .local
.peer:
    lea rdx,[sw_lanes+2*5120+L_OBS]
    mov eax,[rdx+V_GEN]
    mov [sw_ui_gen],eax
    mov eax,[rdx+V_CRC]
    mov [sw_ui_crc],eax
    mov eax,[rdx+V_TRY]
    mov [sw_ui_try],eax
    mov eax,[rdx+V_TEST]
    mov [sw_ui_tested],eax
.local:
    movzx eax,byte [sw_health]
    mov [sw_ui_state],eax
    lea rdx,[sw_colors]
    mov eax,[rdx+rax*4]
    mov [sw_ui_color],eax
    cmp byte [sw_dirty],0
    je .out
    mov eax,[sw_row_number]
    inc dword [sw_row_number]
    xor edx,edx
    mov ecx,6
    div ecx
    shl edx,6
    lea rdi,[sw_rows]
    add rdi,rdx
%ifdef SWARM_HW
    push rdi
    lea rdi,[sw_ui_buf]
%endif
    call net_now_ms
    call sw_decimal
    put ' ms   '
    cmp dword [sw_confirm],0
    je .unverified
    put 'STATUS VERIFIED  '
    mov eax,[sw_confirm]
    call sw_crc_text
    jmp .end
.unverified:
    cmp byte [sw_id],1
    jne .state
    cmp dword [sw_doc_try],0
    je .fetch
    put 'SUBMIT  '
    lea rsi,[sw_doc_expr]
    call sw_string
    jmp .end
.fetch:
    cmp dword [sw_report_len],0
    je .state
    put 'GET /swarm/fault   200'
    jmp .end
.state:
    mov eax,[sw_ui_state]
    lea rdx,[sw_states]
    call sw_cell_text
    put '   gen '
    mov eax,[sw_ui_gen]
    call sw_decimal
    put '   attempt '
    mov eax,[sw_ui_try]
    call sw_decimal
.end:
    mov byte [rdi],0
%ifdef SWARM_HW
    pop rdi
    lea rsi,[sw_ui_buf]
    mov ecx,63
    rep movsb
    mov byte [rdi],0
%endif
.out:
    ret

sim_render:
%ifdef SWARM_CINEMA
    jmp sc_render
%endif
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    cmp byte [sw_ui_started],0
    jne .refresh
    mov byte [sw_ui_started],1
    block 0,0,1280,800,BG
    block 0,0,1280,3,MINT
    label 32,26,INK,'llm.asm  /  SWARM',2
    label 416,31,SUBTLE,'UEFI    /    E1000    /    SWM1'
%ifdef SWARM_HW
    label 816,29,MINT,'QWEN4 35B',2
    label 1002,32,SUBTLE,'RTX 3090   /   TOOLS OFF'
%else
    label 816,29,MINT,'CPU_SIM',2
    label 1002,32,SUBTLE,'MODEL OFF    /    TOOLS OFF'
%endif
    block 22,69,746,2,0x263e55
    block 798,69,460,2,0x263e55
    label 32,772,SUBTLE,'VOLATILE SLOT    /    TINY C BYTECODE    /    NO DISK WRITES'
    label 812,772,SUBTLE,'PAIR HMAC-SHA256   /   SIGNED STATUS'
.refresh:
    block 798,96,460,56,CARD
    block 798,96,5,56,[sw_ui_color]
    line_start
    put '#'
    movzx eax,byte [sw_id]
    call sw_decimal
    put '  '
    movzx eax,byte [sw_id]
    lea rdx,[sw_roles]
    call sw_cell_text
    line_end 818,115,INK,2
    line_start
    mov eax,[sw_ui_state]
    lea rdx,[sw_states]
    call sw_cell_text
    line_end 1080,115,[sw_ui_color],2
    block 798,156,460,104,CARD
    label 812,171,SKY,'SWARM PEERS       LINK    STATUS AGE    HEALTH   GEN'
    xor ebx,ebx
    mov r12d,203
    lea rbp,[peer_table]
.peers:
    movzx eax,byte [sw_mask]
    bt eax,ebx
    jnc .next
    lea eax,[rbx+1]
    cmp al,[sw_id]
    je .next
    line_start
    put '#'
    lea eax,[rbx+1]
    call sw_decimal
    put ' 10.77.0.1'
    lea eax,[rbx+1]
    call sw_decimal
    line_end 812,r12d,INK
    movzx eax,byte [rbp+1]
    shl eax,4
    lea rdx,[sw_links]
    add rdx,rax
    mov edi,954
    mov esi,r12d
    mov ecx,SUBTLE
    cmp byte [rbp+1],LIVE
    jne .link
    mov ecx,MINT
.link:
    mov r8d,CARD
    call fb_text1x
    cmp qword [rbp+40],0
    je .peer_done
    line_start
    call net_now_ms
    sub rax,[rbp+40]
    call sw_decimal
    put ' ms'
    line_end 1020,r12d,SUBTLE
    movzx eax,byte [rbp+2]
    lea rdx,[sw_colors]
    mov r14d,[rdx+rax*4]
    cmp byte [rbp+1],LIVE
    je .color
    mov r14d,SUBTLE
.color:
    line_start
    lea rdx,[sw_states]
    call sw_cell_text
    line_end 1120,r12d,r14d
    line_start
    imul eax,ebx,5120
    lea rdx,[sw_lanes+L_OBS]
    mov eax,[rdx+rax+V_GEN]
    call sw_decimal
    line_end 1216,r12d,INK
.peer_done:
    add r12d,28
.next:
    inc ebx
    add rbp,128
    cmp ebx,3
    jb .peers
    block 798,264,460,82,CARD
%ifdef SWARM_HW
    line_start
    put 'GA102   /   GUEST BDF (packed) '
    number [sw_pci]
    line_end 812,278,SKY
    line_start
    put 'DIE '
    number [sw_die]
    put ' C   PGRAPH '
    number [sw_wait_pct]
    put '%   AGE '
    call net_now_ms
    sub rax,[sw_hw_stamp]
    call sw_decimal
    put ' ms'
    line_end 812,302,INK
    line_start
    put 'VRAM '
    number [sw_used]
    put ' / '
    number [sw_total]
    put ' MiB   BAR0'
    line_end 812,324,SUBTLE
%else
    label 812,278,SKY,'HARDWARE   /   CPU_SIM'
    label 812,302,INK,'1 vCPU    4096 MiB    e1000    NO GPU'
    label 812,324,SUBTLE,'DIE    N/A     VRAM    N/A     SAMPLE AGE    N/A'
%endif
    block 798,350,460,126,CARD
    label 812,365,SKY,'TPS_BAR   /   DUAL BANK'
    cmp dword [sw_ui_gen],0
    je .unknown
    line_start
    put 'GEN '
    mov eax,[sw_ui_gen]
    call sw_decimal
    put '     ATTEMPT '
    mov eax,[sw_ui_try]
    call sw_decimal
    put ' / 3     TESTED '
    mov eax,[sw_ui_tested]
    call sw_decimal
    put ' / 2501'
    line_end 812,390,INK
    line_start
    put 'CRC32    '
    cmp byte [sw_id],3
    jne .remote
    mov eax,[slot_a+S_CRC]
    jmp .base
.remote:
    mov eax,[sw_observed_crc]
.base:
    call sw_crc_text
    put '  >  '
    mov eax,[sw_ui_crc]
    call sw_crc_text
    line_end 812,413,INK
    cmp byte [sw_health],5
    je .failed
    cmp dword [sw_confirm],0
    jne .confirmed
    cmp byte [sw_id],3
    jne .waiting
    cmp dword [slot_b+S_REV],2501
    jne .testing
    label 812,445,MINT,'FORWARD 2501/2501    REVERSE 2501/2501'
    jmp .plot
.testing:
    label 812,445,AMBER,'DEMO FAULT / TPS GRAPH'
    jmp .plot
.failed:
    line_start
    put 'FAILED    CODE '
    movzx eax,word [sw_code]
    call sw_decimal
    cmp dword [sw_rollbacks],0
    je .why
    put '    ROLLBACK'
.why:
    line_end 812,445,RED
    jmp .plot
.confirmed:
    label 812,445,MINT,'SIGNED STATUS VERIFIED   /   GEN + CRC + BAR'
    jmp .plot
.unknown:
    label 812,390,SUBTLE,'WAITING FOR OWNER STATUS'
.waiting:
    label 812,445,AMBER,'UNCONFIRMED'
.plot:
    block 798,480,460,106,CARD
    cmp qword [active_bank],0
    je .remote_plot
    line_start
    mov rax,[sw_raw]
    xor edx,edx
    mov ecx,10
    div rcx
    push rdx
    call sw_decimal
    put '.'
    pop rax
    call sw_decimal
    put ' tok/s'
    line_end 812,498,INK,2
    line_start
%ifdef SWARM_HW
    put 'DECODE  /  SAMPLE '
%else
    put 'CPU_SIM  /  SAMPLE '
%endif
    number [sw_sample]
    line_end 1050,502,MINT
    call tui_swarm_plot
    cmp dword [sw_swaps],0
    je .events
    mov rax,[sw_sample]
    sub rax,[sw_samples_at_swap]
    cmp rax,32
    jae .events
    imul eax,12
    mov edi,1222
    sub edi,eax
    block edi,533,1,40,AMBER
    jmp .events
.remote_plot:
    label 812,498,SKY,'OWNER SAMPLE   /   SIGNED HTTP'
    cmp dword [sw_ui_gen],0
    je .events
    line_start
    number [sw_lanes+2*5120+L_OBS+V_TPS]
    put ' tps10    '
    number [sw_lanes+2*5120+L_OBS+V_BAR]
    put '%'
    line_end 812,535,INK,2
.events:
    block 798,590,460,159,CARD
    label 812,605,SKY,'EVENTS    /    LOCAL CLOCK'
    mov ebx,[sw_row_number]
    mov r12d,728
    mov r14d,6
.row:
    test ebx,ebx
    jz .chat
    dec ebx
    mov eax,ebx
    xor edx,edx
    mov ecx,6
    div ecx
    shl edx,6
    lea rax,[sw_rows]
    add rdx,rax
    mov edi,812
    mov esi,r12d
    mov ecx,INK
    mov r8d,CARD
    call fb_text1x
    sub r12d,19
    dec r14d
    jnz .row
.chat:
    ; Redraw the dialog only for a new record or a state transition.
    mov rax,[sw_records]
    cmp rax,[sw_ui_last]
    jne .dialog
    cmp byte [sw_dirty],0
    je .out
.dialog:
    mov [sw_ui_last],rax
    block 22,96,746,653,CARD
    label 44,119,INK,'Incident channel',2
    label 44,160,SKY,'FROM   TO    INCIDENT   TYPE             MESSAGE'
    block 44,180,702,1,0x284155
    mov rbx,[sw_records]
    cmp rbx,16
    jae .full
    xor ebx,ebx
    jmp .rows
.full:
    sub rbx,16
.rows:
    mov r12d,202
.message:
    cmp rbx,[sw_records]
    jae .details
    mov eax,ebx
    and eax,15
    shl eax,8
    lea rbp,[sw_history]
    add rbp,rax
    line_start
    put '#'
    movzx eax,byte [rbp]
    call sw_decimal
    put '  >  #'
    movzx eax,byte [rbp+1]
    call sw_decimal
    put '     '
    mov eax,[rbp+4]
    call sw_decimal
    line_end 44,r12d,SKY
    line_start
    movzx eax,word [rbp+2]
    lea rdx,[sw_kinds]
    call sw_cell_text
    line_end 232,r12d,MINT
    line_start
    lea rsi,[rbp+8]
    mov ecx,54
.safe:
    lodsb
    test al,al
    jz .print
    cmp al,32
    jb .replace
    cmp al,126
    jbe .safe_char
.replace:
    mov al,'?'
.safe_char:
    stosb
    loop .safe
.print:
    line_end 308,r12d,INK
    inc rbx
    add r12d,25
    jmp .message
.details:
    block 44,605,702,1,0x284155
    cmp byte [sw_id],3
    je .owner
    cmp byte [sw_id],2
    je .witness
    cmp dword [sw_report_len],0
    je .out
    label 44,627,SKY,'RECEIVED VECTORS    /    X : EXPECTED : ACTUAL'
    label 44,655,INK,'0:0:0    25:1:0    1250:50:0    2499:99:0    2500:100:100'
    line_start
%ifdef SWARM_HW
    put 'QWEN4  >  '
    lea rsi,[sw_doc_expr]
    call sw_string
    line_end 44,698,MINT
%else
    put 'SIM  >  '
    lea rsi,[sw_doc_expr]
    call sw_string
    line_end 44,698,MINT,2
%endif
    jmp .out
.witness:
    label 44,627,SKY,'INDEPENDENT OBSERVATION   /   NODE 03'
    cmp dword [sw_confirm],0
    je .watch
    label 44,677,MINT,'VERIFIED',2
    line_start
    put 'GEN 2   /   CRC32 '
    mov eax,[sw_confirm]
    call sw_crc_text
    line_end 44,711,INK
    jmp .out
.watch:
    label 44,677,AMBER,'AWAITING NEW SAMPLE',2
    jmp .out
.owner:
    label 44,627,SKY,'ACTIVE SOURCE    /    TINY C'
    mov rdx,[active_bank]
    test rdx,rdx
    jz .out
    add rdx,S_SRC
    mov edi,44
    mov esi,663
    mov ecx,INK
    mov r8d,CARD
%ifdef SWARM_HW
    call fb_text1x
%else
    call fb_text2x
%endif
%ifdef SWARM_HW
    label 44,709,SUBTLE,'DEMO FAULT / TPS GRAPH    /    REAL DECODE'
.out:
    block 24,449,742,148,CARD
    line_start
    put 'QWEN4-35B-A3B    /    DECODE   '
    mov rax,[sw_raw]
    xor edx,edx
    mov ecx,10
    div rcx
    push rdx
    call sw_decimal
    put '.'
    pop rax
    call sw_decimal
    put ' tok/s'
    line_end 44,463,SKY
%assign row 0
%rep 4
    line_start
    lea rsi,[sw_display+row*86]
    mov ecx,86
    rep movsb
    line_end 44,494+24*row,INK
%assign row row+1
%endrep
%else
    label 44,709,SUBTLE,'SYNTHETIC DECODE SAMPLE   /   CPU_SIM'
.out:
%endif
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
