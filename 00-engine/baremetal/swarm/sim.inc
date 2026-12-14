; SPDX-License-Identifier: MIT
; No host builtins in the slot profile, even on a compiler regression.
tc_os_call:
    jmp halt
sim_label: db 'CPU_SIM  |  BAR0 N/A  |  MODEL OFF',0
sim_ebs: db 'SWARM CPU_SIM post-EBS',13,10,0
swarm_main:
    say sim_ebs
    call net_stack_init
.loop:
    call swarm_io_step
    call sim_render
    jmp .loop

swarm_io_step:
    jmp net_poll_rx_only

sim_render:
    mov edi,810
    mov esi,104
    lea rdx,[sim_label]
    mov ecx,0x50dec9
    xor r8d,r8d
    call fb_text1x
    mov edi,810
    mov esi,150
    mov edx,436
    mov ecx,46
    lea r8,[hud_tps_hist]
    mov r9d,32
    mov r10d,0x13b396
    mov r11d,0x45ffe1
    jmp tui_draw_spark
