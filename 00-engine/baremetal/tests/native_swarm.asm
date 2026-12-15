; SPDX-License-Identifier: MIT
bits 64
default rel
%define SLOT_NATIVE
global slot_seed, slot_replace, slot_sample, slot_rollback
global active_bank, slot_inject, slot_vm_error, slot_offset
section .text
%include "os/tiny_c.inc"
%include "crc32.inc"
%include "load/sha256.inc"
%include "load/sha256_data.inc"
%include "swarm/slot_tps.inc"
global swarm_hmac
%include "swarm/hmac.inc"
tc_os_call:
    ud2
slot_corrupt:
    movzx eax,byte [slot_inject]
    cmp eax,3
    jne .next
    inc byte [r15-1]
.next:
    cmp eax,4
    jne .ops
    inc byte [r15+SLOT_BYTES]
.ops:
    cmp eax,5
    jb .out
    sub eax,5
    mov [r15+32],eax
.out:
    ret
section .bss align=64
%imacro reserve_align 1
    alignb %1
%endmacro
slot_inject: resb 1
%include "os/tiny_c_state.inc"
%include "swarm/slot_state.inc"

; Exercise the real stack from beacon construction through the Ethernet
; boundary and back. No device or privileged instruction in the test path.
section .text
%define SWARM_SIM
%define SWARM_NET
%macro say 1
    ud2
%endmacro
%include "net/tcp_layout.inc"
%include "net/eth_arp.inc"
%include "net/ipv4_icmp.inc"
%include "net/udp_dhcp.inc"
%include "net/net_data.inc"
%include "swarm/config.inc"
%include "swarm/beacon.inc"

net_init:
net_rx_poll:
net_link_status:
%include "net/tcp.inc"
%include "swarm/rpc.inc"
http_try_handle:
puts:
nl:
print_dec:
    ud2
net_tx_send:
    mov [captured_len],esi
    mov eax,1
    ret

global test_sw_tx, test_sw_rx, peer_table, net_tx_frame_buf
test_sw_tx:
    mov byte [sw_id],3
    mov byte [sw_mask],5
    mov byte [sw_fault],1
    mov rax,0x0102030405060708
    mov [sw_boot],rax
    mov rax,0x030000575302
    mov [net_mac],rax
    mov dword [net_ip],0x0d004d0a
    mov word [net_ip_id],1
    lea rdi,[sw_run]
    xor eax,eax
    mov ecx,16
.run:
    stosb
    inc eax
    loop .run
    xor eax,eax
    mov ecx,32
.key:
    stosb
    inc eax
    loop .key
    call sw_beacon
    mov eax,[captured_len]
    ret
test_sw_rx:
    mov byte [sw_id],1
    mov qword [sw_boot],42
    mov dword [net_ip],0x0b004d0a
    mov [net_rx_cur_len],esi
    jmp net_rx_dispatch

global sw_arm, sw_expiry, sw_staged, sw_route, slot_a
global test_http_witness, sw_raw, sw_sample, sw_max, sw_sample_ms
global test_http, sw_wire, sw_records, sw_keys, sw_boot, sw_run, sw_id
global sw_health, sw_cfg, sw_case, sw_attempt, sw_code, sw_live
global test_idle, test_net_init, test_tcp_rx, captured_len, net_tcp_conns, test_tick
global sw_lanes, net_tsc_base, net_tsc_per_ms
test_net_init:
    mov byte [sw_id],3
    mov byte [sw_cfg+7],1
    mov byte [sw_health],2
    mov byte [net_up],1
    mov dword [net_ip],0x0d004d0a
    mov dword [net_mac],0x00575302
    mov word [net_mac+4],0x0300
    mov dword [net_mask],0xffffff
    mov dword [net_arp_table],0x0b004d0a
    mov dword [net_arp_table+4],0x00575302
    mov dword [net_arp_table+8],0x10100
    jmp net_tcp_init
test_tcp_rx:
    mov dword [captured_len],0
    mov [net_rx_cur_len],esi
    jmp net_rx_dispatch
test_idle:
    call net_now_ms
    sub eax,30000
    mov [net_tcp_conns+TCB_LAST_MS],eax
test_tick:
    push rbx
    mov dword [captured_len],0
    call sw_rpc_step
    pop rbx
    ret
test_http_witness:
    mov eax,1
    jmp test_http_common
test_http:
    xor eax,eax
test_http_common:
    push rbx
    push rbp
    push r13
    push r15
    call sw_lane
    call net_now_ms
    mov r13,rax
    call sw_dispatch
    pop r15
    pop r13
    pop rbp
    pop rbx
    ret
section .bss
hud_tps_hist: resb 32
captured_len: resd 1
timer_port: resw 1
%include "net/net_state.inc"
%include "swarm/net_state.inc"

%ifdef SWARM_HW
%include "swarm/hw_state.inc"
q35_hud_metrics: resb 128
section .text
%include "swarm/extract.inc"
%include "swarm/ga102_therm.inc"
global sw_decode_rate, slot_ref
%include "swarm/decode_rate.inc"
%include "swarm/prompt.inc"
global test_prompt, sw_doc_last, sw_doc_try, sw_report, sw_report_len
test_prompt:
    call sw_prepare_prompt
    mov byte [rdi+rsi],0
    mov rax,rdi
    ret
global test_ga102_die
test_ga102_die:
    mov eax,edi
    sw_ga102_die
    ret
sw_bad_therm_read:
sw_bad_therm_valid:
sw_bad_therm_zero:
sw_bad_therm_limit:
    mov eax,-1
    ret

global sw_vectors, test_extract, sw_doc_expr, test_reply, test_observe, sw_doc_state
global sw_die, sw_used, sw_total, sw_pci, sw_wait_pct, sw_infer
test_extract:
    mov ecx,esi
    mov rsi,rdi
    call sw_extract
    movzx eax,byte [sw_refused]
    ret
test_reply:
    lea rax,[sw_repair_reply]
    jmp test_incoming
test_observe:
    lea rax,[sw_observe]
test_incoming:
    push rbx
    push rbp
    push r13
    push r15
    mov [sw_body],rdi
    mov [sw_length],esi
    mov dword [sw_status],200
    lea rbx,[peer_table+256]
    mov byte [rbx],3
    lea rbp,[sw_lanes+2*5120]
    xor r13d,r13d
    call rax
    pop r15
    pop r13
    pop rbp
    pop rbx
    ret
%endif
