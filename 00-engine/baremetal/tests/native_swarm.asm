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
net_tcp_init:
net_tcp_rx:
net_tcp_tick:
net_tcp_dispatch_http:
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

section .bss
captured_len: resd 1
timer_port: resw 1
%include "net/net_state.inc"
%include "swarm/net_state.inc"
