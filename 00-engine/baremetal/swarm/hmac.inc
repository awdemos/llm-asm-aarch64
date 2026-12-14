; SPDX-License-Identifier: MIT
; RFC 4231. SysV (key, key_len, msg, msg_len, out32). Single BSP shared
; sha256_pad, no concurrent compiler/VM or nested RX. Wipe working keys.
swarm_hmac:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov rbp,rsi
    mov r12,rdx
    mov r13,rcx
    mov r14,r8
    sub rsp,128                 ; K0[64], inner[32], ctx[32]
    mov rdi,rsp
    xor eax,eax
    mov ecx,16
    rep stosq
    mov rsi,rbx
    mov rcx,rbp
    cmp rcx,64
    ja .hash_key
    mov rdi,rsp
    rep movsb
    jmp .inner
.hash_key:
    mov r8,rsp
    call slot_digest
.inner:
    mov eax,0x36363636
    call .start
    lea rdi,[rsp+96]
    mov rsi,r12
    mov rdx,r13
    shr rdx,6
    call sha256_blocks
    lea rdi,[rsp+96]
    lea rsi,[r12+r13]
    mov rdx,r13
    and edx,63
    sub rsi,rdx
    lea rcx,[r13+64]
    lea r8,[rsp+64]
    call sha256_final
    mov eax,0x36363636 ^ 0x5c5c5c5c
    call .start
    lea rdi,[rsp+96]
    lea rsi,[rsp+64]
    mov edx,32
    mov ecx,96
    mov r8,r14
    call sha256_final
    mov rdi,rsp
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdi,[sha256_pad]
    mov ecx,16
    rep stosq
    add rsp,128
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.start:
    mov ecx,16
.xor:
    xor [rsp+8+rcx*4-4],eax
    loop .xor
    lea rdi,[rsp+8+96]
    call sha256_init
    lea rdi,[rsp+8+96]
    lea rsi,[rsp+8]
    mov edx,1
    jmp sha256_blocks
