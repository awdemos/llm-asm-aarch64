; SPDX-License-Identifier: MIT
; Single BSP, no callbacks into applications. All public operations use SysV.
; Each bank has a canonical zero data area between calls.
%define SLOT_BYTES 66048
%define S_DATA 32768
%define S_META 65536
%define S_SRC 65600
%define S_ERR 65728
%define S_GEN 65856
%define S_CRC (S_GEN+4)
%define S_SHA (S_GEN+8)
%define S_TESTED (S_SHA+32)
%define S_REV (S_TESTED+4)

; Expression recognizer emits a separate specification of the complete
; instruction stream. At most 2 + 6 atoms' instructions + 4*2 + 3 = 19.
; R8 = cursor, R9 = end, R10 = output, R11d = depth, EBX = ops,
; EBP = x count. RAX = upper bound, EDX = depends on x.
%macro slot_emit 2
    mov dword [r10],%1
    mov dword [r10+4],%2
    add r10,8
%endmacro
slot_parse:
    mov dword [slot_offset],0
    mov r8,rdi
    lea r9,[rdi+rcx]
    lea r10,[slot_expected]
    xor r11d,r11d
    xor ebx,ebx
    xor ebp,ebp
    mov rdi,rsp
    slot_emit OP_ENT,8
    slot_emit OP_POP_ARG,-4
    call .expr
    cmp r8,r9
    jne .bad
    cmp ebp,1
    jne .bad
    slot_emit OP_RET,0
    slot_emit OP_IMM,0
    slot_emit OP_RET,0
    lea rax,[slot_expected]
    sub r10,rax
    mov eax,r10d
    shr eax,3
    ret
.bad:
    sub r8,r13
    mov [slot_offset],r8d
    mov rsp,rdi
    xor eax,eax
    ret
.peek:
    xor ecx,ecx
    cmp r8,r9
    jae .end
    mov cl,[r8]
    cmp cl,' '
    jne .end
    inc r8
    jmp .peek
.end:
    ret
.expr:
    call .atom
.more:
    call .peek
    cmp cl,'*'
    je .op
    cmp cl,'/'
    jne .end
.op:
    inc ebx
    cmp ebx,4
    ja .bad
    slot_emit OP_PUSH,0
    push rcx
    push rax
    push rdx
    inc r8
    call .atom
    pop rcx
    pop rsi                     ; left upper bound
    pop r12
    cmp r12b,'/'
    je .divide
    slot_emit OP_MUL,0
    or edx,ecx
    imul rax,rsi
    cmp rax,0x7fffffff
    ja .bad
    jmp .more
.divide:
    test edx,edx
    jnz .bad
    test eax,eax
    jz .bad
    slot_emit OP_DIV,0
    xchg rax,rsi
    div rsi
    mov edx,ecx
    jmp .more
.atom:
    call .peek
    cmp cl,'('
    jne .simple
    inc r11d
    cmp r11d,3
    ja .bad
    inc r8
    call .expr
    cmp cl,')'
    jne .bad
    inc r8
    dec r11d
    ret
.simple:
    cmp cl,'x'
    jne .number
    inc ebp
    cmp ebp,1
    ja .bad
    inc r8
    slot_emit OP_LEA_L,-4
    slot_emit OP_LI,0
    mov eax,2500
    mov edx,1
    ret
.number:
    cmp cl,'1'
    jb .bad
    cmp cl,'9'
    ja .bad
    xor eax,eax
.digit:
    imul eax,10
    lea eax,[rax+rcx-'0']
    cmp eax,4096
    ja .bad
    inc r8
    cmp r8,r9
    je .constant
    movzx ecx,byte [r8]
    cmp cl,'0'
    jb .constant
    cmp cl,'9'
    jbe .digit
.constant:
    slot_emit OP_IMM,eax
    xor edx,edx
    ret

; SHA256 over RSI, RCX bytes -> R8. Private context, shared pad under slot_busy.
slot_digest:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rcx
    mov r13,r8
    sub rsp,32
    mov rdi,rsp
    call sha256_init
    mov rdi,rsp
    mov rsi,rbx
    mov rdx,r12
    shr rdx,6
    call sha256_blocks
    mov rdi,rsp
    lea rsi,[rbx+r12]
    mov rdx,r12
    and edx,63
    sub rsi,rdx
    mov rcx,r12
    mov r8,r13
    call sha256_final
    add rsp,32
    pop r13
    pop r12
    pop rbx
    ret

; R15 = bank, return ZF=1 on intact guards.
slot_guards:
    mov eax,0x53ab1e07
    lea rdi,[r15-64]
    mov ecx,16
    repe scasd
    jne .end
    lea rdi,[r15+SLOT_BYTES]
    mov ecx,16
    repe scasd
.end:
    ret

; R14d = exact expected op count, ZF on success.
slot_audit:
    call slot_guards
    jne .out
    cmp dword [r15+S_META+TC_META_PC_MAIN],0
    jne .out
    cmp qword [r15+S_META+TC_META_PC_INIT],-1
    jne .out
    cmp qword [r15+S_META+TC_META_PC_TICK],-1
    jne .out
    cmp dword [r15+S_META+TC_META_DATA_END],16
    jne .out
    lea ecx,[r14-1]
    cmp ecx,32
    jae .bad
    cmp [r15+S_META],r14d
    jne .out
    mov ecx,r14d
    lea rsi,[slot_expected]
    mov rdi,r15
    repe cmpsq
.out:
    ret
.bad:
    or ecx,1
    ret

; EDI = x. Only the audited, single argument store can change data.
slot_call:
    mov r8d,edi
    mov r9d,1
    mov rdi,r15
    lea rsi,[r15+S_DATA]
    lea rdx,[r15+S_META]
    xor ecx,ecx
%ifdef SLOT_NATIVE
    cmp byte [slot_inject],2
    jne .run
    mov ecx,-1
.run:
%endif
    call tiny_c_exec
    mov dword [r15+S_META-4],0
    mov [slot_vm_error],edx
    test rdx,rdx
    jnz .fail
    cmp rax,100
    ja .fail
    ret
.fail:
    mov rax,-1
    ret

; Independent threshold oracle. Never on the HUD path.
slot_ref:
%ifdef SWARM_HW
    ; Use the same domain as slot_sample even above full scale.
    mov eax,100
    cmp edi,2500
    jae .out
%endif
    xor eax,eax
    mov ecx,25
.next:
    cmp edi,ecx
    jb .out
    inc eax
    add ecx,25
    jmp .next
.out:
    ret

slot_defect: db 'x / 2500 * 100'
slot_prefix: db 'int main(int x) { return '
slot_suffix: db '; }',0

; Trusted local demo initialization only. No arbitrary initial source.
slot_seed:
    cmp qword [active_bank],0
    jne slot_fail
    lea rdi,[slot_defect]
    mov esi,slot_prefix-slot_defect
    jmp slot_build
; slot_replace(ptr,len) returns 1 only after both passes and publication.
slot_replace:
    cmp qword [active_bank],0
    je slot_fail
slot_build:
    cmp rsi,64
    ja slot_fail
    cmp byte [slot_busy],0
    jne slot_fail
    mov byte [slot_busy],1
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r13,rdi
    mov rcx,rsi
    push rcx
    call slot_parse
    pop r12
    test eax,eax
    jz .fail
    mov r14d,eax
    mov rbp,[active_bank]
    lea r15,[slot_a]
    test rbp,rbp
    jz .init
    cmp rbp,r15
    jne .fail                       ; v1 has one pending A -> B change
    call slot_verify
    jne .fail
    lea r15,[slot_b]
.init:
    lea rdi,[r15-64]
    mov ecx,16
    mov eax,0x53ab1e07
    rep stosd
    xor eax,eax
    mov ecx,SLOT_BYTES/8
    rep stosq
    mov ecx,16
    mov eax,0x53ab1e07
    rep stosd
    lea rdi,[r15+S_SRC]
    lea rsi,[slot_prefix]
    mov ecx,slot_suffix-slot_prefix
    rep movsb
    mov rsi,r13
    mov rcx,r12
    rep movsb
    lea rsi,[slot_suffix]
    mov ecx,4
    rep movsb
    lea rdi,[r15+S_SRC]
    lea rsi,[r12+slot_suffix-slot_prefix+3]
    mov rdx,r15
    lea rcx,[r15+S_DATA]
    lea r8,[r15+S_META]
    lea r9,[r15+S_ERR]
%ifdef SLOT_NATIVE
    cmp byte [slot_inject],1
    jne .compile
    mov byte [rdi],'!'
.compile:
%endif
    call tiny_c_compile
    test eax,eax
    jz .fail
%ifdef SLOT_NATIVE
    call slot_corrupt
%endif
    call slot_audit
    jne .fail
    mov rsi,r15
    lea ecx,[r14*8]
    call crc32
    mov [r15+S_CRC],eax
    mov rsi,r15
    lea ecx,[r14*8]
    lea r8,[r15+S_SHA]
    call slot_digest
    mov dword [r15+S_GEN],1
    test rbp,rbp
    jz .publish
    mov eax,[rbp+S_GEN]
    inc eax
    jz .fail
    mov [r15+S_GEN],eax
    xor ebx,ebx
    mov r12d,1
.pass:
    lea rdi,[r15+S_DATA]
    mov ecx,4096
    xor eax,eax
    rep stosq
    xor r13d,r13d
%ifdef SWARM_NET
.slice:
    call net_now_ms
    mov [slot_slice_ms],rax
%endif
.check:
    mov edi,ebx
    call slot_call
    push rax
    mov edi,ebx
    call slot_ref
    pop rdx
%ifdef SWARM_NET
    test r12d,r12d
    js .compared
    mov [sw_error_x],ebx
    mov [sw_error_want],rax
    mov [sw_error_got],rdx
    mov [sw_tested],r13d
    inc dword [sw_tested]
.compared:
%endif
    cmp rdx,rax
    jne .fail
    inc r13d
    add ebx,r12d
    cmp ebx,2500
    ja .done
%ifdef SWARM_NET
    test r13b,31
    jz .service
    call net_now_ms
    cmp rax,[slot_slice_ms]
    je .check
.service:
    call swarm_io_step
    call sw_authorized
    jc .fail
    jmp .slice
%else
    jmp .check
%endif
.done:
    test r12d,r12d
    js .reverse
    mov [r15+S_TESTED],r13d
    mov ebx,2500
    mov r12d,-1
    jmp .pass
.reverse:
    mov [r15+S_REV],r13d
    call slot_audit
    jne .fail
    call slot_verify
    jne .fail
    cmp rbp,[active_bank]
    jne .fail
%ifdef SWARM_NET
    call sw_check_a
    jne .fail
    call sw_authorized
    jc .fail
%endif
.publish:
    mov [slot_saved],rbp
    xchg [active_bank],r15
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    mov byte [slot_busy],0
    ret
slot_fail:
    xor eax,eax
    ret

; Verify the frozen code before use, including after a failed transaction.
slot_verify:
    call slot_guards
    jne .end
    cmp dword [r15+S_META+TC_META_DATA_END],16
    jne .end
    mov ecx,[r15+S_META]
    dec ecx
    cmp ecx,32
    jae .bad
    lea ecx,[rcx*8+8]
    mov rsi,r15
    lea r8,[slot_hash]
    call slot_digest
    lea rdi,[slot_hash]
    lea rsi,[r15+S_SHA]
    mov ecx,4
    repe cmpsq
.end:
    ret
.bad:
    or ecx,1
    ret

; slot_sample(u64 tps10) -> 0..100 or -1 (skip history)
slot_sample:
    cmp byte [slot_busy],0
    jne .invalid
    mov byte [slot_busy],1
    push r15
    push rdi
    mov r15,[active_bank]
    test r15,r15
    jz .fail
    call slot_verify
    jne .fail
    pop rdi
    mov eax,2500
    cmp rdi,rax
    cmova rdi,rax
    call slot_call
    jmp .done
.fail:
    pop rdi
    mov rax,-1
.done:
    pop r15
    mov byte [slot_busy],0
    ret
.invalid:
    mov rax,-1
    ret

slot_rollback:
    cmp byte [slot_busy],0
    jne slot_fail
    push r15
    mov r15,[slot_saved]
    test r15,r15
    jz .bad
    call slot_verify
    jne .bad
    mov rax,[active_bank]
    mov eax,[rax+S_GEN]
    inc eax
    jz .bad
    mov [r15+S_GEN],eax
    xchg [active_bank],r15
    mov qword [slot_saved],0
    pop r15
    mov eax,1
    ret
.bad:
    pop r15
    jmp slot_fail
