; SPDX-License-Identifier: MIT
; Return (RDI, RSI) for sw_begin. REP STOSQ advances RDI past the HUD.
sw_prepare_prompt:
    lea rdi,[sw_prompt]
    cmp byte [sw_cfg+7],4
    jne .legacy
    put 'Diagnose this broken Tiny C throughput bar for an operator. In 2 short plain English sentences explain why ',10
    put 'integer division loses the fractional part below full scale and how to preserve it. Then on a new final line ',10
    put 'write PATCH: followed by ONLY the corrected arithmetic expression for floor percent, using x once, positive ',10
    put 'integers, * / and parentheses. No markup, code fences or semicolon. Vectors are [x, expected, actual].',10
    jmp .report
.legacy:
    put 'Repair the broken Tiny C return expression. Return ONLY one arithmetic expression using x once, positive '
    put 'integers, * / and parentheses. No code block or explanation. x is tenths of tokens/s from 0 to full. '
    put 'Output integer percent rounded down. Vectors are [x, expected, actual].',10
.report:
    lea rsi,[sw_report]
    mov ecx,[sw_report_len]
    rep movsb
    cmp dword [sw_doc_try],1
    je .first
    put 10,'Previous answer: '
    lea rsi,[sw_doc_expr]
    call sw_string
    put 10,'Rejected: '
    lea rsi,[sw_doc_last]
    call sw_string
.first:
    lea rax,[sw_prompt]
    sub rdi,rax
    mov rsi,rdi
    mov byte [sw_doc_expr],0
    mov byte [sw_refused],0
    mov dword [sw_display_pos],0
    lea rdi,[sw_display]
    mov ecx,44
    xor eax,eax
    rep stosq
    lea rdi,[sw_prompt]
    ret
