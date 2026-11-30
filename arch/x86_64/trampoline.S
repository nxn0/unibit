/*
 * arch/x86_64/trampoline.S - application processor (AP) startup trampoline.
 *
 * Copied to physical 0x8000 by smp_init(); the BSP broadcasts INIT-SIPI-SIPI
 * with vector 0x08.  Each AP: 16-bit real mode -> 32-bit protected mode ->
 * long mode on the BSP's page tables (GDT selectors identical to boot.S), enables x87/SSE/AVX state exactly like
 * boot.S, takes a unique stack via lock xadd, then calls ap_main(cpu_index).
 * All absolute addresses are TB + (label - smp_tramp_start).
 */
        .intel_syntax noprefix
        .set TB, 0x8000

        .section .rodata
        .align 16
        .globl smp_tramp_start, smp_tramp_end
        .globl smp_tramp_cr3, smp_tramp_stacks, smp_tramp_stack_size
        .globl smp_tramp_counter, smp_tramp_entry, smp_tramp_max_aps

smp_tramp_start:
        .code16
        cli
        cld
        xor     ax, ax
        mov     ds, ax
        mov     es, ax
        mov     ss, ax
        lgdt    [TB + (t_gdtr - smp_tramp_start)]
        mov     eax, cr0
        or      eax, 1
        mov     cr0, eax
        ljmp    0x18, TB + (t_pm32 - smp_tramp_start)

        .code32
t_pm32:
        mov     ax, 0x10
        mov     ds, ax
        mov     es, ax
        mov     ss, ax
        mov     eax, cr4
        or      eax, (1 << 5)                   /* PAE */
        mov     cr4, eax
        mov     eax, [TB + (smp_tramp_cr3 - smp_tramp_start)]
        mov     cr3, eax
        mov     ecx, 0xC0000080
        rdmsr
        or      eax, (1 << 8)                   /* LME */
        wrmsr
        mov     eax, cr0
        or      eax, 0x80000001                 /* PG | PE */
        mov     cr0, eax
        ljmp    0x08, TB + (t_lm64 - smp_tramp_start)

        .code64
t_lm64:
        mov     ax, 0x10
        mov     ds, ax
        mov     es, ax
        mov     ss, ax
        xor     eax, eax
        mov     fs, ax
        mov     gs, ax

        /* unique cpu index + stack */
        mov     eax, 1
        lock xadd DWORD PTR [TB + (smp_tramp_counter - smp_tramp_start)], eax
        mov     r12d, eax                       /* AP index (0-based) */
        /* more APs than stacks (e.g. -smp > MAX_CPUS): park before touching
         * memory, otherwise the stack would land past the allocation */
        cmp     eax, DWORD PTR [TB + (smp_tramp_max_aps - smp_tramp_start)]
        jae     3f
        lea     rbx, [rax + 1]
        imul    rbx, QWORD PTR [TB + (smp_tramp_stack_size - smp_tramp_start)]
        add     rbx, QWORD PTR [TB + (smp_tramp_stacks - smp_tramp_start)]
        mov     rsp, rbx
        and     rsp, -16

        /* x87 / SSE / AVX state, same policy as boot.S */
        mov     rax, cr0
        and     rax, ~((1 << 2) | (1 << 3))
        or      rax, (1 << 1) | (1 << 5)
        mov     cr0, rax
        mov     rax, cr4
        or      rax, (1 << 9) | (1 << 10)
        mov     cr4, rax
        mov     eax, 1
        xor     ecx, ecx
        cpuid
        bt      ecx, 26
        jnc     2f
        mov     r8d, ecx
        mov     rax, cr4
        or      rax, (1 << 18)
        mov     cr4, rax
        mov     eax, 0x0D
        xor     ecx, ecx
        cpuid
        mov     r9d, eax
        mov     eax, 0x3
        bt      r8d, 28
        jnc     1f
        test    r9d, 0x4
        jz      1f
        or      eax, 0x4
1:      xor     ecx, ecx
        xor     edx, edx
        xsetbv
2:      fninit
        sub     rsp, 16
        mov     DWORD PTR [rsp], 0x9FC0
        ldmxcsr [rsp]
        add     rsp, 16

        mov     edi, r12d
        mov     rax, QWORD PTR [TB + (smp_tramp_entry - smp_tramp_start)]
        call    rax
3:      cli
        hlt
        jmp     3b

        .align 16
t_gdt:
        /* selectors match boot.S's gdt64 so IDT gates (CS=0x08) work on APs */
        .quad 0x0000000000000000
        .quad 0x00AF9A000000FFFF                /* 0x08 code64 */
        .quad 0x00CF92000000FFFF                /* 0x10 data   */
        .quad 0x00CF9A000000FFFF                /* 0x18 code32 (bring-up only) */
t_gdtr:
        .short 31
        .long TB + (t_gdt - smp_tramp_start)
        .align 8
smp_tramp_cr3:          .quad 0
smp_tramp_stacks:       .quad 0
smp_tramp_stack_size:   .quad 0
smp_tramp_entry:        .quad 0
smp_tramp_counter:      .long 0
smp_tramp_max_aps:      .long 0
        .align 8
smp_tramp_end:

        .section .note.GNU-stack, "", @progbits
