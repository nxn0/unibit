/*
 * boot/boot.S - Multiboot1 + Multiboot2 entry for the UniBit unikernel.
 *
 *   32-bit protected mode (from GRUB / QEMU -kernel)
 *     -> zero .bss, verify CPUID long-mode support
 *     -> identity map RAM: 64 GiB with 1 GiB pages if PDPE1GB is present,
 *        otherwise 16 GiB with 2 MiB pages
 *     -> PAE + EFER.LME + CR0.PG, load 64-bit GDT, far jump
 *   64-bit long mode
 *     -> CR0/CR4/XCR0: enable x87, SSE, and AVX state (when present)
 *     -> MXCSR = FTZ|DAZ, deterministic 16-byte aligned stack
 *     -> kmain(multiboot_magic, multiboot_info)
 */
        .intel_syntax noprefix

        .set MB1_MAGIC,     0x1BADB002
        .set MB1_FLAGS,     0x00000003          /* page-align modules, mem info */
        .set MB2_MAGIC,     0xE85250D6
        .set MB2_ARCH_I386, 0

/* ------------------------------------------------------------------------ */
        .section .multiboot, "a"
        .align 4
mb1_header:
        .long MB1_MAGIC
        .long MB1_FLAGS
        .long 0x100000000 - (MB1_MAGIC + MB1_FLAGS)

        .align 8
mb2_header:
        .long MB2_MAGIC
        .long MB2_ARCH_I386
        .long mb2_header_end - mb2_header
        .long 0x100000000 - (MB2_MAGIC + MB2_ARCH_I386 + (mb2_header_end - mb2_header))
        /* module alignment tag: page-align modules */
        .align 8
        .short 6
        .short 0
        .long 8
        /* framebuffer tag (optional): any mode. GRUB keeps VGA text mode on
         * BIOS when grub.cfg says gfxpayload=text; on UEFI there is no text
         * mode, so this is how we get a screen at all. */
        .align 8
        .short 5
        .short 1                                /* optional */
        .long 20
        .long 0                                 /* width: no preference */
        .long 0                                 /* height */
        .long 32                                /* depth */
        /* end tag */
        .align 8
        .short 0
        .short 0
        .long 8
mb2_header_end:

/* ------------------------------------------------------------------------ */
        .section .data
        .align 8
        .globl boot_mb_magic, boot_mb_info, boot_mapped_bytes, boot_huge_1g
boot_mb_magic:      .quad 0
boot_mb_info:       .quad 0
boot_mapped_bytes:  .quad 0
boot_huge_1g:       .quad 0

        .align 16
gdt64:
        .quad 0x0000000000000000                /* null                */
        .quad 0x00AF9A000000FFFF                /* 0x08: 64-bit code    */
        .quad 0x00CF92000000FFFF                /* 0x10: data           */
gdt64_end:
gdt64_ptr:
        .short gdt64_end - gdt64 - 1
        .quad gdt64

/* ------------------------------------------------------------------------ */
        .section .bss
        .align 4096
pml4:   .skip 4096
pdpt:   .skip 4096
pd:     .skip 4096 * 16                         /* 16 x 1 GiB of 2 MiB pages */
        .align 16
boot_stack_bottom:
        .skip 1024 * 1024                       /* 1 MiB kernel stack */
        .globl boot_stack_top
boot_stack_top:

/* ------------------------------------------------------------------------ */
        .section .text.boot, "ax"
        .code32
        .globl _start
_start:
        cli
        cld
        mov     esi, eax                        /* multiboot magic */
        mov     ebp, ebx                        /* multiboot info  */

        /* zero .bss (page tables + stack live there) */
        mov     edi, OFFSET __bss_start
        mov     ecx, OFFSET __bss_end
        sub     ecx, edi
        shr     ecx, 2
        xor     eax, eax
        rep stosd

        mov     esp, OFFSET boot_stack_top
        mov     DWORD PTR [boot_mb_magic], esi
        mov     DWORD PTR [boot_mb_info], ebp

        /* --- CPUID long mode check --- */
        pushfd
        pop     eax
        mov     ecx, eax
        xor     eax, 0x200000
        push    eax
        popfd
        pushfd
        pop     eax
        push    ecx
        popfd
        cmp     eax, ecx
        je      no_long_mode
        mov     eax, 0x80000000
        cpuid
        cmp     eax, 0x80000001
        jb      no_long_mode
        mov     eax, 0x80000001
        cpuid
        test    edx, (1 << 29)
        jz      no_long_mode

        /* --- page tables: PML4[0] -> PDPT --- */
        mov     eax, OFFSET pdpt
        or      eax, 0x3
        mov     DWORD PTR [pml4], eax

        test    edx, (1 << 26)                  /* PDPE1GB? */
        jz      map_2m

        /* 64 x 1 GiB pages = 64 GiB identity map */
        mov     DWORD PTR [boot_huge_1g], 1
        xor     ecx, ecx
1:      mov     eax, ecx
        shl     eax, 30
        or      eax, 0x83                       /* P | RW | PS */
        mov     edx, ecx
        shr     edx, 2
        mov     DWORD PTR [pdpt + ecx*8], eax
        mov     DWORD PTR [pdpt + ecx*8 + 4], edx
        inc     ecx
        cmp     ecx, 64
        jb      1b
        mov     DWORD PTR [boot_mapped_bytes + 4], 16   /* 64 GiB = 16 << 32 */
        jmp     paging_on

map_2m:
        /* PDPT[0..15] -> PD[i]; 8192 x 2 MiB pages = 16 GiB */
        xor     ecx, ecx
2:      mov     eax, ecx
        shl     eax, 12
        add     eax, OFFSET pd
        or      eax, 0x3
        mov     DWORD PTR [pdpt + ecx*8], eax
        inc     ecx
        cmp     ecx, 16
        jb      2b
        xor     ecx, ecx
3:      mov     eax, ecx
        shl     eax, 21
        or      eax, 0x83
        mov     edx, ecx
        shr     edx, 11
        mov     DWORD PTR [pd + ecx*8], eax
        mov     DWORD PTR [pd + ecx*8 + 4], edx
        inc     ecx
        cmp     ecx, 8192
        jb      3b
        mov     DWORD PTR [boot_mapped_bytes + 4], 4    /* 16 GiB = 4 << 32 */

paging_on:
        mov     eax, OFFSET pml4
        mov     cr3, eax
        mov     eax, cr4
        or      eax, (1 << 5)                   /* PAE */
        mov     cr4, eax
        mov     ecx, 0xC0000080                 /* EFER */
        rdmsr
        or      eax, (1 << 8)                   /* LME */
        wrmsr
        mov     eax, cr0
        or      eax, (1 << 31) | (1 << 0)       /* PG | PE */
        mov     cr0, eax
        lgdt    [gdt64_ptr]
        ljmp    0x08, OFFSET long_mode_entry

no_long_mode:
        /* print "ERR: no x86_64 long mode" on VGA and halt */
        mov     edi, 0xB8000
        mov     esi, OFFSET msg_nolm
4:      lodsb
        test    al, al
        jz      5f
        mov     ah, 0x4F
        stosw
        jmp     4b
5:      cli
        hlt
        jmp     5b

msg_nolm:
        .asciz "UniBit: CPU does not support x86_64 long mode"

/* ------------------------------------------------------------------------ */
        .code64
long_mode_entry:
        mov     ax, 0x10
        mov     ds, ax
        mov     es, ax
        mov     ss, ax
        xor     eax, eax
        mov     fs, ax
        mov     gs, ax
        mov     rsp, OFFSET boot_stack_top
        and     rsp, -16
        xor     ebp, ebp

        /* CR0: clear EM(2) and TS(3), set MP(1) and NE(5) */
        mov     rax, cr0
        and     rax, ~((1 << 2) | (1 << 3))
        or      rax, (1 << 1) | (1 << 5)
        mov     cr0, rax
        /* CR4: OSFXSR(9) | OSXMMEXCPT(10) */
        mov     rax, cr4
        or      rax, (1 << 9) | (1 << 10)
        mov     cr4, rax

        /* XSAVE / AVX state enable */
        mov     eax, 1
        xor     ecx, ecx
        cpuid
        bt      ecx, 26                         /* XSAVE supported? */
        jnc     simd_done
        mov     r8d, ecx                        /* keep leaf-1 ECX */
        mov     rax, cr4
        or      rax, (1 << 18)                  /* OSXSAVE */
        mov     cr4, rax
        mov     eax, 0x0D                       /* supported XCR0 bits */
        xor     ecx, ecx
        cpuid
        mov     r9d, eax
        mov     eax, 0x3                        /* x87 | SSE */
        bt      r8d, 28                         /* AVX? */
        jnc     6f
        test    r9d, 0x4
        jz      6f
        or      eax, 0x4                        /* YMM upper halves */
6:      xor     ecx, ecx
        xor     edx, edx
        xsetbv
simd_done:
        fninit
        sub     rsp, 16
        mov     DWORD PTR [rsp], 0x9FC0         /* all masked + FTZ + DAZ */
        ldmxcsr [rsp]
        add     rsp, 16

        mov     edi, DWORD PTR [boot_mb_magic]
        mov     esi, DWORD PTR [boot_mb_info]
        call    kmain
7:      cli
        hlt
        jmp     7b

        .section .note.GNU-stack, "", @progbits
