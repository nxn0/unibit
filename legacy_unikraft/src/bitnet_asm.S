/*
 * x86_64 Assembly Kernels for BitNet I2_S Ternary Inference on Unikraft
 *
 * Implements:
 *   - bitnet_cpu_has_ssse3()
 *   - bitnet_i2s_dot_ssse3(packed_w, act_q8, n)
 *   - bitnet_rdtsc()
 *
 * System V AMD64 ABI:
 *   args: %rdi, %rsi, %rdx, %rcx, %r8, %r9
 *   return: %rax / %eax
 *   caller-saved: %rax, %rcx, %rdx, %rsi, %rdi, %r8..%r11, %xmm0..%xmm15
 *   callee-saved: %rbx, %rbp, %r12..%r15
 */

.section .rodata
.align 16
.Lmask_2bit:
    .byte 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3
.Lones_16:
    .word 1,1,1,1,1,1,1,1

.section .text

.global bitnet_cpu_has_ssse3
.type bitnet_cpu_has_ssse3, @function
bitnet_cpu_has_ssse3:
    pushq %rbx
    movl $1, %eax
    cpuid
    movl %ecx, %eax
    shrl $9, %eax
    andl $1, %eax
    popq %rbx
    ret
.size bitnet_cpu_has_ssse3, .-bitnet_cpu_has_ssse3

.global bitnet_rdtsc
.type bitnet_rdtsc, @function
bitnet_rdtsc:
    rdtsc
    shlq $32, %rdx
    orq %rdx, %rax
    ret
.size bitnet_rdtsc, .-bitnet_rdtsc

/*
 * int32_t bitnet_i2s_dot_ssse3(const uint8_t *packed_w, const int8_t *act_q8, int32_t n)
 *   %rdi = packed_w (n/4 bytes, interleaved in 128-weight / 32-byte blocks)
 *   %rsi = act_q8   (n signed int8 bytes)
 *   %edx = n        (multiple of 128)
 */
.global bitnet_i2s_dot_ssse3
.type bitnet_i2s_dot_ssse3, @function
bitnet_i2s_dot_ssse3:
    pxor %xmm6, %xmm6               /* int32x4 accumulator = 0 */
    movl %edx, %ecx
    shrl $7, %ecx                   /* ecx = nb = n / 128 */
    testl %ecx, %ecx
    jz .Ldone

    movdqa .Lmask_2bit(%rip), %xmm7 /* xmm7 = 0x03 x 16 */
    movdqa .Lones_16(%rip), %xmm5   /* xmm5 = 1 x 8 (int16) */

.align 16
.Lblock_loop:
    pxor %xmm4, %xmm4               /* int16x8 block accumulator = 0 */

    /* --- Half 0: packed_w[0..15] vs act_q8[0..15, 32..47, 64..79, 96..111] --- */
    movdqu (%rdi), %xmm0            /* load 16 packed bytes */
    movdqa %xmm0, %xmm1
    movdqa %xmm0, %xmm2
    movdqa %xmm0, %xmm3

    psrlw $6, %xmm0
    psrlw $4, %xmm1
    psrlw $2, %xmm2

    pand %xmm7, %xmm0               /* g0: elements 0..15 */
    pand %xmm7, %xmm1               /* g1: elements 32..47 */
    pand %xmm7, %xmm2               /* g2: elements 64..79 */
    pand %xmm7, %xmm3               /* g3: elements 96..111 */

    pmaddubsw 0(%rsi), %xmm0
    pmaddubsw 32(%rsi), %xmm1
    pmaddubsw 64(%rsi), %xmm2
    pmaddubsw 96(%rsi), %xmm3

    paddw %xmm1, %xmm0
    paddw %xmm3, %xmm2
    paddw %xmm2, %xmm0
    paddw %xmm0, %xmm4

    /* --- Half 1: packed_w[16..31] vs act_q8[16..31, 48..63, 80..95, 112..127] --- */
    movdqu 16(%rdi), %xmm0
    movdqa %xmm0, %xmm1
    movdqa %xmm0, %xmm2
    movdqa %xmm0, %xmm3

    psrlw $6, %xmm0
    psrlw $4, %xmm1
    psrlw $2, %xmm2

    pand %xmm7, %xmm0               /* g0: elements 16..31 */
    pand %xmm7, %xmm1               /* g1: elements 48..63 */
    pand %xmm7, %xmm2               /* g2: elements 80..95 */
    pand %xmm7, %xmm3               /* g3: elements 112..127 */

    pmaddubsw 16(%rsi), %xmm0
    pmaddubsw 48(%rsi), %xmm1
    pmaddubsw 80(%rsi), %xmm2
    pmaddubsw 112(%rsi), %xmm3

    paddw %xmm1, %xmm0
    paddw %xmm3, %xmm2
    paddw %xmm2, %xmm0
    paddw %xmm0, %xmm4

    /* Widen int16x8 block sum to int32x4 and accumulate */
    pmaddwd %xmm5, %xmm4
    paddd %xmm4, %xmm6

    addq $32, %rdi
    addq $128, %rsi
    decl %ecx
    jnz .Lblock_loop

.Ldone:
    /* Horizontal sum of 4 int32 lanes in %xmm6 */
    pshufd $0x4E, %xmm6, %xmm0      /* swap high/low 64-bit halves */
    paddd %xmm0, %xmm6
    pshufd $0xB1, %xmm6, %xmm0      /* swap 32-bit pairs */
    paddd %xmm0, %xmm6
    movd %xmm6, %eax
    ret
.size bitnet_i2s_dot_ssse3, .-bitnet_i2s_dot_ssse3

.section .note.GNU-stack,"",@progbits
