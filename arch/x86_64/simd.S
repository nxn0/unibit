/*
 * arch/x86_64/simd.S - hand-written SIMD kernels for BitNet b1.58 inference
 *
 * Integer (hot path, no float math in the inner loops):
 *   int32 i2s_dot_{avx2,ssse3,sse2}(const u8 *w, const i8 *a, i64 n)
 *       I2_S packed ternary weights (codes 0,1,2 == -1,0,+1; 4 per byte,
 *       128-element interleaved blocks exactly as in BitNet's
 *       ggml-bitnet-mad.cpp) dotted with int8 activations.
 *       Returns sum(code * a); caller subtracts sum(a) to get sum(w * a).
 *       n % 128 == 0.
 *   int32 i8_dot_{avx2,ssse3,sse2}(const i8 *x, const i8 *y, i64 n)
 *       signed int8 dot (x, y in [-127, 127]); n % 32 == 0.
 *
 * Float (n % 16 == 0 unless stated):
 *   float f32_dot_{avx,sse}(const f32 *a, const f32 *b, i64 n)
 *   void  f32_axpy_{avx,sse}(f32 *y, const f32 *x, f32 alpha, i64 n)
 *   float f32_sumsq_{avx,sse}(const f32 *x, i64 n)
 *   void  f32_scale_mul_{avx,sse}(f32 *o, const f32 *x, const f32 *w, f32 s, i64 n)
 *   float f32_absmax_{avx,sse}(const f32 *x, i64 n)
 *   void  f32_relu2_mul_{avx,sse}(f32 *g, const f32 *u, i64 n)   g = relu(g)^2*u
 *   void  f32_rope_{avx,sse}(f32 *x, const f32 *cs, i64 n)        n % 8 == 0
 *   float f32_exp_sub_{avx2,sse}(f32 *x, f32 m, i64 n)  x=exp(x-m), ret sum;
 *                                                        n % 8 (avx2) / 4 (sse)
 *   int32 quant_i8_sse(i8 *q, const f32 *x, f32 s, i64 n)
 *       q = clamp(round(x*s), -127, 127), returns sum(q); n % 16 == 0
 *
 * Emulator-tuned integer variants (i2s_dot_{avx2,sse2}_tcg, i8_dot_*_tcg):
 *   same signatures and bit-identical results, chosen only under QEMU TCG.
 *
 * SysV ABI. Every AVX routine ends in vzeroupper (the C side is legacy SSE).
 */
        .intel_syntax noprefix

        .section .rodata
        .align 32
c_mask03:   .fill 32, 1, 0x03
c_ones16:   .fill 16, 2, 0x0001
c_absmask:  .fill 8, 4, 0x7FFFFFFF
c_p127:     .fill 8, 4, 0x42FE0000          /* 127.0f */
c_m127:     .fill 8, 4, 0xC2FE0000          /* -127.0f */
c_exp_hi:   .fill 8, 4, 0x42B16666          /* 88.7f  */
c_exp_lo:   .fill 8, 4, 0xC2AE999A          /* -87.3f */
c_log2e:    .fill 8, 4, 0x3FB8AA3B          /* 1.44269504 */
c_ln2_hi:   .fill 8, 4, 0x3F318000          /* 0.693359375 */
c_ln2_lo:   .fill 8, 4, 0x395E8083          /* 2.12194440e-4 */
c_p0:       .fill 8, 4, 0x39506967          /* 1.9875691500E-4 */
c_p1:       .fill 8, 4, 0x3AB743CE          /* 1.3981999507E-3 */
c_p2:       .fill 8, 4, 0x3C088908          /* 8.3334519073E-3 */
c_p3:       .fill 8, 4, 0x3D2AA9C1          /* 4.1665795894E-2 */
c_p4:       .fill 8, 4, 0x3E2AAAAA          /* 1.6666665459E-1 */
c_p5:       .fill 8, 4, 0x3F000000          /* 5.0000001201E-1 */
c_one:      .fill 8, 4, 0x3F800000          /* 1.0f */
c_i127:     .fill 8, 4, 127
c_w0003:    .fill 16, 2, 0x0003

        .text

/* =================================================================== I2_S */

        .globl i2s_dot_avx2
i2s_dot_avx2:
        vpxor       ymm0, ymm0, ymm0            /* int32 accumulator */
        vmovdqa     ymm5, [rip + c_mask03]
        vmovdqa     ymm6, [rip + c_ones16]
        shr         rdx, 7                      /* number of 128-blocks */
        jz          3f
1:      mov         ecx, 8                      /* int16 accumulate <= 8 blocks: */
        cmp         rdx, rcx                    /* |lane| <= 8*4*762 = 24384    */
        cmovb       rcx, rdx
        sub         rdx, rcx
        vpxor       ymm7, ymm7, ymm7
2:      vmovdqu     ymm1, [rdi]
        vpsrlw      ymm2, ymm1, 6
        vpsrlw      ymm3, ymm1, 4
        vpsrlw      ymm4, ymm1, 2
        vpand       ymm2, ymm2, ymm5            /* codes for a[  0.. 31] */
        vpand       ymm3, ymm3, ymm5            /* codes for a[ 32.. 63] */
        vpand       ymm4, ymm4, ymm5            /* codes for a[ 64.. 95] */
        vpand       ymm1, ymm1, ymm5            /* codes for a[ 96..127] */
        vpmaddubsw  ymm2, ymm2, [rsi]
        vpmaddubsw  ymm3, ymm3, [rsi + 32]
        vpmaddubsw  ymm4, ymm4, [rsi + 64]
        vpmaddubsw  ymm1, ymm1, [rsi + 96]
        vpaddw      ymm2, ymm2, ymm3
        vpaddw      ymm4, ymm4, ymm1
        vpaddw      ymm7, ymm7, ymm2
        vpaddw      ymm7, ymm7, ymm4
        add         rdi, 32
        sub         rsi, -128
        dec         ecx
        jnz         2b
        vpmaddwd    ymm7, ymm7, ymm6            /* widen once per group */
        vpaddd      ymm0, ymm0, ymm7
        test        rdx, rdx
        jnz         1b
3:      vextracti128 xmm1, ymm0, 1
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0x4E
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0xB1
        vpaddd      xmm0, xmm0, xmm1
        vmovd       eax, xmm0
        vzeroupper
        ret

/* SSSE3 (Ivy Bridge native path): two 16-byte halves per 128-block */
.macro I2S_SSSE3_GROUP shift, off
        movdqa      xmm3, xmm1
        movdqa      xmm4, xmm2
.if \shift
        psrlw       xmm3, \shift
        psrlw       xmm4, \shift
.endif
        pand        xmm3, xmm5
        pand        xmm4, xmm5
        pmaddubsw   xmm3, [rsi + \off]
        pmaddubsw   xmm4, [rsi + \off + 16]
        paddw       xmm7, xmm3
        paddw       xmm7, xmm4
.endm

        .globl i2s_dot_ssse3
i2s_dot_ssse3:
        pxor        xmm0, xmm0
        movdqa      xmm5, [rip + c_mask03]
        movdqa      xmm6, [rip + c_ones16]
        shr         rdx, 7
        jz          3f
1:      mov         ecx, 4                      /* int16 accumulate <= 4 blocks: */
        cmp         rdx, rcx                    /* |lane| <= 4*8*762 = 24384    */
        cmovb       rcx, rdx
        sub         rdx, rcx
        pxor        xmm7, xmm7
2:      movdqu      xmm1, [rdi]
        movdqu      xmm2, [rdi + 16]
        I2S_SSSE3_GROUP 6, 0
        I2S_SSSE3_GROUP 4, 32
        I2S_SSSE3_GROUP 2, 64
        I2S_SSSE3_GROUP 0, 96
        add         rdi, 32
        sub         rsi, -128
        dec         ecx
        jnz         2b
        pmaddwd     xmm7, xmm6
        paddd       xmm0, xmm7
        test        rdx, rdx
        jnz         1b
3:      pshufd      xmm1, xmm0, 0x4E
        paddd       xmm0, xmm1
        pshufd      xmm1, xmm0, 0xB1
        paddd       xmm0, xmm1
        movd        eax, xmm0
        ret

/* SSE2: widen codes (zero-ext) and activations (sign-ext) to int16, pmaddwd */
.macro I2S_SSE2_HALF src, off
        movdqa      xmm3, \src
        pand        xmm3, xmm5                  /* 16 codes */
        movdqa      xmm4, [rsi + \off]          /* 16 activations */
        movdqa      xmm8, xmm3
        punpcklbw   xmm3, xmm6                  /* codes lo -> u16 */
        punpckhbw   xmm8, xmm6                  /* codes hi -> u16 */
        movdqa      xmm9, xmm4
        punpcklbw   xmm4, xmm4
        punpckhbw   xmm9, xmm9
        psraw       xmm4, 8                     /* acts lo -> s16 */
        psraw       xmm9, 8                     /* acts hi -> s16 */
        pmaddwd     xmm3, xmm4
        pmaddwd     xmm8, xmm9
        paddd       xmm0, xmm3
        paddd       xmm0, xmm8
.endm

        .globl i2s_dot_sse2
i2s_dot_sse2:
        pxor        xmm0, xmm0
        pxor        xmm6, xmm6
        movdqa      xmm5, [rip + c_mask03]
        shr         rdx, 7
        jz          2f
1:      movdqu      xmm1, [rdi]
        movdqu      xmm2, [rdi + 16]
        movdqa      xmm10, xmm1
        movdqa      xmm11, xmm2
        psrlw       xmm10, 6
        psrlw       xmm11, 6
        I2S_SSE2_HALF xmm10, 0
        I2S_SSE2_HALF xmm11, 16
        movdqa      xmm10, xmm1
        movdqa      xmm11, xmm2
        psrlw       xmm10, 4
        psrlw       xmm11, 4
        I2S_SSE2_HALF xmm10, 32
        I2S_SSE2_HALF xmm11, 48
        movdqa      xmm10, xmm1
        movdqa      xmm11, xmm2
        psrlw       xmm10, 2
        psrlw       xmm11, 2
        I2S_SSE2_HALF xmm10, 64
        I2S_SSE2_HALF xmm11, 80
        I2S_SSE2_HALF xmm1, 96
        I2S_SSE2_HALF xmm2, 112
        add         rdi, 32
        sub         rsi, -128
        dec         rdx
        jnz         1b
2:      pshufd      xmm1, xmm0, 0x4E
        paddd       xmm0, xmm1
        pshufd      xmm1, xmm0, 0xB1
        paddd       xmm0, xmm1
        movd        eax, xmm0
        ret

/* ============================================================ int8 x int8 */

        .globl i8_dot_avx2
i8_dot_avx2:
        vpxor       ymm0, ymm0, ymm0
        vmovdqa     ymm6, [rip + c_ones16]
        shr         rdx, 5
        jz          2f
1:      vmovdqu     ymm1, [rdi]
        vmovdqu     ymm2, [rsi]
        vpsignb     ymm2, ymm2, ymm1            /* y * sign(x) */
        vpabsb      ymm1, ymm1                  /* |x| */
        vpmaddubsw  ymm1, ymm1, ymm2
        vpmaddwd    ymm1, ymm1, ymm6
        vpaddd      ymm0, ymm0, ymm1
        add         rdi, 32
        add         rsi, 32
        dec         rdx
        jnz         1b
2:      vextracti128 xmm1, ymm0, 1
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0x4E
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0xB1
        vpaddd      xmm0, xmm0, xmm1
        vmovd       eax, xmm0
        vzeroupper
        ret

        .globl i8_dot_ssse3
i8_dot_ssse3:
        pxor        xmm0, xmm0
        movdqa      xmm6, [rip + c_ones16]
        shr         rdx, 5
        jz          2f
1:      movdqu      xmm1, [rdi]
        movdqu      xmm2, [rsi]
        movdqu      xmm3, [rdi + 16]
        movdqu      xmm4, [rsi + 16]
        psignb      xmm2, xmm1
        pabsb       xmm1, xmm1
        psignb      xmm4, xmm3
        pabsb       xmm3, xmm3
        pmaddubsw   xmm1, xmm2
        pmaddubsw   xmm3, xmm4
        pmaddwd     xmm1, xmm6
        pmaddwd     xmm3, xmm6
        paddd       xmm0, xmm1
        paddd       xmm0, xmm3
        add         rdi, 32
        add         rsi, 32
        dec         rdx
        jnz         1b
2:      pshufd      xmm1, xmm0, 0x4E
        paddd       xmm0, xmm1
        pshufd      xmm1, xmm0, 0xB1
        paddd       xmm0, xmm1
        movd        eax, xmm0
        ret

        .globl i8_dot_sse2
i8_dot_sse2:
        pxor        xmm0, xmm0
        shr         rdx, 4
        jz          2f
1:      movdqu      xmm1, [rdi]
        movdqu      xmm2, [rsi]
        movdqa      xmm3, xmm1
        movdqa      xmm4, xmm2
        punpcklbw   xmm1, xmm1
        punpckhbw   xmm3, xmm3
        punpcklbw   xmm2, xmm2
        punpckhbw   xmm4, xmm4
        psraw       xmm1, 8
        psraw       xmm3, 8
        psraw       xmm2, 8
        psraw       xmm4, 8
        pmaddwd     xmm1, xmm2
        pmaddwd     xmm3, xmm4
        paddd       xmm0, xmm1
        paddd       xmm0, xmm3
        add         rdi, 16
        add         rsi, 16
        dec         rdx
        jnz         1b
2:      pshufd      xmm1, xmm0, 0x4E
        paddd       xmm0, xmm1
        pshufd      xmm1, xmm0, 0xB1
        paddd       xmm0, xmm1
        movd        eax, xmm0
        ret

/* ================================================================= float */

/* horizontal sum of ymm0 -> xmm0[0] (AVX) */
.macro HSUM_YMM0
        vextractf128 xmm1, ymm0, 1
        vaddps      xmm0, xmm0, xmm1
        vmovhlps    xmm1, xmm1, xmm0
        vaddps      xmm0, xmm0, xmm1
        vmovshdup   xmm1, xmm0
        vaddss      xmm0, xmm0, xmm1
.endm
/* horizontal sum of xmm0 -> xmm0[0] (SSE2) */
.macro HSUM_XMM0
        movhlps     xmm1, xmm0
        addps       xmm0, xmm1
        movaps      xmm1, xmm0
        shufps      xmm1, xmm1, 0x55
        addss       xmm0, xmm1
.endm

        .globl f32_dot_avx
f32_dot_avx:
        vxorps      ymm0, ymm0, ymm0
        vxorps      ymm2, ymm2, ymm2
        shr         rdx, 4
        jz          2f
1:      vmovups     ymm1, [rdi]
        vmovups     ymm3, [rdi + 32]
        vmulps      ymm1, ymm1, [rsi]
        vmulps      ymm3, ymm3, [rsi + 32]
        vaddps      ymm0, ymm0, ymm1
        vaddps      ymm2, ymm2, ymm3
        add         rdi, 64
        add         rsi, 64
        dec         rdx
        jnz         1b
2:      vaddps      ymm0, ymm0, ymm2
        HSUM_YMM0
        vzeroupper
        ret

        .globl f32_dot_sse
f32_dot_sse:
        xorps       xmm0, xmm0
        xorps       xmm2, xmm2
        shr         rdx, 3
        jz          2f
1:      movups      xmm1, [rdi]
        movups      xmm3, [rdi + 16]
        movups      xmm4, [rsi]
        movups      xmm5, [rsi + 16]
        mulps       xmm1, xmm4
        mulps       xmm3, xmm5
        addps       xmm0, xmm1
        addps       xmm2, xmm3
        add         rdi, 32
        add         rsi, 32
        dec         rdx
        jnz         1b
2:      addps       xmm0, xmm2
        HSUM_XMM0
        ret

        .globl f32_axpy_avx
f32_axpy_avx:
        vshufps     xmm0, xmm0, xmm0, 0         /* AVX1-legal broadcast */
        vinsertf128 ymm2, ymm0, xmm0, 1
        shr         rdx, 3
        jz          2f
1:      vmulps      ymm1, ymm2, [rsi]
        vaddps      ymm1, ymm1, [rdi]
        vmovups     [rdi], ymm1
        add         rdi, 32
        add         rsi, 32
        dec         rdx
        jnz         1b
2:      vzeroupper
        ret

        .globl f32_axpy_sse
f32_axpy_sse:
        shufps      xmm0, xmm0, 0
        shr         rdx, 2
        jz          2f
1:      movups      xmm1, [rsi]
        movups      xmm2, [rdi]
        mulps       xmm1, xmm0
        addps       xmm1, xmm2
        movups      [rdi], xmm1
        add         rdi, 16
        add         rsi, 16
        dec         rdx
        jnz         1b
2:      ret

        .globl f32_sumsq_avx
f32_sumsq_avx:
        vxorps      ymm0, ymm0, ymm0
        shr         rsi, 3
        jz          2f
1:      vmovups     ymm1, [rdi]
        vmulps      ymm1, ymm1, ymm1
        vaddps      ymm0, ymm0, ymm1
        add         rdi, 32
        dec         rsi
        jnz         1b
2:      HSUM_YMM0
        vzeroupper
        ret

        .globl f32_sumsq_sse
f32_sumsq_sse:
        xorps       xmm0, xmm0
        shr         rsi, 2
        jz          2f
1:      movups      xmm1, [rdi]
        mulps       xmm1, xmm1
        addps       xmm0, xmm1
        add         rdi, 16
        dec         rsi
        jnz         1b
2:      HSUM_XMM0
        ret

        .globl f32_scale_mul_avx
f32_scale_mul_avx:
        vshufps     xmm0, xmm0, xmm0, 0
        vinsertf128 ymm2, ymm0, xmm0, 1
        shr         rcx, 3
        jz          2f
1:      vmovups     ymm1, [rsi]
        vmulps      ymm1, ymm1, [rdx]
        vmulps      ymm1, ymm1, ymm2
        vmovups     [rdi], ymm1
        add         rdi, 32
        add         rsi, 32
        add         rdx, 32
        dec         rcx
        jnz         1b
2:      vzeroupper
        ret

        .globl f32_scale_mul_sse
f32_scale_mul_sse:
        shufps      xmm0, xmm0, 0
        shr         rcx, 2
        jz          2f
1:      movups      xmm1, [rsi]
        movups      xmm2, [rdx]
        mulps       xmm1, xmm2
        mulps       xmm1, xmm0
        movups      [rdi], xmm1
        add         rdi, 16
        add         rsi, 16
        add         rdx, 16
        dec         rcx
        jnz         1b
2:      ret

        .globl f32_absmax_avx
f32_absmax_avx:
        vxorps      ymm0, ymm0, ymm0
        vmovaps     ymm2, [rip + c_absmask]
        shr         rsi, 3
        jz          2f
1:      vandps      ymm1, ymm2, [rdi]
        vmaxps      ymm0, ymm0, ymm1
        add         rdi, 32
        dec         rsi
        jnz         1b
2:      vextractf128 xmm1, ymm0, 1
        vmaxps      xmm0, xmm0, xmm1
        vmovhlps    xmm1, xmm1, xmm0
        vmaxps      xmm0, xmm0, xmm1
        vmovshdup   xmm1, xmm0
        vmaxss      xmm0, xmm0, xmm1
        vzeroupper
        ret

        .globl f32_absmax_sse
f32_absmax_sse:
        xorps       xmm0, xmm0
        movaps      xmm2, [rip + c_absmask]
        shr         rsi, 2
        jz          2f
1:      movups      xmm1, [rdi]
        andps       xmm1, xmm2
        maxps       xmm0, xmm1
        add         rdi, 16
        dec         rsi
        jnz         1b
2:      movhlps     xmm1, xmm0
        maxps       xmm0, xmm1
        movaps      xmm1, xmm0
        shufps      xmm1, xmm1, 0x55
        maxss       xmm0, xmm1
        ret

        .globl f32_relu2_mul_avx
f32_relu2_mul_avx:
        vxorps      ymm3, ymm3, ymm3
        shr         rdx, 3
        jz          2f
1:      vmaxps      ymm1, ymm3, [rdi]
        vmulps      ymm1, ymm1, ymm1
        vmulps      ymm1, ymm1, [rsi]
        vmovups     [rdi], ymm1
        add         rdi, 32
        add         rsi, 32
        dec         rdx
        jnz         1b
2:      vzeroupper
        ret

        .globl f32_relu2_mul_sse
f32_relu2_mul_sse:
        xorps       xmm3, xmm3
        shr         rdx, 2
        jz          2f
1:      movups      xmm1, [rdi]
        movups      xmm2, [rsi]
        maxps       xmm1, xmm3
        mulps       xmm1, xmm1
        mulps       xmm1, xmm2
        movups      [rdi], xmm1
        add         rdi, 16
        add         rsi, 16
        dec         rdx
        jnz         1b
2:      ret

/* NEOX RoPE: a = x[i], b = x[i + n/2] -> (a c - b s, a s + b c)
 * cs = [c0 .. c(n/2-1) | s0 .. s(n/2-1)];  n/2 must be a multiple of 8 (AVX) / 4 */
        .globl f32_rope_avx
f32_rope_avx:
        mov         rax, rdx
        shr         rax, 1                      /* h = n / 2 */
        lea         rcx, [rax * 4]              /* byte offset of the upper half */
        shr         rax, 3
        jz          2f
1:      vmovups     ymm0, [rdi]                 /* a */
        vmovups     ymm1, [rdi + rcx]           /* b */
        vmovups     ymm2, [rsi]                 /* c */
        vmovups     ymm3, [rsi + rcx]           /* s */
        vmulps      ymm4, ymm0, ymm2            /* a c */
        vmulps      ymm5, ymm1, ymm3            /* b s */
        vsubps      ymm4, ymm4, ymm5
        vmulps      ymm0, ymm0, ymm3            /* a s */
        vmulps      ymm1, ymm1, ymm2            /* b c */
        vaddps      ymm0, ymm0, ymm1
        vmovups     [rdi], ymm4
        vmovups     [rdi + rcx], ymm0
        add         rdi, 32
        add         rsi, 32
        dec         rax
        jnz         1b
2:      vzeroupper
        ret

        .globl f32_rope_sse
f32_rope_sse:
        mov         rax, rdx
        shr         rax, 1
        lea         rcx, [rax * 4]
        shr         rax, 2
        jz          2f
1:      movups      xmm0, [rdi]                 /* a */
        movups      xmm1, [rdi + rcx]           /* b */
        movups      xmm2, [rsi]                 /* c */
        movups      xmm3, [rsi + rcx]           /* s */
        movaps      xmm4, xmm0
        mulps       xmm4, xmm2                  /* a c */
        movaps      xmm5, xmm1
        mulps       xmm5, xmm3                  /* b s */
        subps       xmm4, xmm5
        mulps       xmm0, xmm3                  /* a s */
        mulps       xmm1, xmm2                  /* b c */
        addps       xmm0, xmm1
        movups      [rdi], xmm4
        movups      [rdi + rcx], xmm0
        add         rdi, 16
        add         rsi, 16
        dec         rax
        jnz         1b
2:      ret

/* vector exp(x - m), Cephes polynomial, 2^n via exponent-field construction */
        .globl f32_exp_sub_sse
f32_exp_sub_sse:
        shufps      xmm0, xmm0, 0               /* m */
        xorps       xmm7, xmm7                  /* running sum */
        shr         rsi, 2
        jz          2f
1:      movups      xmm1, [rdi]
        subps       xmm1, xmm0
        minps       xmm1, [rip + c_exp_hi]
        maxps       xmm1, [rip + c_exp_lo]
        movaps      xmm2, xmm1
        mulps       xmm2, [rip + c_log2e]
        cvtps2dq    xmm3, xmm2                  /* n (round to nearest) */
        cvtdq2ps    xmm2, xmm3                  /* fn */
        movaps      xmm4, xmm2
        mulps       xmm4, [rip + c_ln2_hi]
        subps       xmm1, xmm4
        movaps      xmm4, xmm2
        mulps       xmm4, [rip + c_ln2_lo]
        addps       xmm1, xmm4                  /* r */
        movaps      xmm4, [rip + c_p0]
        mulps       xmm4, xmm1
        addps       xmm4, [rip + c_p1]
        mulps       xmm4, xmm1
        addps       xmm4, [rip + c_p2]
        mulps       xmm4, xmm1
        addps       xmm4, [rip + c_p3]
        mulps       xmm4, xmm1
        addps       xmm4, [rip + c_p4]
        mulps       xmm4, xmm1
        addps       xmm4, [rip + c_p5]
        movaps      xmm5, xmm1
        mulps       xmm5, xmm1                  /* r^2 */
        mulps       xmm4, xmm5
        addps       xmm4, xmm1
        addps       xmm4, [rip + c_one]         /* exp(r) */
        paddd       xmm3, [rip + c_i127]
        pslld       xmm3, 23                    /* 2^n */
        mulps       xmm4, xmm3
        movups      [rdi], xmm4
        addps       xmm7, xmm4
        add         rdi, 16
        dec         rsi
        jnz         1b
2:      movaps      xmm0, xmm7
        HSUM_XMM0
        ret

        .globl f32_exp_sub_avx2
f32_exp_sub_avx2:
        vbroadcastss ymm0, xmm0
        vxorps      ymm7, ymm7, ymm7
        shr         rsi, 3
        jz          2f
1:      vmovups     ymm1, [rdi]
        vsubps      ymm1, ymm1, ymm0
        vminps      ymm1, ymm1, [rip + c_exp_hi]
        vmaxps      ymm1, ymm1, [rip + c_exp_lo]
        vmulps      ymm2, ymm1, [rip + c_log2e]
        vcvtps2dq   ymm3, ymm2
        vcvtdq2ps   ymm2, ymm3
        vmulps      ymm4, ymm2, [rip + c_ln2_hi]
        vsubps      ymm1, ymm1, ymm4
        vmulps      ymm4, ymm2, [rip + c_ln2_lo]
        vaddps      ymm1, ymm1, ymm4
        vmulps      ymm4, ymm1, [rip + c_p0]
        vaddps      ymm4, ymm4, [rip + c_p1]
        vmulps      ymm4, ymm4, ymm1
        vaddps      ymm4, ymm4, [rip + c_p2]
        vmulps      ymm4, ymm4, ymm1
        vaddps      ymm4, ymm4, [rip + c_p3]
        vmulps      ymm4, ymm4, ymm1
        vaddps      ymm4, ymm4, [rip + c_p4]
        vmulps      ymm4, ymm4, ymm1
        vaddps      ymm4, ymm4, [rip + c_p5]
        vmulps      ymm5, ymm1, ymm1
        vmulps      ymm4, ymm4, ymm5
        vaddps      ymm4, ymm4, ymm1
        vaddps      ymm4, ymm4, [rip + c_one]
        vpaddd      ymm3, ymm3, [rip + c_i127]
        vpslld      ymm3, ymm3, 23
        vmulps      ymm4, ymm4, ymm3
        vmovups     [rdi], ymm4
        vaddps      ymm7, ymm7, ymm4
        add         rdi, 32
        dec         rsi
        jnz         1b
2:      vmovaps     ymm0, ymm7
        HSUM_YMM0
        vzeroupper
        ret

/* activation quantization: q = clamp(round(x*s)), returns sum(q) */
        .globl quant_i8_sse
quant_i8_sse:
        shufps      xmm0, xmm0, 0
        movaps      xmm6, [rip + c_p127]
        movaps      xmm7, [rip + c_m127]
        pxor        xmm8, xmm8                  /* int32 sum */
        shr         rdx, 4
        jz          2f
1:      movups      xmm1, [rsi]
        movups      xmm2, [rsi + 16]
        movups      xmm3, [rsi + 32]
        movups      xmm4, [rsi + 48]
        mulps       xmm1, xmm0
        mulps       xmm2, xmm0
        mulps       xmm3, xmm0
        mulps       xmm4, xmm0
        minps       xmm1, xmm6
        minps       xmm2, xmm6
        minps       xmm3, xmm6
        minps       xmm4, xmm6
        maxps       xmm1, xmm7
        maxps       xmm2, xmm7
        maxps       xmm3, xmm7
        maxps       xmm4, xmm7
        cvtps2dq    xmm1, xmm1
        cvtps2dq    xmm2, xmm2
        cvtps2dq    xmm3, xmm3
        cvtps2dq    xmm4, xmm4
        paddd       xmm8, xmm1
        paddd       xmm8, xmm2
        paddd       xmm8, xmm3
        paddd       xmm8, xmm4
        packssdw    xmm1, xmm2
        packssdw    xmm3, xmm4
        packsswb    xmm1, xmm3
        movdqu      [rdi], xmm1
        add         rdi, 16
        add         rsi, 64
        dec         rdx
        jnz         1b
2:      pshufd      xmm1, xmm8, 0x4E
        paddd       xmm8, xmm1
        pshufd      xmm1, xmm8, 0xB1
        paddd       xmm8, xmm1
        movd        eax, xmm8
        ret

/* ================================================ QEMU TCG integer kernels
 *
 * Under TCG, pmaddubsw / pmaddwd / psignb / pshufb are out-of-line helper
 * calls (~40-80 ns each), while shifts, logic, add and pmullw are emitted as
 * inline host vector code (~1 ns).  These variants therefore widen bytes to
 * int16 with psllw/psraw, multiply with pmullw and widen to int32 with
 * pslld/psrad.  Integer arithmetic only: results are identical to the
 * pmaddubsw kernels above.  On real silicon the pmaddubsw versions win, so
 * ops.c installs these only when CPUID reports the "TCGTCGTCGTCG" hypervisor.
 *
 * I2_S word k of a 32-byte weight row chunk holds bytes 2k (low) and 2k+1
 * (high); group g (shift 6-2g) gives the codes for a[32g + 2k] in bits
 * [6-2g, 7-2g] and for a[32g + 2k + 1] in bits [14-2g, 15-2g].
 */

/* int16 accumulator (src) -> sign-extended int32 lanes added into acc */
.macro WIDEN16_ADD_Y src, acc, tmp
        vpslld      \tmp, \src, 16
        vpsrad      \tmp, \tmp, 16
        vpsrad      \src, \src, 16
        vpaddd      \acc, \acc, \tmp
        vpaddd      \acc, \acc, \src
.endm
.macro WIDEN16_ADD_X src, acc, tmp
        movdqa      \tmp, \src
        pslld       \tmp, 16
        psrad       \tmp, 16
        psrad       \src, 16
        paddd       \acc, \tmp
        paddd       \acc, \src
.endm

/* one 32-weight group: ymm1 = packed words, ymm15 = 0x0003 words */
.macro I2S_TCG_GROUP_Y off, slo, shi, andhi
        vmovdqu     ymm2, [rsi + \off]
        vpsllw      ymm3, ymm2, 8
        vpsraw      ymm3, ymm3, 8               /* even activations, int16 */
        vpsraw      ymm2, ymm2, 8               /* odd activations, int16  */
.if \slo
        vpsrlw      ymm4, ymm1, \slo
        vpand       ymm4, ymm4, ymm15           /* even codes */
.else
        vpand       ymm4, ymm1, ymm15
.endif
        vpsrlw      ymm5, ymm1, \shi            /* odd codes */
.if \andhi
        vpand       ymm5, ymm5, ymm15
.endif
        vpmullw     ymm3, ymm3, ymm4
        vpmullw     ymm2, ymm2, ymm5
        vpaddw      ymm7, ymm7, ymm3
        vpaddw      ymm7, ymm7, ymm2
.endm

        .globl i2s_dot_avx2_tcg
i2s_dot_avx2_tcg:
        vpxor       ymm0, ymm0, ymm0
        vmovdqa     ymm15, [rip + c_w0003]
        shr         rdx, 7
        jz          3f
1:      mov         ecx, 8                      /* int16 lane += <= 8*384 per block */
        cmp         rdx, rcx
        cmovb       rcx, rdx
        sub         rdx, rcx
        vpxor       ymm7, ymm7, ymm7
2:      vmovdqu     ymm1, [rdi]
        I2S_TCG_GROUP_Y 0, 6, 14, 0
        I2S_TCG_GROUP_Y 32, 4, 12, 1
        I2S_TCG_GROUP_Y 64, 2, 10, 1
        I2S_TCG_GROUP_Y 96, 0, 8, 1
        add         rdi, 32
        sub         rsi, -128
        dec         ecx
        jnz         2b
        WIDEN16_ADD_Y ymm7, ymm0, ymm3
        test        rdx, rdx
        jnz         1b
3:      vextracti128 xmm1, ymm0, 1
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0x4E
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0xB1
        vpaddd      xmm0, xmm0, xmm1
        vmovd       eax, xmm0
        vzeroupper
        ret

/* SSE2: one 16-weight half group, src = packed words */
.macro I2S_TCG_HALF_X src, off, slo, shi, andhi
        movdqu      xmm2, [rsi + \off]
        movdqa      xmm3, xmm2
        psllw       xmm3, 8
        psraw       xmm3, 8
        psraw       xmm2, 8
        movdqa      xmm4, \src
.if \slo
        psrlw       xmm4, \slo
.endif
        pand        xmm4, xmm15
        movdqa      xmm5, \src
        psrlw       xmm5, \shi
.if \andhi
        pand        xmm5, xmm15
.endif
        pmullw      xmm3, xmm4
        pmullw      xmm2, xmm5
        paddw       xmm7, xmm3
        paddw       xmm7, xmm2
.endm

        .globl i2s_dot_sse2_tcg
i2s_dot_sse2_tcg:
        pxor        xmm0, xmm0
        movdqa      xmm15, [rip + c_w0003]
        shr         rdx, 7
        jz          3f
1:      mov         ecx, 4                      /* int16 lane += <= 16*384 per block */
        cmp         rdx, rcx
        cmovb       rcx, rdx
        sub         rdx, rcx
        pxor        xmm7, xmm7
2:      movdqu      xmm1, [rdi]
        movdqu      xmm6, [rdi + 16]
        I2S_TCG_HALF_X xmm1, 0, 6, 14, 0
        I2S_TCG_HALF_X xmm6, 16, 6, 14, 0
        I2S_TCG_HALF_X xmm1, 32, 4, 12, 1
        I2S_TCG_HALF_X xmm6, 48, 4, 12, 1
        I2S_TCG_HALF_X xmm1, 64, 2, 10, 1
        I2S_TCG_HALF_X xmm6, 80, 2, 10, 1
        I2S_TCG_HALF_X xmm1, 96, 0, 8, 1
        I2S_TCG_HALF_X xmm6, 112, 0, 8, 1
        add         rdi, 32
        sub         rsi, -128
        dec         ecx
        jnz         2b
        WIDEN16_ADD_X xmm7, xmm0, xmm3
        test        rdx, rdx
        jnz         1b
3:      pshufd      xmm1, xmm0, 0x4E
        paddd       xmm0, xmm1
        pshufd      xmm1, xmm0, 0xB1
        paddd       xmm0, xmm1
        movd        eax, xmm0
        ret

/* ---- 4 rows at once: the activation loads and their int16 widening are
 * shared by four weight rows (TCG loads cost ~10-20 ns each).
 *   void i2s_dot4_{avx2,sse2}_tcg(const u8 *w, i64 stride, const i8 *a,
 *                                 i64 n, i32 out[4])
 * rows are w, w + stride, w + 2*stride, w + 3*stride; n % 128 == 0.
 * int32 partial sums live in a 128-byte stack area between int16 flushes. */

/* one row of one group: X = packed words, acc = int16 accumulator,
 * ymm3/ymm2 = even/odd activations (int16) */
.macro I2S4_ROW_Y X, acc, slo, shi, andhi
.if \slo
        vpsrlw      ymm12, \X, \slo
        vpand       ymm12, ymm12, ymm15
.else
        vpand       ymm12, \X, ymm15
.endif
        vpsrlw      ymm13, \X, \shi
.if \andhi
        vpand       ymm13, ymm13, ymm15
.endif
        vpmullw     ymm12, ymm12, ymm3
        vpmullw     ymm13, ymm13, ymm2
        vpaddw      \acc, \acc, ymm12
        vpaddw      \acc, \acc, ymm13
.endm
.macro I2S4_GROUP_Y off, slo, shi, andhi
        vmovdqu     ymm2, [rdx + \off]
        vpsllw      ymm3, ymm2, 8
        vpsraw      ymm3, ymm3, 8
        vpsraw      ymm2, ymm2, 8
        I2S4_ROW_Y  ymm8, ymm4, \slo, \shi, \andhi
        I2S4_ROW_Y  ymm9, ymm5, \slo, \shi, \andhi
        I2S4_ROW_Y  ymm10, ymm6, \slo, \shi, \andhi
        I2S4_ROW_Y  ymm11, ymm7, \slo, \shi, \andhi
.endm
.macro I2S4_FLUSH_Y acc, off
        vpslld      ymm12, \acc, 16
        vpsrad      ymm12, ymm12, 16
        vpsrad      \acc, \acc, 16
        vpaddd      \acc, \acc, ymm12
        vpaddd      \acc, \acc, [rsp + \off]
        vmovdqu     [rsp + \off], \acc
.endm
.macro HSUM_STORE_Y off, idx
        vmovdqu     ymm0, [rsp + \off]
        vextracti128 xmm1, ymm0, 1
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0x4E
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0xB1
        vpaddd      xmm0, xmm0, xmm1
        vmovd       DWORD PTR [r8 + 4 * \idx], xmm0
.endm

        .globl i2s_dot4_avx2_tcg
i2s_dot4_avx2_tcg:
        sub         rsp, 136
        vpxor       ymm0, ymm0, ymm0
        vmovdqu     [rsp], ymm0
        vmovdqu     [rsp + 32], ymm0
        vmovdqu     [rsp + 64], ymm0
        vmovdqu     [rsp + 96], ymm0
        vmovdqa     ymm15, [rip + c_w0003]
        lea         r9, [rdi + rsi]
        lea         r10, [rdi + 2 * rsi]
        lea         r11, [r9 + 2 * rsi]
        shr         rcx, 7
        jz          3f
1:      mov         eax, 8                      /* int16 lane += <= 8*384 per block */
        cmp         rcx, rax
        cmovb       rax, rcx
        sub         rcx, rax
        vpxor       ymm4, ymm4, ymm4
        vpxor       ymm5, ymm5, ymm5
        vpxor       ymm6, ymm6, ymm6
        vpxor       ymm7, ymm7, ymm7
2:      vmovdqu     ymm8, [rdi]
        vmovdqu     ymm9, [r9]
        vmovdqu     ymm10, [r10]
        vmovdqu     ymm11, [r11]
        I2S4_GROUP_Y 0, 6, 14, 0
        I2S4_GROUP_Y 32, 4, 12, 1
        I2S4_GROUP_Y 64, 2, 10, 1
        I2S4_GROUP_Y 96, 0, 8, 1
        add         rdi, 32
        add         r9, 32
        add         r10, 32
        add         r11, 32
        sub         rdx, -128
        dec         eax
        jnz         2b
        I2S4_FLUSH_Y ymm4, 0
        I2S4_FLUSH_Y ymm5, 32
        I2S4_FLUSH_Y ymm6, 64
        I2S4_FLUSH_Y ymm7, 96
        test        rcx, rcx
        jnz         1b
3:      HSUM_STORE_Y 0, 0
        HSUM_STORE_Y 32, 1
        HSUM_STORE_Y 64, 2
        HSUM_STORE_Y 96, 3
        add         rsp, 136
        vzeroupper
        ret

/* SSE2: 16-byte halves; xmm3/xmm2 = even/odd activations */
.macro I2S4_ROW_X X, acc, slo, shi, andhi
        movdqa      xmm12, \X
.if \slo
        psrlw       xmm12, \slo
.endif
        pand        xmm12, xmm15
        movdqa      xmm13, \X
        psrlw       xmm13, \shi
.if \andhi
        pand        xmm13, xmm15
.endif
        pmullw      xmm12, xmm3
        pmullw      xmm13, xmm2
        paddw       \acc, xmm12
        paddw       \acc, xmm13
.endm
.macro I2S4_GROUP_X off, slo, shi, andhi
        movdqu      xmm2, [rdx + \off]
        movdqa      xmm3, xmm2
        psllw       xmm3, 8
        psraw       xmm3, 8
        psraw       xmm2, 8
        I2S4_ROW_X  xmm8, xmm4, \slo, \shi, \andhi
        I2S4_ROW_X  xmm9, xmm5, \slo, \shi, \andhi
        I2S4_ROW_X  xmm10, xmm6, \slo, \shi, \andhi
        I2S4_ROW_X  xmm11, xmm7, \slo, \shi, \andhi
.endm
.macro I2S4_HALF_X h
        movdqu      xmm8, [rdi + \h]
        movdqu      xmm9, [r9 + \h]
        movdqu      xmm10, [r10 + \h]
        movdqu      xmm11, [r11 + \h]
        I2S4_GROUP_X 0 + \h, 6, 14, 0
        I2S4_GROUP_X 32 + \h, 4, 12, 1
        I2S4_GROUP_X 64 + \h, 2, 10, 1
        I2S4_GROUP_X 96 + \h, 0, 8, 1
.endm
.macro I2S4_FLUSH_X acc, off
        movdqa      xmm12, \acc
        pslld       xmm12, 16
        psrad       xmm12, 16
        psrad       \acc, 16
        paddd       \acc, xmm12
        movdqu      xmm12, [rsp + \off]
        paddd       \acc, xmm12
        movdqu      [rsp + \off], \acc
.endm
.macro HSUM_STORE_X off, idx
        movdqu      xmm0, [rsp + \off]
        pshufd      xmm1, xmm0, 0x4E
        paddd       xmm0, xmm1
        pshufd      xmm1, xmm0, 0xB1
        paddd       xmm0, xmm1
        movd        DWORD PTR [r8 + 4 * \idx], xmm0
.endm

        .globl i2s_dot4_sse2_tcg
i2s_dot4_sse2_tcg:
        sub         rsp, 72
        pxor        xmm0, xmm0
        movdqu      [rsp], xmm0
        movdqu      [rsp + 16], xmm0
        movdqu      [rsp + 32], xmm0
        movdqu      [rsp + 48], xmm0
        movdqa      xmm15, [rip + c_w0003]
        lea         r9, [rdi + rsi]
        lea         r10, [rdi + 2 * rsi]
        lea         r11, [r9 + 2 * rsi]
        shr         rcx, 7
        jz          3f
1:      mov         eax, 4                      /* int16 lane += <= 16*384 per block */
        cmp         rcx, rax
        cmovb       rax, rcx
        sub         rcx, rax
        pxor        xmm4, xmm4
        pxor        xmm5, xmm5
        pxor        xmm6, xmm6
        pxor        xmm7, xmm7
2:      I2S4_HALF_X 0
        I2S4_HALF_X 16
        add         rdi, 32
        add         r9, 32
        add         r10, 32
        add         r11, 32
        sub         rdx, -128
        dec         eax
        jnz         2b
        I2S4_FLUSH_X xmm4, 0
        I2S4_FLUSH_X xmm5, 16
        I2S4_FLUSH_X xmm6, 32
        I2S4_FLUSH_X xmm7, 48
        test        rcx, rcx
        jnz         1b
3:      HSUM_STORE_X 0, 0
        HSUM_STORE_X 16, 1
        HSUM_STORE_X 32, 2
        HSUM_STORE_X 48, 3
        add         rsp, 72
        ret

/* int8 x int8, |x|,|y| <= 127: two int16 products per word lane fit int16 */
        .globl i8_dot_avx2_tcg
i8_dot_avx2_tcg:
        vpxor       ymm0, ymm0, ymm0
        shr         rdx, 5
        jz          2f
1:      vmovdqu     ymm1, [rdi]
        vmovdqu     ymm2, [rsi]
        vpsllw      ymm3, ymm1, 8
        vpsraw      ymm3, ymm3, 8
        vpsraw      ymm1, ymm1, 8
        vpsllw      ymm4, ymm2, 8
        vpsraw      ymm4, ymm4, 8
        vpsraw      ymm2, ymm2, 8
        vpmullw     ymm3, ymm3, ymm4
        vpmullw     ymm1, ymm1, ymm2
        vpaddw      ymm1, ymm1, ymm3            /* <= 2*127*127 = 32258 */
        WIDEN16_ADD_Y ymm1, ymm0, ymm3
        add         rdi, 32
        add         rsi, 32
        dec         rdx
        jnz         1b
2:      vextracti128 xmm1, ymm0, 1
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0x4E
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0xB1
        vpaddd      xmm0, xmm0, xmm1
        vmovd       eax, xmm0
        vzeroupper
        ret

        .globl i8_dot_sse2_tcg
i8_dot_sse2_tcg:
        pxor        xmm0, xmm0
        shr         rdx, 4
        jz          2f
1:      movdqu      xmm1, [rdi]
        movdqu      xmm2, [rsi]
        movdqa      xmm3, xmm1
        movdqa      xmm4, xmm2
        psllw       xmm3, 8
        psllw       xmm4, 8
        psraw       xmm3, 8
        psraw       xmm4, 8
        psraw       xmm1, 8
        psraw       xmm2, 8
        pmullw      xmm3, xmm4
        pmullw      xmm1, xmm2
        paddw       xmm1, xmm3
        WIDEN16_ADD_X xmm1, xmm0, xmm3
        add         rdi, 16
        add         rsi, 16
        dec         rdx
        jnz         1b
2:      pshufd      xmm1, xmm0, 0x4E
        paddd       xmm0, xmm1
        pshufd      xmm1, xmm0, 0xB1
        paddd       xmm0, xmm1
        movd        eax, xmm0
        ret

/* ---- int8 rows x one int8 vector, 4 rows at once (LM head under TCG)
 *   void i8_dot4_{avx2,sse2}_tcg(const i8 *x, i64 stride, const i8 *y,
 *                                i64 n, i32 out[4])   n % 32 (16) == 0 */
.macro I8_4_ROW_Y ptr, acc
        vmovdqu     ymm8, [\ptr]
        vpsllw      ymm9, ymm8, 8
        vpsraw      ymm9, ymm9, 8
        vpsraw      ymm8, ymm8, 8
        vpmullw     ymm9, ymm9, ymm3
        vpmullw     ymm8, ymm8, ymm2
        vpaddw      ymm8, ymm8, ymm9            /* <= 2*127*127 */
        vpslld      ymm9, ymm8, 16
        vpsrad      ymm9, ymm9, 16
        vpsrad      ymm8, ymm8, 16
        vpaddd      \acc, \acc, ymm9
        vpaddd      \acc, \acc, ymm8
.endm
.macro HSUM_ACC_Y acc, accx, idx
        vextracti128 xmm1, \acc, 1
        vpaddd      xmm0, xmm1, \accx
        vpshufd     xmm1, xmm0, 0x4E
        vpaddd      xmm0, xmm0, xmm1
        vpshufd     xmm1, xmm0, 0xB1
        vpaddd      xmm0, xmm0, xmm1
        vmovd       DWORD PTR [r8 + 4 * \idx], xmm0
.endm

        .globl i8_dot4_avx2_tcg
i8_dot4_avx2_tcg:
        vpxor       ymm4, ymm4, ymm4
        vpxor       ymm5, ymm5, ymm5
        vpxor       ymm6, ymm6, ymm6
        vpxor       ymm7, ymm7, ymm7
        lea         r9, [rdi + rsi]
        lea         r10, [rdi + 2 * rsi]
        lea         r11, [r9 + 2 * rsi]
        shr         rcx, 5
        jz          2f
1:      vmovdqu     ymm2, [rdx]
        vpsllw      ymm3, ymm2, 8
        vpsraw      ymm3, ymm3, 8
        vpsraw      ymm2, ymm2, 8
        I8_4_ROW_Y  rdi, ymm4
        I8_4_ROW_Y  r9, ymm5
        I8_4_ROW_Y  r10, ymm6
        I8_4_ROW_Y  r11, ymm7
        add         rdi, 32
        add         r9, 32
        add         r10, 32
        add         r11, 32
        add         rdx, 32
        dec         rcx
        jnz         1b
2:      HSUM_ACC_Y  ymm4, xmm4, 0
        HSUM_ACC_Y  ymm5, xmm5, 1
        HSUM_ACC_Y  ymm6, xmm6, 2
        HSUM_ACC_Y  ymm7, xmm7, 3
        vzeroupper
        ret

.macro I8_4_ROW_X ptr, acc
        movdqu      xmm8, [\ptr]
        movdqa      xmm9, xmm8
        psllw       xmm9, 8
        psraw       xmm9, 8
        psraw       xmm8, 8
        pmullw      xmm9, xmm3
        pmullw      xmm8, xmm2
        paddw       xmm8, xmm9
        movdqa      xmm9, xmm8
        pslld       xmm9, 16
        psrad       xmm9, 16
        psrad       xmm8, 16
        paddd       \acc, xmm9
        paddd       \acc, xmm8
.endm
.macro HSUM_ACC_X acc, idx
        pshufd      xmm1, \acc, 0x4E
        paddd       \acc, xmm1
        pshufd      xmm1, \acc, 0xB1
        paddd       \acc, xmm1
        movd        DWORD PTR [r8 + 4 * \idx], \acc
.endm

        .globl i8_dot4_sse2_tcg
i8_dot4_sse2_tcg:
        pxor        xmm4, xmm4
        pxor        xmm5, xmm5
        pxor        xmm6, xmm6
        pxor        xmm7, xmm7
        lea         r9, [rdi + rsi]
        lea         r10, [rdi + 2 * rsi]
        lea         r11, [r9 + 2 * rsi]
        shr         rcx, 4
        jz          2f
1:      movdqu      xmm2, [rdx]
        movdqa      xmm3, xmm2
        psllw       xmm3, 8
        psraw       xmm3, 8
        psraw       xmm2, 8
        I8_4_ROW_X  rdi, xmm4
        I8_4_ROW_X  r9, xmm5
        I8_4_ROW_X  r10, xmm6
        I8_4_ROW_X  r11, xmm7
        add         rdi, 16
        add         r9, 16
        add         r10, 16
        add         r11, 16
        add         rdx, 16
        dec         rcx
        jnz         1b
2:      HSUM_ACC_X  xmm4, 0
        HSUM_ACC_X  xmm5, 1
        HSUM_ACC_X  xmm6, 2
        HSUM_ACC_X  xmm7, 3
        ret

        .section .note.GNU-stack, "", @progbits
