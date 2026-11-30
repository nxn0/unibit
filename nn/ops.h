/* nn/ops.h - SIMD kernel dispatch (AVX2 / SSSE3 / SSE2 / scalar) */
#ifndef UNIBIT_OPS_H
#define UNIBIT_OPS_H

#include <stdint.h>

typedef enum { SIMD_SCALAR = 0, SIMD_SSE2, SIMD_SSSE3, SIMD_AVX2 } simd_level_t;

typedef struct {
    simd_level_t level;
    const char *name;
    int32_t (*i2s_dot)(const uint8_t *w, const int8_t *a, int64_t n);
    int32_t (*i8_dot)(const int8_t *x, const int8_t *y, int64_t n);
    float (*dot)(const float *a, const float *b, int64_t n);
    void (*axpy)(float *y, const float *x, float alpha, int64_t n);
    float (*sumsq)(const float *x, int64_t n);
    void (*scale_mul)(float *o, const float *x, const float *w, float s, int64_t n);
    float (*absmax)(const float *x, int64_t n);
    void (*relu2_mul)(float *g, const float *u, int64_t n);
    void (*rope)(float *x, const float *cs, int64_t n);  /* NEOX halves; n % 16 == 0 */
    float (*exp_sub)(float *x, float m, int64_t n);   /* asm part only */
    int exp_step;                                      /* vector width */
    int32_t (*quant_i8)(int8_t *q, const float *x, float s, int64_t n);
    /* optional: 4 I2_S rows (w + k*stride) against one activation vector;
     * 0 when the single-row kernel is the better choice (native CPUs) */
    void (*i2s_dot4)(const uint8_t *w, int64_t stride, const int8_t *a, int64_t n,
                     int32_t out[4]);
    void (*i8_dot4)(const int8_t *x, int64_t stride, const int8_t *y, int64_t n,
                    int32_t out[4]);
} ops_t;

extern ops_t g_ops;

/* cpu feature flags in, picks the best level; returns chosen level */
simd_level_t ops_init(int has_sse2, int has_ssse3, int has_avx, int has_avx2);
int  ops_set_level(simd_level_t lvl);   /* returns 0 if unsupported */
/* QEMU TCG: swap in the pmullw-based integer kernels (same results, fewer
 * emulator helper calls); re-applies the current level */
void ops_set_tcg(int on);
int  ops_tcg(void);
int  ops_selftest(void);                /* every available level vs scalar */
const char *ops_level_name(simd_level_t l);

/* helpers built on g_ops */
void  op_softmax(float *x, int n);
float op_rmsnorm(float *out, const float *x, const float *w, int n, float eps);
/* int8 absmax quantization; returns amax/127 dequant scale and sum(q) */
float op_quant_act(int8_t *q, const float *x, int n, int32_t *sum);

#endif
