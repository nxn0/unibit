/* kernel/lib.h - freestanding runtime: memory/string helpers, math, printf */
#ifndef UNIBIT_LIB_H
#define UNIBIT_LIB_H

#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>

#ifndef ARRAY_SIZE
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#endif
#ifndef ALIGN_UP
#define ALIGN_UP(x, a) (((x) + ((a) - 1)) & ~((uint64_t)(a) - 1))
#endif
#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

#ifdef UNIBIT_HOSTED
#include <string.h>     /* hosted test harness: libc provides these */
#else
void  *memcpy(void *dst, const void *src, size_t n);
void  *memmove(void *dst, const void *src, size_t n);
void  *memset(void *dst, int c, size_t n);
int    memcmp(const void *a, const void *b, size_t n);
size_t strlen(const char *s);
int    strcmp(const char *a, const char *b);
int    strncmp(const char *a, const char *b, size_t n);
char  *strstr(const char *h, const char *n);
#endif

/* ---- math (single/double precision, no libm) ---- */
static inline float k_sqrtf(float x)
{
    float r;
    __asm__("sqrtss %1, %0" : "=x"(r) : "x"(x));
    return r;
}
static inline double k_sqrt(double x)
{
    double r;
    __asm__("sqrtsd %1, %0" : "=x"(r) : "x"(x));
    return r;
}
static inline float k_fabsf(float x)
{
    union { float f; uint32_t u; } v = { x };
    v.u &= 0x7FFFFFFFu;
    return v.f;
}
float  k_expf(float x);              /* fast expf, rel err ~1e-7 */
double k_exp(double x);
double k_log(double x);
double k_pow(double b, double e);
void   k_sincos(double x, double *s, double *c);
float  k_strtof(const char *s);
long   k_atol(const char *s);

/* ---- formatted output ---- */
typedef void (*k_putc_fn)(char c, void *ctx);
int k_vformat(k_putc_fn out, void *ctx, const char *fmt, va_list ap);
int k_snprintf(char *buf, size_t n, const char *fmt, ...);
int kprintf(const char *fmt, ...);   /* -> console */

/* ---- xorshift RNG ---- */
uint64_t k_rand_u64(uint64_t *state);
float    k_rand_f32(uint64_t *state);  /* [0,1) */

#endif
