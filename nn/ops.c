/* nn/ops.c - runtime dispatch over the asm kernels + scalar references */
#include "ops.h"
#include "kplat.h"

/* asm kernels (arch/x86_64/simd.S) */
int32_t i2s_dot_avx2(const uint8_t *, const int8_t *, int64_t);
int32_t i2s_dot_ssse3(const uint8_t *, const int8_t *, int64_t);
int32_t i2s_dot_sse2(const uint8_t *, const int8_t *, int64_t);
int32_t i8_dot_avx2(const int8_t *, const int8_t *, int64_t);
int32_t i8_dot_ssse3(const int8_t *, const int8_t *, int64_t);
int32_t i8_dot_sse2(const int8_t *, const int8_t *, int64_t);
float f32_dot_avx(const float *, const float *, int64_t);
float f32_dot_sse(const float *, const float *, int64_t);
void f32_axpy_avx(float *, const float *, float, int64_t);
void f32_axpy_sse(float *, const float *, float, int64_t);
float f32_sumsq_avx(const float *, int64_t);
float f32_sumsq_sse(const float *, int64_t);
void f32_scale_mul_avx(float *, const float *, const float *, float, int64_t);
void f32_scale_mul_sse(float *, const float *, const float *, float, int64_t);
float f32_absmax_avx(const float *, int64_t);
float f32_absmax_sse(const float *, int64_t);
void f32_relu2_mul_avx(float *, const float *, int64_t);
void f32_relu2_mul_sse(float *, const float *, int64_t);
void f32_rope_avx(float *, const float *, int64_t);
void f32_rope_sse(float *, const float *, int64_t);
float f32_exp_sub_avx2(float *, float, int64_t);
float f32_exp_sub_sse(float *, float, int64_t);
int32_t quant_i8_sse(int8_t *, const float *, float, int64_t);
int32_t i2s_dot_avx2_tcg(const uint8_t *, const int8_t *, int64_t);
int32_t i2s_dot_sse2_tcg(const uint8_t *, const int8_t *, int64_t);
int32_t i8_dot_avx2_tcg(const int8_t *, const int8_t *, int64_t);
int32_t i8_dot_sse2_tcg(const int8_t *, const int8_t *, int64_t);
void i2s_dot4_avx2_tcg(const uint8_t *, int64_t, const int8_t *, int64_t, int32_t *);
void i2s_dot4_sse2_tcg(const uint8_t *, int64_t, const int8_t *, int64_t, int32_t *);
void i8_dot4_avx2_tcg(const int8_t *, int64_t, const int8_t *, int64_t, int32_t *);
void i8_dot4_sse2_tcg(const int8_t *, int64_t, const int8_t *, int64_t, int32_t *);

/* ------------------------------------------------------- scalar references */
static int32_t i2s_dot_c(const uint8_t *w, const int8_t *a, int64_t n)
{
    int32_t s = 0;
    for (int64_t b = 0; b < n / 128; b++) {
        const uint8_t *pw = w + b * 32;
        const int8_t *pa = a + b * 128;
        for (int j = 0; j < 32; j++) {
            uint8_t x = pw[j];
            s += (int32_t)((x >> 6) & 3) * pa[j];
            s += (int32_t)((x >> 4) & 3) * pa[j + 32];
            s += (int32_t)((x >> 2) & 3) * pa[j + 64];
            s += (int32_t)(x & 3) * pa[j + 96];
        }
    }
    return s;
}
static int32_t i8_dot_c(const int8_t *x, const int8_t *y, int64_t n)
{
    int32_t s = 0;
    for (int64_t i = 0; i < n; i++)
        s += (int32_t)x[i] * y[i];
    return s;
}
static float dot_c(const float *a, const float *b, int64_t n)
{
    float s = 0;
    for (int64_t i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}
static void axpy_c(float *y, const float *x, float a, int64_t n)
{
    for (int64_t i = 0; i < n; i++)
        y[i] += a * x[i];
}
static float sumsq_c(const float *x, int64_t n)
{
    float s = 0;
    for (int64_t i = 0; i < n; i++)
        s += x[i] * x[i];
    return s;
}
static void scale_mul_c(float *o, const float *x, const float *w, float s, int64_t n)
{
    for (int64_t i = 0; i < n; i++)
        o[i] = x[i] * w[i] * s;
}
static float absmax_c(const float *x, int64_t n)
{
    float m = 0;
    for (int64_t i = 0; i < n; i++) {
        float v = k_fabsf(x[i]);
        if (v > m)
            m = v;
    }
    return m;
}
static void relu2_mul_c(float *g, const float *u, int64_t n)
{
    for (int64_t i = 0; i < n; i++) {
        float r = g[i] > 0 ? g[i] : 0;
        g[i] = r * r * u[i];
    }
}
/* NEOX RoPE (what llama.cpp uses for bitnet-b1.58): x[i] pairs with x[i + n/2];
 * cs = [cos 0..n/2-1 | sin 0..n/2-1] */
static void rope_c(float *x, const float *cs, int64_t n)
{
    const int64_t h = n / 2;
    for (int64_t i = 0; i < h; i++) {
        float a = x[i], b = x[i + h], c = cs[i], s = cs[i + h];
        x[i] = a * c - b * s;
        x[i + h] = a * s + b * c;
    }
}
static float exp_sub_c(float *x, float m, int64_t n)
{
    float s = 0;
    for (int64_t i = 0; i < n; i++) {
        x[i] = k_expf(x[i] - m);
        s += x[i];
    }
    return s;
}
static int32_t quant_i8_c(int8_t *q, const float *x, float s, int64_t n)
{
    int32_t sum = 0;
    for (int64_t i = 0; i < n; i++) {
        float v = x[i] * s;
        if (v > 127.f)
            v = 127.f;
        if (v < -127.f)
            v = -127.f;
        /* round half to even, matching cvtps2dq */
        float fl = (float)(int32_t)(v < 0 ? v - 1.0f : v);
        if (fl > v)
            fl -= 1.0f;
        float frac = v - fl;
        int32_t r = (int32_t)fl;
        if (frac > 0.5f || (frac == 0.5f && (r & 1)))
            r++;
        q[i] = (int8_t)r;
        sum += r;
    }
    return sum;
}

ops_t g_ops;
static int g_has[4];

static const ops_t k_tables[4] = {
    [SIMD_SCALAR] = { SIMD_SCALAR, "scalar", i2s_dot_c, i8_dot_c, dot_c, axpy_c, sumsq_c,
                      scale_mul_c, absmax_c, relu2_mul_c, rope_c, exp_sub_c, 1, quant_i8_c },
    [SIMD_SSE2] = { SIMD_SSE2, "SSE2", i2s_dot_sse2, i8_dot_sse2, f32_dot_sse, f32_axpy_sse,
                    f32_sumsq_sse, f32_scale_mul_sse, f32_absmax_sse, f32_relu2_mul_sse,
                    f32_rope_sse, f32_exp_sub_sse, 4, quant_i8_sse },
    [SIMD_SSSE3] = { SIMD_SSSE3, "SSSE3", i2s_dot_ssse3, i8_dot_ssse3, f32_dot_sse, f32_axpy_sse,
                     f32_sumsq_sse, f32_scale_mul_sse, f32_absmax_sse, f32_relu2_mul_sse,
                     f32_rope_sse, f32_exp_sub_sse, 4, quant_i8_sse },
    [SIMD_AVX2] = { SIMD_AVX2, "AVX2", i2s_dot_avx2, i8_dot_avx2, f32_dot_avx, f32_axpy_avx,
                    f32_sumsq_avx, f32_scale_mul_avx, f32_absmax_avx, f32_relu2_mul_avx,
                    f32_rope_avx, f32_exp_sub_avx2, 8, quant_i8_sse },
};
static int g_avx;   /* AVX1 float kernels usable even without AVX2 */
static int g_tcg;   /* running under QEMU TCG: use the emulator-tuned int kernels */

static const char *const k_tcg_names[4] = { "scalar", "SSE2/tcg", "SSSE3/tcg", "AVX2/tcg" };

const char *ops_level_name(simd_level_t l) { return g_tcg ? k_tcg_names[l] : k_tables[l].name; }

int ops_set_level(simd_level_t lvl)
{
    if (lvl > SIMD_AVX2 || !g_has[lvl])
        return 0;
    g_ops = k_tables[lvl];
    if (lvl == SIMD_SSSE3 && g_avx) {
        /* Ivy/Sandy Bridge: integer SSSE3 + 256-bit AVX1 float kernels */
        g_ops.dot = f32_dot_avx;
        g_ops.axpy = f32_axpy_avx;
        g_ops.sumsq = f32_sumsq_avx;
        g_ops.scale_mul = f32_scale_mul_avx;
        g_ops.absmax = f32_absmax_avx;
        g_ops.relu2_mul = f32_relu2_mul_avx;
        g_ops.rope = f32_rope_avx;
        g_ops.name = "SSSE3+AVX";
    }
    if (g_tcg && lvl != SIMD_SCALAR) {
        /* bit-identical integer results; pmullw instead of TCG helper ops */
        g_ops.i2s_dot = lvl == SIMD_AVX2 ? i2s_dot_avx2_tcg : i2s_dot_sse2_tcg;
        g_ops.i8_dot = lvl == SIMD_AVX2 ? i8_dot_avx2_tcg : i8_dot_sse2_tcg;
        g_ops.i2s_dot4 = lvl == SIMD_AVX2 ? i2s_dot4_avx2_tcg : i2s_dot4_sse2_tcg;
        g_ops.i8_dot4 = lvl == SIMD_AVX2 ? i8_dot4_avx2_tcg : i8_dot4_sse2_tcg;
        g_ops.name = lvl == SIMD_SSSE3 && g_avx ? "SSSE3+AVX/tcg" : k_tcg_names[lvl];
    }
    return 1;
}

void ops_set_tcg(int on)
{
    g_tcg = on != 0;
    ops_set_level(g_ops.level);
}

int ops_tcg(void) { return g_tcg; }

simd_level_t ops_init(int sse2, int ssse3, int avx, int avx2)
{
    g_has[SIMD_SCALAR] = 1;
    g_has[SIMD_SSE2] = sse2;
    g_has[SIMD_SSSE3] = sse2 && ssse3;
    g_has[SIMD_AVX2] = avx && avx2 && ssse3;
    g_avx = avx;
    simd_level_t l = SIMD_SCALAR;
    for (int i = SIMD_AVX2; i >= 0; i--)
        if (g_has[i]) {
            l = (simd_level_t)i;
            break;
        }
    ops_set_level(l);
    return l;
}

/* ------------------------------------------------------------------ helpers */
void op_softmax(float *x, int n)
{
    float m = x[0];
    for (int i = 1; i < n; i++)
        if (x[i] > m)
            m = x[i];
    int nv = (n / g_ops.exp_step) * g_ops.exp_step;
    float s = nv ? g_ops.exp_sub(x, m, nv) : 0.0f;
    for (int i = nv; i < n; i++) {
        x[i] = k_expf(x[i] - m);
        s += x[i];
    }
    float inv = 1.0f / s;
    for (int i = 0; i < n; i++)
        x[i] *= inv;
}

float op_rmsnorm(float *out, const float *x, const float *w, int n, float eps)
{
    float ss = g_ops.sumsq(x, n) / (float)n;
    float inv = 1.0f / k_sqrtf(ss + eps);
    g_ops.scale_mul(out, x, w, inv, n);
    return inv;
}

float op_quant_act(int8_t *q, const float *x, int n, int32_t *sum)
{
    float amax = g_ops.absmax(x, n);
    if (amax < 1e-5f)
        amax = 1e-5f;
    *sum = g_ops.quant_i8(q, x, 127.0f / amax, n);
    return amax / 127.0f;
}

/* ----------------------------------------------------------------- selftest */
static uint64_t g_seed = 0x1234ABCDull;

int ops_selftest(void)
{
    enum { N = 1280 };     /* 10 blocks: crosses the int16 flush boundaries */
    static uint8_t w[N / 4] __attribute__((aligned(64)));
    static int8_t a[N] __attribute__((aligned(64))), b[N] __attribute__((aligned(64)));
    static float x[N] __attribute__((aligned(64))), y[N] __attribute__((aligned(64)));
    static float z[N] __attribute__((aligned(64))), r1[N] __attribute__((aligned(64)));
    static float r2[N] __attribute__((aligned(64)));
    static int8_t q1[N] __attribute__((aligned(64))), q2[N] __attribute__((aligned(64)));

    for (int i = 0; i < N / 4; i++) {
        uint8_t v = 0;
        for (int k = 0; k < 4; k++)
            v = (uint8_t)(v << 2 | (k_rand_u64(&g_seed) % 3));
        w[i] = v;
    }
    for (int i = 0; i < N; i++) {
        a[i] = (int8_t)((int)(k_rand_u64(&g_seed) % 255) - 127);
        b[i] = (int8_t)((int)(k_rand_u64(&g_seed) % 255) - 127);
        x[i] = k_rand_f32(&g_seed) * 4.0f - 2.0f;
        y[i] = k_rand_f32(&g_seed) * 4.0f - 2.0f;
    }
    /* extreme case for overflow checks */
    a[0] = -127; a[32] = -127; a[64] = -127; a[96] = -127;
    static uint8_t wx[N / 4] __attribute__((aligned(64)));
    static int8_t ax[N] __attribute__((aligned(64)));
    memset(wx, 0xAA, sizeof(wx));       /* every code = 2 (+1) */
    memset(ax, 127, sizeof(ax));        /* every activation saturated */

    const ops_t ref = k_tables[SIMD_SCALAR];
    ops_t saved = g_ops;
    int fails = 0;
    for (int lv = SIMD_SSE2; lv <= SIMD_AVX2; lv++) {
        if (!ops_set_level((simd_level_t)lv))
            continue;
        int f = 0;
        f += g_ops.i2s_dot(w, a, N) != ref.i2s_dot(w, a, N);
        f += g_ops.i2s_dot(wx, ax, N) != ref.i2s_dot(wx, ax, N);
        f += g_ops.i2s_dot(w, a, 384) != ref.i2s_dot(w, a, 384);
        f += g_ops.i8_dot(a, b, N) != ref.i8_dot(a, b, N);
        if (lv != SIMD_SSSE3) {     /* emulator-tuned variants, whatever g_tcg says */
            int32_t (*ti2s)(const uint8_t *, const int8_t *, int64_t) =
                lv == SIMD_AVX2 ? i2s_dot_avx2_tcg : i2s_dot_sse2_tcg;
            int32_t (*ti8)(const int8_t *, const int8_t *, int64_t) =
                lv == SIMD_AVX2 ? i8_dot_avx2_tcg : i8_dot_sse2_tcg;
            f += ti2s(w, a, N) != ref.i2s_dot(w, a, N);
            f += ti2s(wx, ax, N) != ref.i2s_dot(wx, ax, N);
            f += ti2s(w, a, 384) != ref.i2s_dot(w, a, 384);
            f += ti8(a, b, N) != ref.i8_dot(a, b, N);
            void (*t4)(const uint8_t *, int64_t, const int8_t *, int64_t, int32_t *) =
                lv == SIMD_AVX2 ? i2s_dot4_avx2_tcg : i2s_dot4_sse2_tcg;
            int32_t o4[4];
            t4(w, 32, a, 512, o4);      /* rows w + 32k overlap: still 4 valid rows */
            for (int r = 0; r < 4; r++)
                f += o4[r] != ref.i2s_dot(w + 32 * r, a, 512);
            t4(wx, 64, ax, 640, o4);
            for (int r = 0; r < 4; r++)
                f += o4[r] != ref.i2s_dot(wx + 64 * r, ax, 640);
            void (*t8)(const int8_t *, int64_t, const int8_t *, int64_t, int32_t *) =
                lv == SIMD_AVX2 ? i8_dot4_avx2_tcg : i8_dot4_sse2_tcg;
            t8(a, 96, b, N - 384, o4);
            for (int r = 0; r < 4; r++)
                f += o4[r] != ref.i8_dot(a + 96 * r, b, N - 384);
        }
        f += k_fabsf(g_ops.dot(x, y, N) - ref.dot(x, y, N)) > 1e-2f;
        f += k_fabsf(g_ops.sumsq(x, N) - ref.sumsq(x, N)) > 1e-2f;
        f += g_ops.absmax(x, N) != ref.absmax(x, N);
        int32_t s1 = g_ops.quant_i8(q1, x, 50.0f, N), s2 = ref.quant_i8(q2, x, 50.0f, N);
        f += s1 != s2;
        for (int i = 0; i < N; i++)
            f += q1[i] != q2[i];
        memcpy(r1, x, sizeof(x));
        memcpy(r2, x, sizeof(x));
        g_ops.rope(r1, y, N);
        ref.rope(r2, y, N);
        for (int i = 0; i < N; i++)
            f += k_fabsf(r1[i] - r2[i]) > 1e-5f;
        memcpy(r1, x, sizeof(x));
        memcpy(r2, x, sizeof(x));
        g_ops.relu2_mul(r1, y, N);
        ref.relu2_mul(r2, y, N);
        for (int i = 0; i < N; i++)
            f += k_fabsf(r1[i] - r2[i]) > 1e-5f;
        memcpy(r1, x, sizeof(x));
        memcpy(r2, x, sizeof(x));
        float e1 = g_ops.exp_sub(r1, 1.0f, N), e2 = ref.exp_sub(r2, 1.0f, N);
        f += k_fabsf(e1 - e2) > 1e-3f * e2;
        for (int i = 0; i < N; i++)
            f += k_fabsf(r1[i] - r2[i]) > 1e-5f * (1.0f + r2[i]);
        memcpy(z, y, sizeof(y));
        memcpy(r2, y, sizeof(y));
        g_ops.axpy(z, x, 0.37f, N);
        ref.axpy(r2, x, 0.37f, N);
        for (int i = 0; i < N; i++)
            f += k_fabsf(z[i] - r2[i]) > 1e-5f;
        g_ops.scale_mul(z, x, y, 1.7f, N);
        ref.scale_mul(r2, x, y, 1.7f, N);
        for (int i = 0; i < N; i++)
            f += k_fabsf(z[i] - r2[i]) > 1e-5f;
        kplat_log("  selftest %-14s %s\n", g_ops.name, f ? "FAIL" : "ok");
        fails += f;
    }
    g_ops = saved;
    return fails;
}
