#include "bitnet_math.h"
#include <stdlib.h>

float bn_fabsf(float x)
{
    return x < 0.0f ? -x : x;
}

float bn_floorf(float x)
{
    int32_t i = (int32_t)x;
    return (x < (float)i) ? (float)(i - 1) : (float)i;
}

float bn_roundf(float x)
{
    return (x >= 0.0f) ? bn_floorf(x + 0.5f) : -bn_floorf(-x + 0.5f);
}

float bn_sqrtf(float x)
{
    float res;
    if (x <= 0.0f) {
        return 0.0f;
    }
    __asm__ __volatile__("sqrtss %1, %0" : "=x"(res) : "x"(x));
    return res;
}

/* Accurate range-reduced expf(x) using 2^k * exp(r), |r| <= ln(2)/2 */
float bn_expf(float x)
{
    const float ln2 = 0.6931471805599453f;
    const float inv_ln2 = 1.4426950408889634f;
    float kf, r, p;
    int32_t k;
    union {
        float f;
        uint32_t u;
    } scale;

    if (x > 88.0f) {
        return 3.4028234e38f;
    }
    if (x < -88.0f) {
        return 0.0f;
    }

    kf = bn_roundf(x * inv_ln2);
    k = (int32_t)kf;
    r = x - kf * ln2;

    /* Horner polynomial for exp(r) on [-0.35, 0.35] */
    p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
        r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));

    scale.u = (uint32_t)(k + 127) << 23;
    return p * scale.f;
}

/* Reduce angle to [-pi, pi] and evaluate sinf/cosf */
static float reduce_pi(float x)
{
    const float two_pi = 6.2831853071795865f;
    const float inv_two_pi = 0.15915494309189535f;
    float n = bn_roundf(x * inv_two_pi);
    return x - n * two_pi;
}

float bn_sinf(float x)
{
    const float pi = 3.1415926535897932f;
    const float half_pi = 1.5707963267948966f;
    float x2;

    x = reduce_pi(x);
    if (x > half_pi) {
        x = pi - x;
    } else if (x < -half_pi) {
        x = -pi - x;
    }

    x2 = x * x;
    return x * (1.0f + x2 * (-0.16666667f + x2 * (0.008333334f +
        x2 * (-0.0001984127f + x2 * 0.000002755732f))));
}

float bn_cosf(float x)
{
    const float half_pi = 1.5707963267948966f;
    return bn_sinf(x + half_pi);
}

/* Compute base^exp via exp(exp * ln(base)) for positive base */
float bn_powf(float base, float exponent)
{
    union {
        float f;
        uint32_t u;
    } v;
    int32_t e;
    float m, z, z2, ln_m, ln_b;

    if (exponent == 0.0f) {
        return 1.0f;
    }
    if (base <= 0.0f) {
        return 0.0f;
    }

    v.f = base;
    e = (int32_t)((v.u >> 23) & 0xFF) - 127;
    v.u = (v.u & 0x007FFFFFU) | (127U << 23);
    m = v.f; /* m in [1, 2) */
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    /* ln(m) = 2 * (z + z^3/3 + z^5/5 + z^7/7) where z = (m-1)/(m+1) */
    z = (m - 1.0f) / (m + 1.0f);
    z2 = z * z;
    ln_m = 2.0f * z * (1.0f + z2 * (0.33333334f + z2 * (0.2f + z2 * 0.14285715f)));
    ln_b = (float)e * 0.6931471805599453f + ln_m;
    return bn_expf(exponent * ln_b);
}
