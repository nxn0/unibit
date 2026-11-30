/* kernel/kfmt.c - libm-free math, printf-style formatting, xorshift RNG.
 * Kept separate from lib.c so nn/ can also be built hosted (tests). */
#include "lib.h"

/* --------------------------------------------------------------------- math */
float k_expf(float x)
{
    /* Cephes-style: exp(x) = 2^n * exp(r), |r| <= ln2/2 */
    if (x > 88.7f)
        x = 88.7f;
    if (x < -87.3f)
        return 0.0f;
    float fn = x * 1.44269504088896341f;
    int n = (int)(fn + (fn >= 0 ? 0.5f : -0.5f));
    float r = x - (float)n * 0.693359375f + (float)n * 2.12194440e-4f;
    float p = 1.9875691500E-4f;
    p = p * r + 1.3981999507E-3f;
    p = p * r + 8.3334519073E-3f;
    p = p * r + 4.1665795894E-2f;
    p = p * r + 1.6666665459E-1f;
    p = p * r + 5.0000001201E-1f;
    float y = p * r * r + r + 1.0f;
    union { uint32_t u; float f; } s = { (uint32_t)(n + 127) << 23 };
    return y * s.f;
}

double k_exp(double x)
{
    if (x > 709.0)
        x = 709.0;
    if (x < -745.0)
        return 0.0;
    double fn = x * 1.4426950408889634;
    long n = (long)(fn + (fn >= 0 ? 0.5 : -0.5));
    double r = x - (double)n * 0.6931471805599453;
    /* Taylor to degree 13 on |r| <= 0.35: error < 1e-16 */
    double term = 1.0, sum = 1.0;
    for (int i = 1; i <= 13; i++) {
        term *= r / i;
        sum += term;
    }
    union { uint64_t u; double d; } s = { (uint64_t)(n + 1023) << 52 };
    return sum * s.d;
}

double k_log(double x)
{
    if (x <= 0.0)
        return -1e300;
    union { double d; uint64_t u; } v = { x };
    int e = (int)((v.u >> 52) & 0x7FF) - 1023;
    v.u = (v.u & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull; /* m in [1,2) */
    double m = v.d;
    if (m > 1.4142135623730951) {
        m *= 0.5;
        e++;
    }
    /* ln(m) = 2 atanh((m-1)/(m+1)) */
    double t = (m - 1.0) / (m + 1.0), t2 = t * t, term = t, sum = 0.0;
    for (int k = 1; k < 40; k += 2) {
        sum += term / k;
        term *= t2;
    }
    return 2.0 * sum + (double)e * 0.6931471805599453;
}

double k_pow(double b, double e) { return k_exp(e * k_log(b)); }

void k_sincos(double x, double *s, double *c)
{
    const double two_pi = 6.283185307179586476925;
    const double pi = 3.141592653589793238463;
    double k = (double)(long)(x / two_pi);
    x -= k * two_pi;
    if (x > pi)
        x -= two_pi;
    if (x < -pi)
        x += two_pi;
    /* Taylor in |x| <= pi with enough terms (error < 1e-15) */
    double x2 = x * x, ts = x, tc = 1.0, ss = x, cc = 1.0;
    for (int i = 1; i < 14; i++) {
        ts *= -x2 / ((2 * i) * (2 * i + 1));
        tc *= -x2 / ((2 * i - 1) * (2 * i));
        ss += ts;
        cc += tc;
    }
    *s = ss;
    *c = cc;
}

float k_strtof(const char *s)
{
    float sign = 1.0f, v = 0.0f, scale = 0.1f;
    while (*s == ' ')
        s++;
    if (*s == '-') {
        sign = -1.0f;
        s++;
    }
    while (*s >= '0' && *s <= '9')
        v = v * 10.0f + (float)(*s++ - '0');
    if (*s == '.') {
        s++;
        while (*s >= '0' && *s <= '9') {
            v += scale * (float)(*s++ - '0');
            scale *= 0.1f;
        }
    }
    return sign * v;
}

long k_atol(const char *s)
{
    long sign = 1, v = 0;
    while (*s == ' ')
        s++;
    if (*s == '-') {
        sign = -1;
        s++;
    }
    while (*s >= '0' && *s <= '9')
        v = v * 10 + (*s++ - '0');
    return sign * v;
}

/* ---------------------------------------------------------------------- rng */
uint64_t k_rand_u64(uint64_t *st)
{
    uint64_t x = *st ? *st : 0x9E3779B97F4A7C15ull;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1Dull;
}

float k_rand_f32(uint64_t *st)
{
    return (float)(k_rand_u64(st) >> 40) * (1.0f / 16777216.0f);
}

/* ------------------------------------------------------------------- printf */
static void fmt_str(k_putc_fn out, void *ctx, const char *s, int width, int left, int *cnt)
{
    int len = (int)strlen(s);
    if (!left)
        for (int i = len; i < width; i++, (*cnt)++)
            out(' ', ctx);
    for (; *s; s++, (*cnt)++)
        out(*s, ctx);
    if (left)
        for (int i = len; i < width; i++, (*cnt)++)
            out(' ', ctx);
}

int k_vformat(k_putc_fn out, void *ctx, const char *fmt, va_list ap)
{
    int cnt = 0;
    char buf[72];
    for (; *fmt; fmt++) {
        if (*fmt != '%') {
            out(*fmt, ctx);
            cnt++;
            continue;
        }
        fmt++;
        int left = 0, zero = 0, width = 0, prec = -1, lng = 0;
        for (;; fmt++) {
            if (*fmt == '-')
                left = 1;
            else if (*fmt == '0')
                zero = 1;
            else
                break;
        }
        if (*fmt == '*') {
            width = va_arg(ap, int);
            fmt++;
        }
        while (*fmt >= '0' && *fmt <= '9')
            width = width * 10 + (*fmt++ - '0');
        if (*fmt == '.') {
            fmt++;
            prec = 0;
            if (*fmt == '*') {
                prec = va_arg(ap, int);
                fmt++;
            }
            while (*fmt >= '0' && *fmt <= '9')
                prec = prec * 10 + (*fmt++ - '0');
        }
        while (*fmt == 'l' || *fmt == 'z') {
            lng++;
            fmt++;
        }
        char c = *fmt;
        if (c == 's') {
            const char *s = va_arg(ap, const char *);
            if (!s)
                s = "(null)";
            if (prec >= 0) {
                int i = 0;
                for (; i < prec && s[i] && i < (int)sizeof(buf) - 1; i++)
                    buf[i] = s[i];
                buf[i] = 0;
                s = buf;
            }
            fmt_str(out, ctx, s, width, left, &cnt);
        } else if (c == 'c') {
            out((char)va_arg(ap, int), ctx);
            cnt++;
        } else if (c == 'd' || c == 'i' || c == 'u' || c == 'x' || c == 'X' || c == 'p') {
            uint64_t v;
            int neg = 0, base = (c == 'x' || c == 'X' || c == 'p') ? 16 : 10;
            if (c == 'p') {
                v = (uint64_t)va_arg(ap, void *);
                lng = 2;
            } else if (c == 'd' || c == 'i') {
                int64_t sv = lng ? va_arg(ap, int64_t) : va_arg(ap, int);
                if (sv < 0) {
                    neg = 1;
                    v = (uint64_t)(-sv);
                } else {
                    v = (uint64_t)sv;
                }
            } else {
                v = lng ? va_arg(ap, uint64_t) : va_arg(ap, unsigned int);
            }
            char tmp[24];
            int n = 0;
            const char *dig = c == 'X' ? "0123456789ABCDEF" : "0123456789abcdef";
            do {
                tmp[n++] = dig[v % base];
                v /= base;
            } while (v);
            int p = 0;
            if (neg)
                buf[p++] = '-';
            int pad = width - n - neg;
            if (zero && !left)
                while (pad-- > 0)
                    buf[p++] = '0';
            while (n)
                buf[p++] = tmp[--n];
            buf[p] = 0;
            fmt_str(out, ctx, buf, width, left, &cnt);
        } else if (c == 'f') {
            double v = va_arg(ap, double);
            if (prec < 0)
                prec = 6;
            if (prec > 9)
                prec = 9;
            int p = 0;
            if (v < 0) {
                buf[p++] = '-';
                v = -v;
            }
            double r = 0.5;
            for (int i = 0; i < prec; i++)
                r /= 10.0;
            v += r;
            if (v > 1e18)
                v = 1e18;
            uint64_t ip = (uint64_t)v;
            double fp = v - (double)ip;
            char tmp[24];
            int n = 0;
            do {
                tmp[n++] = (char)('0' + ip % 10);
                ip /= 10;
            } while (ip);
            while (n)
                buf[p++] = tmp[--n];
            if (prec > 0) {
                buf[p++] = '.';
                for (int i = 0; i < prec; i++) {
                    fp *= 10.0;
                    int d = (int)fp;
                    buf[p++] = (char)('0' + d);
                    fp -= d;
                }
            }
            buf[p] = 0;
            fmt_str(out, ctx, buf, width, left, &cnt);
        } else if (c == '%') {
            out('%', ctx);
            cnt++;
        } else if (c == 0) {
            break;
        }
    }
    return cnt;
}

struct snp_ctx {
    char *buf;
    size_t n, pos;
};

static void snp_putc(char c, void *p)
{
    struct snp_ctx *s = p;
    if (s->pos + 1 < s->n)
        s->buf[s->pos] = c;
    s->pos++;
}

int k_snprintf(char *buf, size_t n, const char *fmt, ...)
{
    struct snp_ctx s = { buf, n, 0 };
    va_list ap;
    va_start(ap, fmt);
    int r = k_vformat(snp_putc, &s, fmt, ap);
    va_end(ap);
    if (n)
        buf[s.pos < n ? s.pos : n - 1] = 0;
    return r;
}
