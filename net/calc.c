/* net/calc.c - recursive-descent evaluator: + - * / % ^, parentheses,
 * unary minus, "times"/"plus"/"minus"/"divided by"/"x", sqrt */
#include "calc.h"
#include "../kernel/lib.h"

typedef struct {
    const char *p;
    int err;
    int depth;
} cp_t;

static void ws(cp_t *c)
{
    while (*c->p == ' ' || *c->p == '\t' || *c->p == '=' || *c->p == '?')
        c->p++;
}

static int word(cp_t *c, const char *w)
{
    ws(c);
    size_t n = strlen(w);
    for (size_t i = 0; i < n; i++) {
        char a = c->p[i];
        if (a >= 'A' && a <= 'Z')
            a = (char)(a + 32);
        if (a != w[i])
            return 0;
    }
    char nx = c->p[n];
    if ((nx >= 'a' && nx <= 'z') || (nx >= 'A' && nx <= 'Z'))
        return 0;
    c->p += n;
    return 1;
}

static double expr(cp_t *c);

static double primary(cp_t *c)
{
    if (++c->depth > 64) {          /* "((((((..." or "------...": bounded recursion */
        c->err = 1;
        return 0;
    }
    ws(c);
    if (*c->p == '(') {
        c->p++;
        double v = expr(c);
        ws(c);
        if (*c->p != ')')
            c->err = 1;
        else
            c->p++;
        return v;
    }
    if (*c->p == '-') {
        c->p++;
        return -primary(c);
    }
    if (*c->p == '+') {
        c->p++;
        return primary(c);
    }
    if (word(c, "sqrt") || word(c, "square root of")) {
        double v = primary(c);
        if (v < 0)
            c->err = 1;
        return v >= 0 ? k_sqrt(v) : 0;
    }
    const char *s = c->p;
    double v = 0, scale = 0;
    int digits = 0;
    for (;; c->p++) {
        char ch = *c->p;
        if (ch >= '0' && ch <= '9') {
            if (scale > 0) {
                v += (ch - '0') * scale;
                scale /= 10;
            } else {
                v = v * 10 + (ch - '0');
            }
            digits++;
        } else if (ch == '.' && scale == 0) {
            scale = 0.1;
        } else if (ch == ',' && digits && c->p[1] >= '0' && c->p[1] <= '9') {
            /* thousands separator */
        } else {
            break;
        }
    }
    if (!digits || c->p == s)
        c->err = 1;
    return v;
}

static double power(cp_t *c)
{
    double b = primary(c);
    ws(c);
    if (*c->p == '^' || (c->p[0] == '*' && c->p[1] == '*')) {
        c->p += *c->p == '^' ? 1 : 2;
        double e = power(c);
        return k_pow(b, e);
    }
    if (word(c, "squared"))
        return b * b;
    if (word(c, "cubed"))
        return b * b * b;
    return b;
}

static double term(cp_t *c)
{
    double v = power(c);
    for (;;) {
        ws(c);
        if (*c->p == '*' && c->p[1] != '*') {
            c->p++;
            v *= power(c);
        } else if (*c->p == 'x' || *c->p == 'X') {
            c->p++;
            v *= power(c);
        } else if (word(c, "times") || word(c, "multiplied by")) {
            v *= power(c);
        } else if (*c->p == '/' || word(c, "divided by") || word(c, "over")) {
            if (*c->p == '/')
                c->p++;
            double d = power(c);
            if (d == 0)
                c->err = 1;
            else
                v /= d;
        } else if (*c->p == '%' || word(c, "mod")) {
            if (*c->p == '%') {
                c->p++;
                if (word(c, "of")) {            /* "12.5% of 80" */
                    v = v / 100.0 * power(c);
                    continue;
                }
            }
            double d = power(c);
            if (d == 0) {
                c->err = 1;
            } else {
                double q = v / d;
                if (q > 9e18 || q < -9e18) {
                    c->err = 1;
                } else {
                    long long qi = (long long)q;
                    v -= (double)qi * d;
                }
            }
        } else {
            return v;
        }
    }
}

static double expr(cp_t *c)
{
    double v = term(c);
    for (;;) {
        ws(c);
        if (*c->p == '+' || word(c, "plus")) {
            if (*c->p == '+')
                c->p++;
            v += term(c);
        } else if (*c->p == '-' || word(c, "minus")) {
            if (*c->p == '-')
                c->p++;
            v -= term(c);
        } else {
            return v;
        }
    }
}

int calc_eval(const char *s, double *out)
{
    cp_t c = { s, 0, 0 };
    /* optional lead-in: "what is", "calculate", "compute" */
    (void)(word(&c, "what is") || word(&c, "whats") || word(&c, "calculate") || word(&c, "compute"));
    int ops = 0;
    for (const char *p = c.p; *p; p++)
        if (*p == '+' || *p == '-' || *p == '*' || *p == '/' || *p == '^' || *p == 'x' ||
            *p == '%' || *p == 't' || *p == 'p' || *p == 'm' || *p == 'd' || *p == 's')
            ops = 1;
    double v = expr(&c);
    ws(&c);
    if (c.err || *c.p || !ops || v != v || v > 1e300 || v < -1e300)
        return 0;
    *out = v;
    return 1;
}
