/* net/crypto.c - SHA-256, HMAC/HKDF, X25519, ChaCha20-Poly1305, AES-128-GCM.
 *
 * Straightforward constant-time-ish portable C (no table lookups indexed by
 * secrets except the AES S-box, which is acceptable for this threat model:
 * nothing else runs on the machine).  Every primitive is checked against
 * known answers in crypto_selftest(). */
#include "crypto.h"
#include "../kernel/lib.h"

static inline uint32_t rol32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
static inline uint32_t ror32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline void put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}
static inline uint32_t be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static inline void put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}
static inline void put_be64(uint8_t *p, uint64_t v)
{
    put_be32(p, (uint32_t)(v >> 32));
    put_be32(p + 4, (uint32_t)v);
}

/* ================================================================ SHA-256 */
static const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

static void sha256_block(sha256_ctx *c, const uint8_t *p)
{
    uint32_t w[64], a, b, cc, d, e, f, g, h;
    for (int i = 0; i < 16; i++)
        w[i] = be32(p + 4 * i);
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ror32(w[i - 15], 7) ^ ror32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ror32(w[i - 2], 17) ^ ror32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = c->h[0], b = c->h[1], cc = c->h[2], d = c->h[3];
    e = c->h[4], f = c->h[5], g = c->h[6], h = c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22);
        uint32_t mj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + mj;
        h = g, g = f, f = e, e = d + t1, d = cc, cc = b, b = a, a = t1 + t2;
    }
    c->h[0] += a, c->h[1] += b, c->h[2] += cc, c->h[3] += d;
    c->h[4] += e, c->h[5] += f, c->h[6] += g, c->h[7] += h;
}

void sha256_init(sha256_ctx *c)
{
    static const uint32_t iv[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    memcpy(c->h, iv, sizeof(iv));
    c->len = 0;
    c->nbuf = 0;
}

void sha256_update(sha256_ctx *c, const void *data, size_t n)
{
    const uint8_t *p = data;
    c->len += n;
    while (n) {
        if (c->nbuf == 0 && n >= 64) {
            sha256_block(c, p);
            p += 64;
            n -= 64;
            continue;
        }
        uint32_t k = 64 - c->nbuf;
        if (k > n)
            k = (uint32_t)n;
        memcpy(c->buf + c->nbuf, p, k);
        c->nbuf += k;
        p += k;
        n -= k;
        if (c->nbuf == 64) {
            sha256_block(c, c->buf);
            c->nbuf = 0;
        }
    }
}

void sha256_final(sha256_ctx *c, uint8_t out[32])
{
    uint64_t bits = c->len * 8;
    uint8_t pad = 0x80;
    sha256_update(c, &pad, 1);
    pad = 0;
    while (c->nbuf != 56)
        sha256_update(c, &pad, 1);
    uint8_t l[8];
    put_be64(l, bits);
    sha256_update(c, l, 8);
    for (int i = 0; i < 8; i++)
        put_be32(out + 4 * i, c->h[i]);
}

void sha256(const void *p, size_t n, uint8_t out[32])
{
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, p, n);
    sha256_final(&c, out);
}

void hmac_sha256(const uint8_t *key, size_t klen, const void *msg, size_t n, uint8_t out[32])
{
    uint8_t k[64], ih[32];
    memset(k, 0, sizeof(k));
    if (klen > 64)
        sha256(key, klen, k);
    else
        memcpy(k, key, klen);
    sha256_ctx c;
    for (int i = 0; i < 64; i++)
        k[i] ^= 0x36;
    sha256_init(&c);
    sha256_update(&c, k, 64);
    sha256_update(&c, msg, n);
    sha256_final(&c, ih);
    for (int i = 0; i < 64; i++)
        k[i] ^= 0x36 ^ 0x5c;
    sha256_init(&c);
    sha256_update(&c, k, 64);
    sha256_update(&c, ih, 32);
    sha256_final(&c, out);
}

void hkdf_extract(const uint8_t *salt, size_t slen, const uint8_t *ikm, size_t ilen, uint8_t prk[32])
{
    static const uint8_t zero[32];
    if (!salt || !slen) {
        salt = zero;
        slen = 32;
    }
    hmac_sha256(salt, slen, ikm, ilen, prk);
}

void hkdf_expand_label(const uint8_t secret[32], const char *label, const uint8_t *ctx,
                       size_t clen, uint8_t *out, size_t len)
{
    uint8_t info[2 + 1 + 6 + 64 + 1 + 64 + 1];
    size_t ll = strlen(label), n = 0;
    info[n++] = (uint8_t)(len >> 8);
    info[n++] = (uint8_t)len;
    info[n++] = (uint8_t)(6 + ll);
    memcpy(info + n, "tls13 ", 6);
    n += 6;
    memcpy(info + n, label, ll);
    n += ll;
    info[n++] = (uint8_t)clen;
    if (clen)
        memcpy(info + n, ctx, clen);
    n += clen;
    /* HKDF-Expand: T(i) = HMAC(PRK, T(i-1) | info | i) */
    uint8_t t[32], buf[32 + sizeof(info) + 1];
    size_t tl = 0, done = 0;
    for (uint8_t i = 1; done < len; i++) {
        memcpy(buf, t, tl);
        memcpy(buf + tl, info, n);
        buf[tl + n] = i;
        hmac_sha256(secret, 32, buf, tl + n + 1, t);
        tl = 32;
        size_t k = len - done < 32 ? len - done : 32;
        memcpy(out + done, t, k);
        done += k;
    }
}

/* ================================================================= X25519 */
/* field elements mod 2^255-19 as 16 signed 16-bit limbs (TweetNaCl layout) */
typedef int64_t gf[16];

static void car25519(gf o)
{
    for (int i = 0; i < 16; i++) {
        o[i] += (int64_t)1 << 16;
        int64_t c = o[i] >> 16;
        o[(i + 1) * (i < 15)] += c - 1 + 37 * (c - 1) * (i == 15);
        o[i] -= c * 65536;
    }
}

static void sel25519(gf p, gf q, int b)
{
    int64_t c = ~((int64_t)b - 1);
    for (int i = 0; i < 16; i++) {
        int64_t t = c & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}

static void pack25519(uint8_t *o, const gf n)
{
    gf m, t;
    for (int i = 0; i < 16; i++)
        t[i] = n[i];
    car25519(t);
    car25519(t);
    car25519(t);
    for (int j = 0; j < 2; j++) {
        m[0] = t[0] - 0xffed;
        for (int i = 1; i < 15; i++) {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        int b = (int)((m[15] >> 16) & 1);
        m[14] &= 0xffff;
        sel25519(t, m, 1 - b);
    }
    for (int i = 0; i < 16; i++) {
        o[2 * i] = (uint8_t)(t[i] & 0xff);
        o[2 * i + 1] = (uint8_t)(t[i] >> 8);
    }
}

static void unpack25519(gf o, const uint8_t *n)
{
    for (int i = 0; i < 16; i++)
        o[i] = n[2 * i] + ((int64_t)n[2 * i + 1] << 8);
    o[15] &= 0x7fff;
}

static void fadd(gf o, const gf a, const gf b)
{
    for (int i = 0; i < 16; i++)
        o[i] = a[i] + b[i];
}
static void fsub(gf o, const gf a, const gf b)
{
    for (int i = 0; i < 16; i++)
        o[i] = a[i] - b[i];
}
static void fmul(gf o, const gf a, const gf b)
{
    int64_t t[31];
    for (int i = 0; i < 31; i++)
        t[i] = 0;
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++)
            t[i + j] += a[i] * b[j];
    for (int i = 0; i < 15; i++)
        t[i] += 38 * t[i + 16];
    for (int i = 0; i < 16; i++)
        o[i] = t[i];
    car25519(o);
    car25519(o);
}
static void finv(gf o, const gf in)
{
    gf c;
    for (int a = 0; a < 16; a++)
        c[a] = in[a];
    for (int a = 253; a >= 0; a--) {
        fmul(c, c, c);
        if (a != 2 && a != 4)
            fmul(c, c, in);
    }
    for (int a = 0; a < 16; a++)
        o[a] = c[a];
}

void x25519(uint8_t out[32], const uint8_t scalar[32], const uint8_t point[32])
{
    static const gf k121665 = { 0xDB41, 1 };
    uint8_t z[32];
    gf x, a, b, c, d, e, f;
    for (int i = 0; i < 31; i++)
        z[i] = scalar[i];
    z[31] = (scalar[31] & 127) | 64;
    z[0] &= 248;
    unpack25519(x, point);
    for (int i = 0; i < 16; i++) {
        b[i] = x[i];
        d[i] = a[i] = c[i] = 0;
    }
    a[0] = d[0] = 1;
    for (int i = 254; i >= 0; --i) {
        int r = (z[i >> 3] >> (i & 7)) & 1;
        sel25519(a, b, r);
        sel25519(c, d, r);
        fadd(e, a, c);
        fsub(a, a, c);
        fadd(c, b, d);
        fsub(b, b, d);
        fmul(d, e, e);
        fmul(f, a, a);
        fmul(a, c, a);
        fmul(c, b, e);
        fadd(e, a, c);
        fsub(a, a, c);
        fmul(b, a, a);
        fsub(c, d, f);
        fmul(a, c, k121665);
        fadd(a, a, d);
        fmul(c, c, a);
        fmul(a, d, f);
        fmul(d, b, x);
        fmul(b, e, e);
        sel25519(a, b, r);
        sel25519(c, d, r);
    }
    finv(c, c);
    fmul(a, a, c);
    pack25519(out, a);
}

void x25519_base(uint8_t out[32], const uint8_t scalar[32])
{
    static const uint8_t base[32] = { 9 };
    x25519(out, scalar, base);
}

/* =============================================================== ChaCha20 */
#define QR(a, b, c, d)                                                                   \
    a += b, d ^= a, d = rol32(d, 16), c += d, b ^= c, b = rol32(b, 12),                \
    a += b, d ^= a, d = rol32(d, 8), c += d, b ^= c, b = rol32(b, 7)

static void chacha20_block(const uint8_t key[32], uint32_t ctr, const uint8_t nonce[12], uint8_t out[64])
{
    uint32_t s[16], x[16];
    s[0] = 0x61707865, s[1] = 0x3320646e, s[2] = 0x79622d32, s[3] = 0x6b206574;
    for (int i = 0; i < 8; i++)
        s[4 + i] = le32(key + 4 * i);
    s[12] = ctr;
    s[13] = le32(nonce), s[14] = le32(nonce + 4), s[15] = le32(nonce + 8);
    for (int i = 0; i < 16; i++)
        x[i] = s[i];
    for (int i = 0; i < 10; i++) {
        QR(x[0], x[4], x[8], x[12]);
        QR(x[1], x[5], x[9], x[13]);
        QR(x[2], x[6], x[10], x[14]);
        QR(x[3], x[7], x[11], x[15]);
        QR(x[0], x[5], x[10], x[15]);
        QR(x[1], x[6], x[11], x[12]);
        QR(x[2], x[7], x[8], x[13]);
        QR(x[3], x[4], x[9], x[14]);
    }
    for (int i = 0; i < 16; i++)
        put_le32(out + 4 * i, x[i] + s[i]);
}

static void chacha20_xor(const uint8_t key[32], uint32_t ctr, const uint8_t nonce[12],
                         const uint8_t *in, uint8_t *out, size_t n)
{
    uint8_t ks[64];
    while (n) {
        chacha20_block(key, ctr++, nonce, ks);
        size_t k = n < 64 ? n : 64;
        for (size_t i = 0; i < k; i++)
            out[i] = in[i] ^ ks[i];
        in += k;
        out += k;
        n -= k;
    }
}

/* =============================================================== Poly1305 */
typedef struct {
    uint32_t r[5], h[5], pad[4];
} poly1305_ctx;

static void poly_init(poly1305_ctx *p, const uint8_t key[32])
{
    p->r[0] = le32(key + 0) & 0x3ffffff;
    p->r[1] = (le32(key + 3) >> 2) & 0x3ffff03;
    p->r[2] = (le32(key + 6) >> 4) & 0x3ffc0ff;
    p->r[3] = (le32(key + 9) >> 6) & 0x3f03fff;
    p->r[4] = (le32(key + 12) >> 8) & 0x00fffff;
    for (int i = 0; i < 5; i++)
        p->h[i] = 0;
    for (int i = 0; i < 4; i++)
        p->pad[i] = le32(key + 16 + 4 * i);
}

static void poly_block(poly1305_ctx *p, const uint8_t m[16], uint32_t hibit)
{
    const uint32_t r0 = p->r[0], r1 = p->r[1], r2 = p->r[2], r3 = p->r[3], r4 = p->r[4];
    const uint32_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;
    uint32_t h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4];
    h0 += le32(m + 0) & 0x3ffffff;
    h1 += (le32(m + 3) >> 2) & 0x3ffffff;
    h2 += (le32(m + 6) >> 4) & 0x3ffffff;
    h3 += (le32(m + 9) >> 6) & 0x3ffffff;
    h4 += (le32(m + 12) >> 8) | hibit;
    uint64_t d0 = (uint64_t)h0 * r0 + (uint64_t)h1 * s4 + (uint64_t)h2 * s3 + (uint64_t)h3 * s2 + (uint64_t)h4 * s1;
    uint64_t d1 = (uint64_t)h0 * r1 + (uint64_t)h1 * r0 + (uint64_t)h2 * s4 + (uint64_t)h3 * s3 + (uint64_t)h4 * s2;
    uint64_t d2 = (uint64_t)h0 * r2 + (uint64_t)h1 * r1 + (uint64_t)h2 * r0 + (uint64_t)h3 * s4 + (uint64_t)h4 * s3;
    uint64_t d3 = (uint64_t)h0 * r3 + (uint64_t)h1 * r2 + (uint64_t)h2 * r1 + (uint64_t)h3 * r0 + (uint64_t)h4 * s4;
    uint64_t d4 = (uint64_t)h0 * r4 + (uint64_t)h1 * r3 + (uint64_t)h2 * r2 + (uint64_t)h3 * r1 + (uint64_t)h4 * r0;
    uint32_t c;
    c = (uint32_t)(d0 >> 26), h0 = (uint32_t)d0 & 0x3ffffff;
    d1 += c, c = (uint32_t)(d1 >> 26), h1 = (uint32_t)d1 & 0x3ffffff;
    d2 += c, c = (uint32_t)(d2 >> 26), h2 = (uint32_t)d2 & 0x3ffffff;
    d3 += c, c = (uint32_t)(d3 >> 26), h3 = (uint32_t)d3 & 0x3ffffff;
    d4 += c, c = (uint32_t)(d4 >> 26), h4 = (uint32_t)d4 & 0x3ffffff;
    h0 += c * 5, c = h0 >> 26, h0 &= 0x3ffffff;
    h1 += c;
    p->h[0] = h0, p->h[1] = h1, p->h[2] = h2, p->h[3] = h3, p->h[4] = h4;
}

/* absorb data zero-padded to a 16-byte boundary (the RFC 8439 AEAD layout) */
static void poly_padded(poly1305_ctx *p, const uint8_t *m, size_t n)
{
    while (n >= 16) {
        poly_block(p, m, 1u << 24);
        m += 16;
        n -= 16;
    }
    if (n) {
        uint8_t b[16] = { 0 };
        memcpy(b, m, n);
        poly_block(p, b, 1u << 24);
    }
}

static void poly_finish(poly1305_ctx *p, uint8_t mac[16])
{
    uint32_t h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4], c;
    c = h1 >> 26, h1 &= 0x3ffffff;
    h2 += c, c = h2 >> 26, h2 &= 0x3ffffff;
    h3 += c, c = h3 >> 26, h3 &= 0x3ffffff;
    h4 += c, c = h4 >> 26, h4 &= 0x3ffffff;
    h0 += c * 5, c = h0 >> 26, h0 &= 0x3ffffff;
    h1 += c;
    uint32_t g0 = h0 + 5, g1, g2, g3, g4;
    c = g0 >> 26, g0 &= 0x3ffffff;
    g1 = h1 + c, c = g1 >> 26, g1 &= 0x3ffffff;
    g2 = h2 + c, c = g2 >> 26, g2 &= 0x3ffffff;
    g3 = h3 + c, c = g3 >> 26, g3 &= 0x3ffffff;
    g4 = h4 + c - (1u << 26);
    uint32_t mask = (g4 >> 31) - 1;     /* all ones if h >= p */
    h0 = (h0 & ~mask) | (g0 & mask);
    h1 = (h1 & ~mask) | (g1 & mask);
    h2 = (h2 & ~mask) | (g2 & mask);
    h3 = (h3 & ~mask) | (g3 & mask);
    h4 = (h4 & ~mask) | (g4 & mask);
    h0 = h0 | (h1 << 26);
    h1 = (h1 >> 6) | (h2 << 20);
    h2 = (h2 >> 12) | (h3 << 14);
    h3 = (h3 >> 18) | (h4 << 8);
    uint64_t f;
    f = (uint64_t)h0 + p->pad[0], h0 = (uint32_t)f;
    f = (uint64_t)h1 + p->pad[1] + (f >> 32), h1 = (uint32_t)f;
    f = (uint64_t)h2 + p->pad[2] + (f >> 32), h2 = (uint32_t)f;
    f = (uint64_t)h3 + p->pad[3] + (f >> 32), h3 = (uint32_t)f;
    put_le32(mac, h0);
    put_le32(mac + 4, h1);
    put_le32(mac + 8, h2);
    put_le32(mac + 12, h3);
}

static void chachapoly_tag(const uint8_t key[32], const uint8_t nonce[12], const uint8_t *aad,
                           size_t alen, const uint8_t *ct, size_t n, uint8_t tag[16])
{
    uint8_t blk[64], lens[16];
    poly1305_ctx p;
    chacha20_block(key, 0, nonce, blk);
    poly_init(&p, blk);
    poly_padded(&p, aad, alen);
    poly_padded(&p, ct, n);
    for (int i = 0; i < 8; i++) {
        lens[i] = (uint8_t)((uint64_t)alen >> (8 * i));
        lens[8 + i] = (uint8_t)((uint64_t)n >> (8 * i));
    }
    poly_block(&p, lens, 1u << 24);
    poly_finish(&p, tag);
}

/* ================================================================ AES-128 */
static const uint8_t SBOX[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
};

static uint32_t sub_word(uint32_t w)
{
    return ((uint32_t)SBOX[w >> 24] << 24) | ((uint32_t)SBOX[(w >> 16) & 255] << 16) |
           ((uint32_t)SBOX[(w >> 8) & 255] << 8) | SBOX[w & 255];
}

static void aes128_expand(uint32_t rk[44], const uint8_t key[16])
{
    static const uint8_t rcon[10] = { 1, 2, 4, 8, 16, 32, 64, 128, 0x1b, 0x36 };
    for (int i = 0; i < 4; i++)
        rk[i] = be32(key + 4 * i);
    for (int i = 4; i < 44; i++) {
        uint32_t t = rk[i - 1];
        if (i % 4 == 0)
            t = sub_word((t << 8) | (t >> 24)) ^ ((uint32_t)rcon[i / 4 - 1] << 24);
        rk[i] = rk[i - 4] ^ t;
    }
}

static inline uint8_t xtime(uint8_t x) { return (uint8_t)((x << 1) ^ ((x >> 7) * 0x1b)); }

static void aes128_encrypt(const uint32_t rk[44], const uint8_t in[16], uint8_t out[16])
{
    uint8_t s[16], t[16];
    for (int i = 0; i < 4; i++)
        put_be32(s + 4 * i, be32(in + 4 * i) ^ rk[i]);
    for (int r = 1; r <= 10; r++) {
        /* SubBytes + ShiftRows (state is column-major: s[4*col + row]) */
        for (int c = 0; c < 4; c++)
            for (int row = 0; row < 4; row++)
                t[4 * c + row] = SBOX[s[4 * ((c + row) & 3) + row]];
        if (r != 10) {   /* MixColumns */
            for (int c = 0; c < 4; c++) {
                uint8_t a0 = t[4 * c], a1 = t[4 * c + 1], a2 = t[4 * c + 2], a3 = t[4 * c + 3];
                uint8_t x = a0 ^ a1 ^ a2 ^ a3;
                t[4 * c + 0] = a0 ^ x ^ xtime(a0 ^ a1);
                t[4 * c + 1] = a1 ^ x ^ xtime(a1 ^ a2);
                t[4 * c + 2] = a2 ^ x ^ xtime(a2 ^ a3);
                t[4 * c + 3] = a3 ^ x ^ xtime(a3 ^ a0);
            }
        }
        for (int i = 0; i < 4; i++)
            put_be32(s + 4 * i, be32(t + 4 * i) ^ rk[4 * r + i]);
    }
    memcpy(out, s, 16);
}

/* ================================================================== GHASH */
static void gf128_mul(uint8_t x[16], const uint8_t h[16])
{
    uint64_t zh = 0, zl = 0, vh = 0, vl = 0;
    for (int i = 0; i < 8; i++) {
        vh = (vh << 8) | h[i];
        vl = (vl << 8) | h[8 + i];
    }
    for (int i = 0; i < 128; i++) {
        uint64_t bit = (x[i >> 3] >> (7 - (i & 7))) & 1;
        uint64_t m = 0 - bit;
        zh ^= vh & m;
        zl ^= vl & m;
        uint64_t lsb = vl & 1;
        vl = (vl >> 1) | (vh << 63);
        vh = (vh >> 1) ^ ((0 - lsb) & 0xe100000000000000ull);
    }
    put_be64(x, zh);
    put_be64(x + 8, zl);
}

static void ghash_padded(uint8_t y[16], const uint8_t h[16], const uint8_t *p, size_t n)
{
    while (n) {
        size_t k = n < 16 ? n : 16;
        for (size_t i = 0; i < k; i++)
            y[i] ^= p[i];
        gf128_mul(y, h);
        p += k;
        n -= k;
    }
}

static void gcm_ctr(const aead_ctx *a, const uint8_t nonce[12], const uint8_t *in, uint8_t *out, size_t n)
{
    uint8_t cb[16], ks[16];
    memcpy(cb, nonce, 12);
    uint32_t ctr = 2;
    while (n) {
        put_be32(cb + 12, ctr++);
        aes128_encrypt(a->rk, cb, ks);
        size_t k = n < 16 ? n : 16;
        for (size_t i = 0; i < k; i++)
            out[i] = in[i] ^ ks[i];
        in += k;
        out += k;
        n -= k;
    }
}

static void gcm_tag(const aead_ctx *a, const uint8_t nonce[12], const uint8_t *aad, size_t alen,
                    const uint8_t *ct, size_t n, uint8_t tag[16])
{
    uint8_t y[16] = { 0 }, lens[16], j0[16];
    ghash_padded(y, a->h, aad, alen);
    ghash_padded(y, a->h, ct, n);
    put_be64(lens, (uint64_t)alen * 8);
    put_be64(lens + 8, (uint64_t)n * 8);
    ghash_padded(y, a->h, lens, 16);
    memcpy(j0, nonce, 12);
    put_be32(j0 + 12, 1);
    aes128_encrypt(a->rk, j0, j0);
    for (int i = 0; i < 16; i++)
        tag[i] = y[i] ^ j0[i];
}

/* =================================================================== AEAD */
int aead_init(aead_ctx *a, aead_alg_t alg, const uint8_t *key)
{
    memset(a, 0, sizeof(*a));
    a->alg = alg;
    if (alg == AEAD_CHACHA20_POLY1305) {
        memcpy(a->key, key, 32);
        return 0;
    }
    if (alg == AEAD_AES128_GCM) {
        memcpy(a->key, key, 16);
        aes128_expand(a->rk, key);
        uint8_t z[16] = { 0 };
        aes128_encrypt(a->rk, z, a->h);
        return 0;
    }
    return -1;
}

void aead_seal(const aead_ctx *a, const uint8_t nonce[12], const uint8_t *aad, size_t alen,
               const uint8_t *in, size_t n, uint8_t *out)
{
    if (a->alg == AEAD_CHACHA20_POLY1305) {
        chacha20_xor(a->key, 1, nonce, in, out, n);
        chachapoly_tag(a->key, nonce, aad, alen, out, n, out + n);
    } else {
        gcm_ctr(a, nonce, in, out, n);
        gcm_tag(a, nonce, aad, alen, out, n, out + n);
    }
}

int aead_open(const aead_ctx *a, const uint8_t nonce[12], const uint8_t *aad, size_t alen,
              const uint8_t *in, size_t n, uint8_t *out)
{
    uint8_t tag[16], diff = 0;
    if (a->alg == AEAD_CHACHA20_POLY1305)
        chachapoly_tag(a->key, nonce, aad, alen, in, n, tag);
    else
        gcm_tag(a, nonce, aad, alen, in, n, tag);
    for (int i = 0; i < 16; i++)
        diff |= tag[i] ^ in[n + i];
    if (diff)
        return -1;
    if (a->alg == AEAD_CHACHA20_POLY1305)
        chacha20_xor(a->key, 1, nonce, in, out, n);
    else
        gcm_ctr(a, nonce, in, out, n);
    return 0;
}

/* =============================================================== selftest */
static int unhex(uint8_t *out, const char *h)
{
    int n = 0;
    while (h[0] && h[1]) {
        int v = 0;
        for (int k = 0; k < 2; k++) {
            char c = h[k];
            v = v * 16 + (c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
        }
        out[n++] = (uint8_t)v;
        h += 2;
    }
    return n;
}

static int check(const uint8_t *got, const char *want_hex)
{
    uint8_t w[64];
    int n = unhex(w, want_hex);
    return memcmp(got, w, (size_t)n) != 0;
}

int crypto_selftest(void)
{
    int fails = 0;
    uint8_t out[64], buf[256], k[32], msg[200];
    for (int i = 0; i < 200; i++)
        msg[i] = (uint8_t)(i * 7 + 3);
    for (int i = 0; i < 32; i++)
        k[i] = (uint8_t)(0x80 + i);

    sha256("abc", 3, out);
    fails += check(out, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    sha256(msg, 200, out);
    fails += check(out, "2c7e18c942ef065b526a2d4e5546283749cd3ddfb51d8fc71f42717363685f46");
    hmac_sha256((const uint8_t *)"Jefe", 4, "what do ya want for nothing?", 28, out);
    fails += check(out, "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    hkdf_expand_label(k, "key", msg, 32, out, 40);
    fails += check(out, "f2ab7cb3b904ab7b561036264e6540f419b671c6054d222684be6c14889a0f4d");

    /* RFC 7748 section 6.1 */
    uint8_t a[32], b[32], pa[32], s1[32], s2[32];
    unhex(a, "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
    unhex(b, "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
    x25519_base(pa, a);
    fails += check(pa, "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a");
    unhex(s2, "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f");
    x25519(s1, a, s2);
    fails += check(s1, "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742");

    /* AEADs: 150-byte message, 13-byte AAD; compare ciphertext tail + tag,
     * then make sure open() round-trips and rejects a flipped bit */
    static const uint8_t nonce[12] = { 7, 0, 0, 0, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47 };
    aead_ctx ac;
    for (int alg = 1; alg <= 2; alg++) {
        aead_init(&ac, (aead_alg_t)alg, k);
        aead_seal(&ac, nonce, msg + 150, 13, msg, 150, buf);
        fails += check(buf + 134, alg == 1 ? "6077e4aeef8f869d95cf3373154e14ceca16e67568723f50381bbb400bc08a19" : "33306c8917381f6e813ff342ab23e79f043ce281a8a4c9dc2be548da32edf4f6");
        uint8_t dec[150];
        fails += aead_open(&ac, nonce, msg + 150, 13, buf, 150, dec) != 0;
        fails += memcmp(dec, msg, 150) != 0;
        buf[5] ^= 1;
        fails += aead_open(&ac, nonce, msg + 150, 13, buf, 150, dec) == 0;
    }
    return fails;
}
