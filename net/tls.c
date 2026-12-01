/* net/tls.c - minimal TLS 1.3 client, see tls.h for scope and caveats */
#include "tls.h"
#include "../kernel/lib.h"

#define CT_CCS 20
#define CT_ALERT 21
#define CT_HANDSHAKE 22
#define CT_APPDATA 23

#define HS_CLIENT_HELLO 1
#define HS_SERVER_HELLO 2
#define HS_NEW_SESSION_TICKET 4
#define HS_ENCRYPTED_EXTENSIONS 8
#define HS_CERTIFICATE 11
#define HS_CERTIFICATE_REQUEST 13
#define HS_CERTIFICATE_VERIFY 15
#define HS_FINISHED 20
#define HS_KEY_UPDATE 24

#define SUITE_AES128GCM 0x1301
#define SUITE_CHACHA 0x1303

/* handshake reassembly (one TLS handshake runs at a time) */
static uint8_t g_hs[48 * 1024];
static size_t g_hs_len;
static int g_rd_encrypted;

static void put16(uint8_t *p, unsigned v)
{
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)v;
}
static void put24(uint8_t *p, unsigned v)
{
    p[0] = (uint8_t)(v >> 16);
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)v;
}
static unsigned get16(const uint8_t *p) { return ((unsigned)p[0] << 8) | p[1]; }
static unsigned get24(const uint8_t *p) { return ((unsigned)p[0] << 16) | ((unsigned)p[1] << 8) | p[2]; }

static int fail(tls_conn_t *t, int code, const char *msg)
{
    k_snprintf(t->err, sizeof(t->err), "%s", msg);
    return code;
}

const char *tls_suite_name(uint16_t s)
{
    return s == SUITE_CHACHA ? "TLS_CHACHA20_POLY1305_SHA256"
         : s == SUITE_AES128GCM ? "TLS_AES_128_GCM_SHA256" : "?";
}

static int read_exact(tls_conn_t *t, uint8_t *p, size_t n, uint64_t deadline)
{
    while (n) {
        uint64_t now = netp_ms();
        if (now >= deadline)
            return NET_ERR_TIMEOUT;
        int r = netp_recv(t->tcp, p, n, (int)(deadline - now));
        if (r < 0)
            return r;
        if (r == 0)
            return NET_ERR_RESET;    /* EOF in the middle of a record */
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static void set_keys(aead_ctx *a, uint8_t iv[12], uint16_t suite, const uint8_t secret[32])
{
    uint8_t key[32];
    size_t kl = suite == SUITE_CHACHA ? 32 : 16;
    hkdf_expand_label(secret, "key", 0, 0, key, kl);
    hkdf_expand_label(secret, "iv", 0, 0, iv, 12);
    aead_init(a, suite == SUITE_CHACHA ? AEAD_CHACHA20_POLY1305 : AEAD_AES128_GCM, key);
}

static void make_nonce(uint8_t out[12], const uint8_t iv[12], uint64_t seq)
{
    memcpy(out, iv, 12);
    for (int i = 0; i < 8; i++)
        out[11 - i] ^= (uint8_t)(seq >> (8 * i));
}

/* read one record; decrypts if read keys are active.  Returns the inner
 * content type, payload in t->rec + 5, length in *len. */
static int read_record(tls_conn_t *t, size_t *len, uint64_t deadline)
{
    int r = read_exact(t, t->rec, 5, deadline);
    if (r)
        return r;
    int type = t->rec[0];
    size_t n = get16(t->rec + 3);
    if (n > TLS_MAX_RECORD)
        return fail(t, NET_ERR_PROTO, "oversized record");
    if ((r = read_exact(t, t->rec + 5, n, deadline)))
        return r;
    if (!g_rd_encrypted || type == CT_CCS) {
        *len = n;
        return type;
    }
    if (type != CT_APPDATA)
        return type == CT_ALERT ? (*len = n, type) : fail(t, NET_ERR_PROTO, "unencrypted record");
    if (n < 17)
        return fail(t, NET_ERR_PROTO, "short encrypted record");
    uint8_t nonce[12];
    make_nonce(nonce, t->rd_iv, t->rd_seq++);
    if (aead_open(&t->rd, nonce, t->rec, 5, t->rec + 5, n - 16, t->rec + 5))
        return fail(t, NET_ERR_PROTO, "record authentication failed");
    n -= 16;
    while (n && t->rec[5 + n - 1] == 0)   /* strip padding */
        n--;
    if (!n)
        return fail(t, NET_ERR_PROTO, "empty inner plaintext");
    n--;
    *len = n;
    return t->rec[5 + n];
}

static int write_record(tls_conn_t *t, int inner_type, const uint8_t *p, size_t n, int encrypt)
{
    uint8_t *rec = t->wrec;
    if (!encrypt) {
        rec[0] = (uint8_t)inner_type;
        put16(rec + 1, 0x0303);
        put16(rec + 3, (unsigned)n);
        memmove(rec + 5, p, n);
        return netp_send(t->tcp, rec, n + 5);
    }
    rec[0] = CT_APPDATA;
    put16(rec + 1, 0x0303);
    put16(rec + 3, (unsigned)(n + 1 + 16));
    memmove(rec + 5, p, n);
    rec[5 + n] = (uint8_t)inner_type;
    uint8_t nonce[12];
    make_nonce(nonce, t->wr_iv, t->wr_seq++);
    aead_seal(&t->wr, nonce, rec, 5, rec + 5, n + 1, rec + 5);
    return netp_send(t->tcp, rec, n + 1 + 16 + 5);
}

static void alert_text(tls_conn_t *t, const uint8_t *p, size_t n)
{
    k_snprintf(t->err, sizeof(t->err), "server alert %d", n >= 2 ? p[1] : -1);
}

/* next complete handshake message (header included) into *msg / *mlen */
static int next_hs(tls_conn_t *t, uint8_t **msg, size_t *mlen, uint64_t deadline)
{
    for (;;) {
        if (g_hs_len >= 4) {
            size_t need = 4 + get24(g_hs + 1);
            if (need > sizeof(g_hs))
                return fail(t, NET_ERR_PROTO, "handshake message too large");
            if (g_hs_len >= need) {
                *msg = g_hs;
                *mlen = need;
                return 0;
            }
        }
        size_t n;
        int type = read_record(t, &n, deadline);
        if (type < 0)
            return type;
        if (type == CT_CCS)
            continue;
        if (type == CT_ALERT) {
            alert_text(t, t->rec + 5, n);
            return NET_ERR_PROTO;
        }
        if (type != CT_HANDSHAKE)
            return fail(t, NET_ERR_PROTO, "unexpected record during handshake");
        if (g_hs_len + n > sizeof(g_hs))
            return fail(t, NET_ERR_PROTO, "handshake buffer overflow");
        memcpy(g_hs + g_hs_len, t->rec + 5, n);
        g_hs_len += n;
    }
}

static void consume_hs(size_t n)
{
    memmove(g_hs, g_hs + n, g_hs_len - n);
    g_hs_len -= n;
}

static void th_hash(const sha256_ctx *th, uint8_t out[32])
{
    sha256_ctx c = *th;
    sha256_final(&c, out);
}

static size_t build_client_hello(uint8_t *b, const char *host, const uint8_t pub[32])
{
    size_t n = 0, hl = strlen(host);
    if (hl > 253)
        hl = 253;
    b[n++] = HS_CLIENT_HELLO;
    n += 3;                     /* length, patched below */
    put16(b + n, 0x0303);
    n += 2;
    netp_random(b + n, 32);     /* random */
    n += 32;
    b[n++] = 32;                /* legacy_session_id (middlebox compatibility) */
    netp_random(b + n, 32);
    n += 32;
    put16(b + n, 4);
    put16(b + n + 2, SUITE_CHACHA);
    put16(b + n + 4, SUITE_AES128GCM);
    n += 6;
    b[n++] = 1;                 /* compression: null */
    b[n++] = 0;
    size_t ext = n;
    n += 2;
    /* server_name */
    put16(b + n, 0x0000);
    put16(b + n + 2, (unsigned)(hl + 5));
    put16(b + n + 4, (unsigned)(hl + 3));
    b[n + 6] = 0;
    put16(b + n + 7, (unsigned)hl);
    memcpy(b + n + 9, host, hl);
    n += 9 + hl;
    /* supported_groups: x25519 */
    static const uint8_t groups[] = { 0x00, 0x0a, 0x00, 0x04, 0x00, 0x02, 0x00, 0x1d };
    memcpy(b + n, groups, sizeof(groups));
    n += sizeof(groups);
    /* signature_algorithms (accepted, not verified - see tls.h) */
    static const uint8_t sigs[] = { 0x00, 0x0d, 0x00, 0x14, 0x00, 0x12, 0x04, 0x03, 0x08, 0x04,
                                    0x04, 0x01, 0x05, 0x03, 0x08, 0x05, 0x05, 0x01, 0x08, 0x06,
                                    0x06, 0x01, 0x08, 0x07 };
    memcpy(b + n, sigs, sizeof(sigs));
    n += sizeof(sigs);
    /* ALPN http/1.1 */
    static const uint8_t alpn[] = { 0x00, 0x10, 0x00, 0x0b, 0x00, 0x09, 0x08,
                                    'h', 't', 't', 'p', '/', '1', '.', '1' };
    memcpy(b + n, alpn, sizeof(alpn));
    n += sizeof(alpn);
    /* supported_versions: TLS 1.3 */
    static const uint8_t vers[] = { 0x00, 0x2b, 0x00, 0x03, 0x02, 0x03, 0x04 };
    memcpy(b + n, vers, sizeof(vers));
    n += sizeof(vers);
    /* key_share: x25519 */
    put16(b + n, 0x0033);
    put16(b + n + 2, 38);
    put16(b + n + 4, 36);
    put16(b + n + 6, 0x001d);
    put16(b + n + 8, 32);
    memcpy(b + n + 10, pub, 32);
    n += 42;
    put16(b + ext, (unsigned)(n - ext - 2));
    put24(b + 1, (unsigned)(n - 4));
    return n;
}

static const uint8_t HRR_RANDOM[32] = {
    0xcf, 0x21, 0xad, 0x74, 0xe5, 0x9a, 0x61, 0x11, 0xbe, 0x1d, 0x8c, 0x02, 0x1e, 0x65, 0xb8, 0x91,
    0xc2, 0xa2, 0x11, 0x16, 0x7a, 0xbb, 0x8c, 0x5e, 0x07, 0x9e, 0x09, 0xe2, 0xc8, 0xa8, 0x33, 0x9c,
};

/* returns 0 and fills suite + server public key */
static int parse_server_hello(tls_conn_t *t, const uint8_t *m, size_t n, uint8_t spub[32])
{
    const uint8_t *p = m + 4, *end = m + n;
    if (n < 4 + 2 + 32 + 1)
        return fail(t, NET_ERR_PROTO, "short ServerHello");
    if (!memcmp(p + 2, HRR_RANDOM, 32))
        return fail(t, NET_ERR_PROTO, "HelloRetryRequest (server rejects X25519)");
    p += 2 + 32;
    p += 1 + p[0];                       /* session id echo */
    if (p + 3 > end)
        return fail(t, NET_ERR_PROTO, "bad ServerHello");
    t->suite = (uint16_t)get16(p);
    p += 3;                              /* suite + compression */
    if (t->suite != SUITE_CHACHA && t->suite != SUITE_AES128GCM)
        return fail(t, NET_ERR_PROTO, "server picked an unsupported cipher suite");
    if (p + 2 > end)
        return fail(t, NET_ERR_PROTO, "ServerHello without extensions (TLS 1.2 server?)");
    const uint8_t *e = p + 2, *eend = p + 2 + get16(p);
    if (eend > end)
        return fail(t, NET_ERR_PROTO, "bad ServerHello extensions");
    int ver = 0, ks = 0;
    while (e + 4 <= eend) {
        unsigned type = get16(e), len = get16(e + 2);
        const uint8_t *d = e + 4;
        if (d + len > eend)
            break;
        if (type == 0x002b && len == 2)
            ver = get16(d) == 0x0304;
        if (type == 0x0033 && len == 36 && get16(d) == 0x001d && get16(d + 2) == 32) {
            memcpy(spub, d + 4, 32);
            ks = 1;
        }
        e = d + len;
    }
    if (!ver)
        return fail(t, NET_ERR_PROTO, "server does not speak TLS 1.3");
    if (!ks)
        return fail(t, NET_ERR_PROTO, "no X25519 key share");
    return 0;
}

int tls_connect(tls_conn_t *t, net_conn *tcp, const char *host, int timeout_ms)
{
    uint8_t priv[32], pub[32], spub[32], shared[32], hash[32];
    uint8_t secret[32], derived[32], c_hs[32], s_hs[32], fin_key[32], verify[32];
    static const uint8_t zero[32];
    uint64_t deadline = netp_ms() + (uint64_t)timeout_ms;
    int r;

    memset(t, 0, offsetof(tls_conn_t, pt));
    t->pt_off = t->pt_len = 0;
    t->err[0] = 0;
    t->tcp = tcp;
    g_hs_len = 0;
    g_rd_encrypted = 0;

    netp_random(priv, 32);
    x25519_base(pub, priv);

    sha256_ctx th;
    sha256_init(&th);
    uint8_t *ch = t->pt;   /* scratch */
    size_t chn = build_client_hello(ch, host, pub);
    sha256_update(&th, ch, chn);
    if ((r = write_record(t, CT_HANDSHAKE, ch, chn, 0)) < 0)
        return r;

    /* ServerHello */
    uint8_t *m;
    size_t mn;
    if ((r = next_hs(t, &m, &mn, deadline)))
        return r;
    if (m[0] != HS_SERVER_HELLO)
        return fail(t, NET_ERR_PROTO, "expected ServerHello");
    if ((r = parse_server_hello(t, m, mn, spub)))
        return r;
    sha256_update(&th, m, mn);
    consume_hs(mn);
    if (g_hs_len)
        return fail(t, NET_ERR_PROTO, "data after ServerHello in the same record");

    /* handshake key schedule */
    x25519(shared, priv, spub);
    uint8_t acc = 0;
    for (int i = 0; i < 32; i++)
        acc |= shared[i];
    if (!acc)
        return fail(t, NET_ERR_PROTO, "degenerate X25519 share");
    uint8_t empty_hash[32];
    sha256("", 0, empty_hash);
    hkdf_extract(0, 0, zero, 32, secret);                        /* early secret */
    hkdf_expand_label(secret, "derived", empty_hash, 32, derived, 32);
    hkdf_extract(derived, 32, shared, 32, secret);               /* handshake secret */
    th_hash(&th, hash);
    hkdf_expand_label(secret, "c hs traffic", hash, 32, c_hs, 32);
    hkdf_expand_label(secret, "s hs traffic", hash, 32, s_hs, 32);
    hkdf_expand_label(secret, "derived", empty_hash, 32, derived, 32);
    hkdf_extract(derived, 32, zero, 32, secret);                 /* master secret */
    set_keys(&t->rd, t->rd_iv, t->suite, s_hs);
    g_rd_encrypted = 1;

    /* EncryptedExtensions .. Finished */
    int cert_req = 0, got_cert = 0;
    uint8_t req_ctx[256];
    size_t req_ctx_len = 0;
    for (;;) {
        if ((r = next_hs(t, &m, &mn, deadline)))
            return r;
        int type = m[0];
        if (type == HS_FINISHED) {
            th_hash(&th, hash);
            hkdf_expand_label(s_hs, "finished", 0, 0, fin_key, 32);
            hmac_sha256(fin_key, 32, hash, 32, verify);
            if (mn != 4 + 32 || memcmp(verify, m + 4, 32))
                return fail(t, NET_ERR_PROTO, "server Finished does not verify");
            sha256_update(&th, m, mn);
            consume_hs(mn);
            break;
        }
        if (type == HS_CERTIFICATE && mn > 4 + 1 + 3 + 3) {
            /* fingerprint the leaf certificate */
            const uint8_t *p = m + 4;
            p += 1 + p[0];
            if (p + 6 <= m + mn) {
                size_t cl = get24(p + 3);
                if (p + 6 + cl <= m + mn)
                    sha256(p + 6, cl, t->cert_sha256);
            }
            got_cert = 1;
        } else if (type == HS_CERTIFICATE_REQUEST && mn >= 5) {
            cert_req = 1;
            req_ctx_len = m[4];
            if (5 + req_ctx_len > mn)
                return fail(t, NET_ERR_PROTO, "bad CertificateRequest");
            memcpy(req_ctx, m + 5, req_ctx_len);
        } else if (type != HS_ENCRYPTED_EXTENSIONS && type != HS_CERTIFICATE_VERIFY) {
            return fail(t, NET_ERR_PROTO, "unexpected handshake message");
        }
        sha256_update(&th, m, mn);
        consume_hs(mn);
    }
    if (!got_cert)
        return fail(t, NET_ERR_PROTO, "server sent no certificate");

    /* application secrets: transcript through server Finished */
    th_hash(&th, hash);
    hkdf_expand_label(secret, "c ap traffic", hash, 32, t->wr_secret, 32);
    hkdf_expand_label(secret, "s ap traffic", hash, 32, t->rd_secret, 32);

    /* client flight: CCS (compat), [empty Certificate], Finished */
    static const uint8_t ccs = 1;
    if ((r = write_record(t, CT_CCS, &ccs, 1, 0)) < 0)
        return r;
    set_keys(&t->wr, t->wr_iv, t->suite, c_hs);
    uint8_t msg[4 + 1 + 255 + 3];
    if (cert_req) {
        size_t n = 0;
        msg[n++] = HS_CERTIFICATE;
        n += 3;
        msg[n++] = (uint8_t)req_ctx_len;
        memcpy(msg + n, req_ctx, req_ctx_len);
        n += req_ctx_len;
        put24(msg + n, 0);
        n += 3;
        put24(msg + 1, (unsigned)(n - 4));
        sha256_update(&th, msg, n);
        if ((r = write_record(t, CT_HANDSHAKE, msg, n, 1)) < 0)
            return r;
    }
    th_hash(&th, hash);
    hkdf_expand_label(c_hs, "finished", 0, 0, fin_key, 32);
    msg[0] = HS_FINISHED;
    put24(msg + 1, 32);
    hmac_sha256(fin_key, 32, hash, 32, msg + 4);
    if ((r = write_record(t, CT_HANDSHAKE, msg, 36, 1)) < 0)
        return r;

    set_keys(&t->rd, t->rd_iv, t->suite, t->rd_secret);
    set_keys(&t->wr, t->wr_iv, t->suite, t->wr_secret);
    t->rd_seq = t->wr_seq = 0;
    memset(priv, 0, sizeof(priv));
    memset(shared, 0, sizeof(shared));
    return 0;
}

int tls_send(tls_conn_t *t, const void *p, size_t n)
{
    const uint8_t *b = p;
    while (n) {
        size_t k = n > 16384 ? 16384 : n;
        int r = write_record(t, CT_APPDATA, b, k, 1);
        if (r < 0)
            return r;
        b += k;
        n -= k;
    }
    return 0;
}

static void key_update(uint8_t secret[32], aead_ctx *a, uint8_t iv[12], uint64_t *seq, uint16_t suite)
{
    uint8_t next[32];
    hkdf_expand_label(secret, "traffic upd", 0, 0, next, 32);
    memcpy(secret, next, 32);
    set_keys(a, iv, suite, secret);
    *seq = 0;
}

int tls_recv(tls_conn_t *t, void *p, size_t n, int timeout_ms)
{
    uint64_t deadline = netp_ms() + (uint64_t)(timeout_ms > 0 ? timeout_ms : 1);
    while (t->pt_off >= t->pt_len) {
        if (t->closed)
            return 0;
        size_t len;
        int type = read_record(t, &len, deadline);
        if (type == NET_ERR_RESET)
            return 0;               /* TCP FIN without close_notify: treat as EOF */
        if (type < 0)
            return type;
        const uint8_t *d = t->rec + 5;
        if (type == CT_APPDATA) {
            memcpy(t->pt, d, len);
            t->pt_off = 0;
            t->pt_len = len;
        } else if (type == CT_ALERT) {
            if (len >= 2 && d[1] == 0) {
                t->closed = 1;
                return 0;
            }
            alert_text(t, d, len);
            return NET_ERR_PROTO;
        } else if (type == CT_HANDSHAKE) {
            /* post-handshake: NewSessionTicket (ignored), KeyUpdate */
            for (size_t o = 0; o + 4 <= len;) {
                size_t ml = get24(d + o + 1);
                if (o + 4 + ml > len)
                    break;
                if (d[o] == HS_KEY_UPDATE && ml == 1) {
                    int requested = d[o + 4] == 1;
                    key_update(t->rd_secret, &t->rd, t->rd_iv, &t->rd_seq, t->suite);
                    if (requested) {
                        static const uint8_t ku[5] = { HS_KEY_UPDATE, 0, 0, 1, 0 };
                        int r = write_record(t, CT_HANDSHAKE, ku, 5, 1);
                        if (r < 0)
                            return r;
                        key_update(t->wr_secret, &t->wr, t->wr_iv, &t->wr_seq, t->suite);
                    }
                }
                o += 4 + ml;
            }
        } else if (type != CT_CCS) {
            return fail(t, NET_ERR_PROTO, "unexpected record type");
        }
    }
    size_t k = t->pt_len - t->pt_off;
    if (k > n)
        k = n;
    memcpy(p, t->pt + t->pt_off, k);
    t->pt_off += k;
    return (int)k;
}

void tls_close(tls_conn_t *t)
{
    static const uint8_t close_notify[2] = { 1, 0 };
    if (t->tcp)
        write_record(t, CT_ALERT, close_notify, 2, 1);
}
