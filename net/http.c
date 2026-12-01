/* net/http.c - HTTP/1.1 GET with redirects and chunked decoding */
#include "http.h"
#include "netapi.h"
#include "tls.h"
#include "../kernel/lib.h"

#define USER_AGENT "unikernel-http/0.1"

static tls_conn_t g_tls;    /* one connection at a time */

static int lc(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }

static int ci_prefix(const char *s, const char *p)
{
    for (; *p; s++, p++)
        if (lc((uint8_t)*s) != lc((uint8_t)*p))
            return 0;
    return 1;
}

int url_parse(const char *s, url_t *u)
{
    memset(u, 0, sizeof(*u));
    while (*s == ' ')
        s++;
    if (ci_prefix(s, "https://")) {
        u->https = 1;
        u->port = 443;
        s += 8;
    } else if (ci_prefix(s, "http://")) {
        u->port = 80;
        s += 7;
    } else {
        u->https = 1;           /* bare host: assume https */
        u->port = 443;
    }
    size_t n = 0;
    while (*s && *s != '/' && *s != ':' && *s != '?' && *s != '#') {
        if (n + 1 >= sizeof(u->host))
            return -1;
        u->host[n++] = (char)lc((uint8_t)*s++);
    }
    u->host[n] = 0;
    if (!n)
        return -1;
    if (*s == ':') {
        long p = 0;
        for (s++; *s >= '0' && *s <= '9'; s++)
            p = p * 10 + (*s - '0');
        if (p <= 0 || p > 65535)
            return -1;
        u->port = (uint16_t)p;
    }
    n = 0;
    if (*s != '/')
        u->path[n++] = '/';
    for (; *s && *s != '#' && *s != ' '; s++) {
        if (n + 1 >= sizeof(u->path))
            return -1;
        u->path[n++] = *s;
    }
    u->path[n] = 0;
    return 0;
}

size_t url_encode(char *dst, size_t cap, const char *src)
{
    static const char hex[] = "0123456789ABCDEF";
    size_t n = 0;
    for (; *src && n + 4 < cap; src++) {
        uint8_t c = (uint8_t)*src;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '-' || c == '_' || c == '.' || c == '~') {
            dst[n++] = (char)c;
        } else if (c == ' ') {
            dst[n++] = '+';
        } else {
            dst[n++] = '%';
            dst[n++] = hex[c >> 4];
            dst[n++] = hex[c & 15];
        }
    }
    dst[n] = 0;
    return n;
}

/* ------------------------------------------------------------ transport */
typedef struct {
    net_conn *tcp;
    int tls;
} stream_t;

static int s_send(stream_t *s, const void *p, size_t n)
{
    return s->tls ? tls_send(&g_tls, p, n) : netp_send(s->tcp, p, n);
}

static int s_recv(stream_t *s, void *p, size_t n, int tmo)
{
    return s->tls ? tls_recv(&g_tls, p, n, tmo) : netp_recv(s->tcp, p, n, tmo);
}

/* ------------------------------------------------------------- parsing */
static const uint8_t *find_hdr_end(const uint8_t *b, size_t n)
{
    for (size_t i = 0; i + 3 < n; i++)
        if (b[i] == '\r' && b[i + 1] == '\n' && b[i + 2] == '\r' && b[i + 3] == '\n')
            return b + i + 4;
    return 0;
}

/* value of header `name` (case-insensitive) in [hdr, end), copied to out */
static int header(const uint8_t *hdr, const uint8_t *end, const char *name, char *out, size_t cap)
{
    size_t nl = strlen(name);
    const uint8_t *p = hdr;
    while (p < end) {
        const uint8_t *eol = p;
        while (eol < end && *eol != '\n')
            eol++;
        if ((size_t)(eol - p) > nl && ci_prefix((const char *)p, name) && p[nl] == ':') {
            const uint8_t *v = p + nl + 1;
            while (v < eol && (*v == ' ' || *v == '\t'))
                v++;
            size_t k = 0;
            while (v < eol && *v != '\r' && k + 1 < cap)
                out[k++] = (char)*v++;
            out[k] = 0;
            return 1;
        }
        p = eol + 1;
    }
    return 0;
}

static long parse_hex(const uint8_t **pp, const uint8_t *end)
{
    const uint8_t *p = *pp;
    long v = 0;
    int digits = 0;
    for (; p < end; p++, digits++) {
        int c = lc(*p), d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (d < 0)
            break;
        if (v > (1L << 40))
            return -1;
        v = v * 16 + d;
    }
    *pp = p;
    return digits ? v : -1;
}

/* in-place de-chunking; returns decoded length (stops at a truncated chunk) */
static size_t dechunk(uint8_t *b, size_t n, int *complete)
{
    const uint8_t *p = b, *end = b + n;
    size_t out = 0;
    *complete = 0;
    for (;;) {
        long sz = parse_hex(&p, end);
        if (sz < 0)
            break;
        while (p < end && *p != '\n')    /* chunk extensions */
            p++;
        if (p >= end)
            break;
        p++;
        if (sz == 0) {
            *complete = 1;
            break;
        }
        size_t k = (size_t)sz;
        if (k > (size_t)(end - p))
            k = (size_t)(end - p);
        memmove(b + out, p, k);
        out += k;
        p += k;
        if (k < (size_t)sz)
            break;
        if (p < end && *p == '\r')
            p++;
        if (p < end && *p == '\n')
            p++;
    }
    return out;
}

/* has a chunked body (starting at body) reached its terminating 0-chunk? */
static int chunked_done(const uint8_t *body, const uint8_t *end)
{
    const uint8_t *p = body;
    for (;;) {
        long sz = parse_hex(&p, end);
        if (sz < 0)
            return 0;
        while (p < end && *p != '\n')
            p++;
        if (p >= end)
            return 0;
        p++;
        if (sz == 0)
            return 1;
        if ((size_t)sz + 2 > (size_t)(end - p))
            return 0;
        p += sz;
        if (*p == '\r')
            p++;
        if (p < end && *p == '\n')
            p++;
    }
}

/* RFC 3986 remove_dot_segments on the path part (query left untouched) */
static void remove_dots(char *path)
{
    char *q = path;
    while (*q && *q != '?')
        q++;
    char tail[1024];
    k_snprintf(tail, sizeof(tail), "%s", q);
    *q = 0;
    char out[1024];
    size_t n = 0;
    const char *s = path;
    while (*s) {
        if (s[0] == '/' && s[1] == '.' && (s[2] == '/' || !s[2])) {          /* "/./" */
            s += 2;
            if (!*s)
                out[n++] = '/';
        } else if (s[0] == '/' && s[1] == '.' && s[2] == '.' && (s[3] == '/' || !s[3])) {
            s += 3;                                                             /* "/../" */
            while (n && out[n - 1] != '/')
                n--;
            if (n)
                n--;
            if (!*s)
                out[n++] = '/';
        } else {
            do {
                if (n + 1 < sizeof(out))
                    out[n++] = *s;
                s++;
            } while (*s && *s != '/');
        }
    }
    if (!n)
        out[n++] = '/';
    out[n] = 0;
    k_snprintf(path, 1024, "%s%s", out, tail);
}

/* resolve a Location header against the current URL */
static void resolve(const url_t *base, const char *loc, char *out, size_t cap)
{
    if (ci_prefix(loc, "http://") || ci_prefix(loc, "https://")) {
        k_snprintf(out, cap, "%s", loc);
    } else if (loc[0] == '/' && loc[1] == '/') {
        k_snprintf(out, cap, "%s:%s", base->https ? "https" : "http", loc);
    } else {
        char port[8] = "";
        if (base->port != (base->https ? 443 : 80))
            k_snprintf(port, sizeof(port), ":%u", base->port);
        if (loc[0] == '/') {
            k_snprintf(out, cap, "%s://%s%s%s", base->https ? "https" : "http", base->host, port, loc);
        } else {
            /* relative to the current directory */
            char dir[1024];
            k_snprintf(dir, sizeof(dir), "%s", base->path);
            char *q = dir;
            for (char *s = dir; *s && *s != '?'; s++)
                if (*s == '/')
                    q = s;
            q[1] = 0;
            k_snprintf(out, cap, "%s://%s%s%s%s", base->https ? "https" : "http", base->host, port,
                       dir, loc);
        }
    }
}

static int get_once(const url_t *u, const char *form, uint8_t *buf, size_t cap, http_resp_t *r,
                    size_t *total, uint64_t deadline)
{
    net_conn *tcp = 0;
    stream_t s = { 0, u->https };
    int rc = netp_connect(u->host, u->port, (int)(deadline - netp_ms()), &tcp);
    if (rc < 0) {
        k_snprintf(r->err, sizeof(r->err), "connect %s:%u: %s", u->host, u->port, net_strerror(rc));
        return rc;
    }
    s.tcp = tcp;
    if (u->https) {
        uint64_t now = netp_ms();
        rc = now < deadline ? tls_connect(&g_tls, tcp, u->host, (int)(deadline - now)) : NET_ERR_TIMEOUT;
        if (rc < 0) {
            k_snprintf(r->err, sizeof(r->err), "TLS %s: %s", u->host,
                       g_tls.err[0] ? g_tls.err : net_strerror(rc));
            netp_close(tcp);
            return rc;
        }
        r->tls_suite = g_tls.suite;
    } else {
        r->tls_suite = 0;
    }

    char req[2560];
    char hostport[272];
    if (u->port != (u->https ? 443 : 80))
        k_snprintf(hostport, sizeof(hostport), "%s:%u", u->host, u->port);
    else
        k_snprintf(hostport, sizeof(hostport), "%s", u->host);
    char extra[96] = "";
    size_t flen = form ? strlen(form) : 0;
    if (form)
        k_snprintf(extra, sizeof(extra),
                   "Content-Type: application/x-www-form-urlencoded\r\nContent-Length: %u\r\n",
                   (unsigned)flen);
    int rl = k_snprintf(req, sizeof(req),
                        "%s %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: " USER_AGENT "\r\n"
                        "Accept-Language: en\r\nAccept-Encoding: identity\r\nConnection: close\r\n"
                        "%s\r\n",
                        form ? "POST" : "GET", u->path, hostport, extra);
    if (rl >= (int)sizeof(req) - 1 || (form && flen > sizeof(req) - (size_t)rl - 1)) {
        rc = NET_ERR_PROTO;
        k_snprintf(r->err, sizeof(r->err), "request too long");
        goto out;
    }
    if (form) {
        memcpy(req + rl, form, flen);
        rl += (int)flen;
    }
    if ((rc = s_send(&s, req, (size_t)rl)) < 0) {
        k_snprintf(r->err, sizeof(r->err), "send: %s", net_strerror(rc));
        goto out;
    }

    size_t n = 0;
    long clen = -1;
    int chunked = 0;
    const uint8_t *body = 0;
    r->truncated = 0;
    for (;;) {
        if (n >= cap) {
            r->truncated = 1;
            break;
        }
        uint64_t now = netp_ms();
        if (now >= deadline) {
            rc = NET_ERR_TIMEOUT;
            k_snprintf(r->err, sizeof(r->err), "timed out reading the response");
            goto out;
        }
        int k = s_recv(&s, buf + n, cap - n, (int)(deadline - now));
        if (k < 0) {
            if (body) {          /* keep what we have */
                r->truncated = 1;
                break;
            }
            rc = k;
            k_snprintf(r->err, sizeof(r->err), "recv: %s", u->https && g_tls.err[0] ? g_tls.err
                                                                                      : net_strerror(k));
            goto out;
        }
        if (k == 0)
            break;
        n += (size_t)k;
        if (!body && (body = find_hdr_end(buf, n))) {
            char v[64];
            if (header(buf, body, "content-length", v, sizeof(v)))
                clen = k_atol(v);
            if (header(buf, body, "transfer-encoding", v, sizeof(v)) && ci_prefix(v, "chunked"))
                chunked = 1;
        }
        if (body) {
            size_t have = (size_t)(buf + n - body);
            if (clen >= 0 && !chunked && have >= (size_t)clen)
                break;
            if (chunked && chunked_done(body, buf + n))
                break;
        }
    }
    *total = n;
    rc = 0;
out:
    if (u->https)
        tls_close(&g_tls);
    netp_close(tcp);
    return rc;
}

int http_get(const char *url, uint8_t *buf, size_t cap, http_resp_t *r, int timeout_ms)
{
    return http_request(url, 0, buf, cap, r, timeout_ms);
}

int http_request(const char *url_in, const char *form, uint8_t *buf, size_t cap, http_resp_t *r,
                 int timeout_ms)
{
    memset(r, 0, sizeof(*r));
    uint64_t t0 = netp_ms(), deadline = t0 + (uint64_t)timeout_ms;
    char url[768];
    k_snprintf(url, sizeof(url), "%s", url_in);
    for (int hop = 0;; hop++) {
        url_t u;
        if (url_parse(url, &u)) {
            k_snprintf(r->err, sizeof(r->err), "bad URL: %.100s", url);
            return NET_ERR_PROTO;
        }
        remove_dots(u.path);
        k_snprintf(r->final_url, sizeof(r->final_url), "%s://%s%s", u.https ? "https" : "http",
                   u.host, u.path);
        size_t n = 0;
        int rc = get_once(&u, form, buf, cap, r, &n, deadline);
        r->ms = (uint32_t)(netp_ms() - t0);
        if (rc < 0)
            return rc;
        const uint8_t *body = find_hdr_end(buf, n);
        if (n < 12 || memcmp(buf, "HTTP/1.", 7) || !body) {
            k_snprintf(r->err, sizeof(r->err), "malformed HTTP response (%u bytes)", (unsigned)n);
            return NET_ERR_PROTO;
        }
        r->status = (int)k_atol((const char *)buf + 9);
        header(buf, body, "content-type", r->content_type, sizeof(r->content_type));
        char loc[768];
        if (r->status >= 300 && r->status < 400 && r->status != 304 &&
            header(buf, body, "location", loc, sizeof(loc))) {
            if (hop >= 5) {
                k_snprintf(r->err, sizeof(r->err), "too many redirects");
                return NET_ERR_PROTO;
            }
            resolve(&u, loc, url, sizeof(url));
            r->redirects++;
            form = 0;           /* 301/302/303 after POST: follow with GET */
            continue;
        }
        char te[32];
        size_t hl = (size_t)(body - buf), blen = n - hl;
        int chunked = header(buf, body, "transfer-encoding", te, sizeof(te)) && ci_prefix(te, "chunked");
        char cl[32];
        if (!chunked && header(buf, body, "content-length", cl, sizeof(cl))) {
            long c = k_atol(cl);
            if (c >= 0 && (size_t)c < blen)
                blen = (size_t)c;
        }
        memmove(buf, body, blen);
        if (chunked) {
            int complete;
            blen = dechunk(buf, blen, &complete);
            if (!complete)
                r->truncated = 1;
        }
        r->body = buf;
        r->len = blen;
        return 0;
    }
}

const char *net_strerror(int err)
{
    switch (err) {
    case NET_OK: return "ok";
    case NET_ERR_DOWN: return "network down";
    case NET_ERR_DNS: return "DNS lookup failed";
    case NET_ERR_CONNECT: return "connection refused/unreachable";
    case NET_ERR_TIMEOUT: return "timed out";
    case NET_ERR_RESET: return "connection reset";
    case NET_ERR_PROTO: return "protocol error";
    case NET_ERR_CANCEL: return "cancelled";
    case NET_ERR_NOMEM: return "out of memory";
    default: return "error";
    }
}
