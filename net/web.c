/* net/web.c - web search + page fetch for the agent's tool calls */
#include "web.h"
#include "http.h"
#include "netapi.h"
#include "../kernel/lib.h"

#define WEB_TIMEOUT_MS 20000

static uint8_t g_resp[1536 * 1024];     /* raw HTTP response (one request at a time) */

static const char *strchr_(const char *s, char c)
{
    for (; *s; s++)
        if (*s == c)
            return s;
    return 0;
}

static int lc(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }

static int ci_eq(const char *a, const char *b, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (lc((uint8_t)a[i]) != lc((uint8_t)b[i]))
            return 0;
    return 1;
}

static const char *ci_find(const char *h, const char *end, const char *needle)
{
    size_t nl = strlen(needle);
    for (; h + nl <= end; h++)
        if (ci_eq(h, needle, nl))
            return h;
    return 0;
}

/* ----------------------------------------------------------- UTF-8 out */
typedef struct {
    char *p;
    size_t n, cap;
    int space, nl;      /* pending whitespace state for collapsing */
} sbuf_t;

static void sb_raw(sbuf_t *b, char c)
{
    if (b->n + 1 < b->cap)
        b->p[b->n++] = c;
}

static void sb_flush_ws(sbuf_t *b)
{
    if (b->n == 0) {
        b->space = b->nl = 0;
        return;
    }
    if (b->nl) {
        sb_raw(b, '\n');
        if (b->nl > 1)
            sb_raw(b, '\n');
    } else if (b->space) {
        sb_raw(b, ' ');
    }
    b->space = b->nl = 0;
}

static void sb_char(sbuf_t *b, char c)
{
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        b->space = 1;
        return;
    }
    sb_flush_ws(b);
    sb_raw(b, c);
}

static void sb_newline(sbuf_t *b, int count)
{
    if (count > b->nl)
        b->nl = count;
}

/* emit a code point, folding typographic punctuation to ASCII */
static void sb_cp(sbuf_t *b, uint32_t cp)
{
    switch (cp) {
    case 0xA0: case 0x2002: case 0x2003: case 0x2009: case 0x200A: case 0x202F: sb_char(b, ' '); return;
    case 0x200B: case 0x200C: case 0x200D: case 0xAD: case 0xFEFF: return;
    case 0x2018: case 0x2019: case 0x2032: sb_char(b, '\''); return;
    case 0x201C: case 0x201D: case 0x2033: sb_char(b, '"'); return;
    case 0x2010: case 0x2011: case 0x2012: case 0x2013: case 0x2014: case 0x2212: sb_char(b, '-'); return;
    case 0x2026: sb_char(b, '.'); sb_char(b, '.'); sb_char(b, '.'); return;
    case 0x2022: case 0xB7: sb_char(b, '*'); return;
    }
    if (cp < 0x80) {
        sb_char(b, (char)cp);
        return;
    }
    sb_flush_ws(b);
    if (b->n + 5 >= b->cap)
        return;
    if (cp < 0x800) {
        sb_raw(b, (char)(0xC0 | (cp >> 6)));
    } else if (cp < 0x10000) {
        sb_raw(b, (char)(0xE0 | (cp >> 12)));
        sb_raw(b, (char)(0x80 | ((cp >> 6) & 63)));
    } else {
        sb_raw(b, (char)(0xF0 | (cp >> 18)));
        sb_raw(b, (char)(0x80 | ((cp >> 12) & 63)));
        sb_raw(b, (char)(0x80 | ((cp >> 6) & 63)));
    }
    sb_raw(b, (char)(0x80 | (cp & 63)));
}

/* decode one UTF-8 sequence at *pp (lenient: bad bytes map to themselves) */
static uint32_t utf8_next(const char **pp, const char *end)
{
    const uint8_t *p = (const uint8_t *)*pp;
    uint32_t c = *p++;
    int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    if (extra && (const char *)p + extra <= end) {
        c &= 0x3Fu >> extra;
        for (int i = 0; i < extra; i++) {
            if ((p[i] & 0xC0) != 0x80) {
                extra = 0;
                c = ((const uint8_t *)*pp)[0];
                break;
            }
            c = (c << 6) | (p[i] & 63);
        }
        p += extra;
    }
    *pp = (const char *)p;
    return c;
}

/* --------------------------------------------------------- HTML → text */
static const struct { const char *name; uint32_t cp; } ENTITIES[] = {
    { "amp", '&' }, { "lt", '<' }, { "gt", '>' }, { "quot", '"' }, { "apos", '\'' },
    { "nbsp", 0xA0 }, { "ndash", 0x2013 }, { "mdash", 0x2014 }, { "hellip", 0x2026 },
    { "lsquo", 0x2018 }, { "rsquo", 0x2019 }, { "ldquo", 0x201C }, { "rdquo", 0x201D },
    { "copy", 0xA9 }, { "reg", 0xAE }, { "trade", 0x2122 }, { "deg", 0xB0 }, { "middot", 0xB7 },
    { "bull", 0x2022 }, { "times", 0xD7 }, { "eacute", 0xE9 }, { "egrave", 0xE8 },
    { "aacute", 0xE1 }, { "oacute", 0xF3 }, { "uuml", 0xFC }, { "ouml", 0xF6 }, { "auml", 0xE4 },
    { "ccedil", 0xE7 }, { "ntilde", 0xF1 }, { "pound", 0xA3 }, { "euro", 0x20AC }, { "shy", 0xAD },
    { "thinsp", 0x2009 }, { "minus", 0x2212 }, { "frac12", 0xBD }, { "plusmn", 0xB1 },
};

/* p points at '&'; returns pointer past the entity, or p+1 if unknown */
static const char *entity(const char *p, const char *end, uint32_t *cp)
{
    const char *q = p + 1;
    if (q < end && *q == '#') {
        uint32_t v = 0;
        int hex = q + 1 < end && (q[1] == 'x' || q[1] == 'X'), digits = 0;
        for (q += hex ? 2 : 1; q < end && digits < 8; q++, digits++) {
            int c = lc((uint8_t)*q);
            int d = c >= '0' && c <= '9' ? c - '0' : hex && c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
            if (d < 0)
                break;
            v = v * (hex ? 16 : 10) + (uint32_t)d;
        }
        if (!digits || v > 0x10FFFF || v == 0) {
            *cp = '&';
            return p + 1;
        }
        if (q < end && *q == ';')
            q++;
        *cp = v;
        return q;
    }
    for (size_t i = 0; i < ARRAY_SIZE(ENTITIES); i++) {
        size_t l = strlen(ENTITIES[i].name);
        if (q + l < end && !memcmp(q, ENTITIES[i].name, l) && q[l] == ';') {
            *cp = ENTITIES[i].cp;
            return q + l + 1;
        }
    }
    *cp = '&';
    return p + 1;
}

static int tag_is(const char *name, size_t nl, const char *const *list)
{
    for (; *list; list++)
        if (strlen(*list) == nl && ci_eq(name, *list, nl))
            return 1;
    return 0;
}

static const char *const SKIP_TAGS[] = { "script", "style", "noscript", "svg", "head", "nav",
                                         "footer", "form", "select", "button", "iframe",
                                         "template", "aside", "math", 0 };
static const char *const BLOCK_TAGS[] = { "p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6",
                                          "tr", "table", "section", "article", "header", "ul",
                                          "ol", "blockquote", "pre", "dd", "dt", "dl", "hr",
                                          "main", "figure", "figcaption", "caption", "title", 0 };

size_t html_to_text(const char *html, size_t n, char *out, size_t cap)
{
    const char *p = html, *end = html + n;
    /* prefer the main content region when the page marks one */
    static const char *const regions[] = { "id=\"mw-content-text\"", "<article", "<main",
                                           "<body", 0 };
    for (const char *const *rg = regions; *rg; rg++) {
        const char *m = ci_find(p, end, *rg);
        if (m) {
            while (m > html && *m != '<')
                m--;
            p = m;
            break;
        }
    }
    sbuf_t b = { out, 0, cap, 0, 0 };
    while (p < end && b.n + 8 < cap) {
        if (*p == '<') {
            if (p + 4 <= end && !memcmp(p, "<!--", 4)) {
                const char *e = ci_find(p + 4, end, "-->");
                p = e ? e + 3 : end;
                continue;
            }
            int closing = p + 1 < end && p[1] == '/';
            const char *name = p + 1 + closing, *ne = name;
            while (ne < end && ((*ne >= 'a' && *ne <= 'z') || (*ne >= 'A' && *ne <= 'Z') ||
                                (*ne >= '0' && *ne <= '9')))
                ne++;
            size_t nl = (size_t)(ne - name);
            /* end of tag, honouring quoted attribute values */
            const char *q = ne;
            char quote = 0;
            for (; q < end; q++) {
                if (quote) {
                    if (*q == quote)
                        quote = 0;
                } else if (*q == '"' || *q == '\'') {
                    quote = *q;
                } else if (*q == '>') {
                    break;
                }
            }
            p = q < end ? q + 1 : end;
            if (!nl)
                continue;
            if (!closing && tag_is(name, nl, SKIP_TAGS) && q > name && q[-1] != '/') {
                /* skip to the matching close tag (same-name nesting counted) */
                int depth = 1;
                while (p < end && depth) {
                    const char *lt = p;
                    while (lt < end && *lt != '<')
                        lt++;
                    if (lt + 2 + nl > end) {
                        p = end;
                        break;
                    }
                    int cl = lt[1] == '/';
                    const char *tn = lt + 1 + cl;
                    char after = tn + nl < end ? tn[nl] : 0;
                    if (ci_eq(tn, name, nl) && (after == '>' || after == ' ' || after == '\t' ||
                                                after == '\n' || after == '/'))
                        depth += cl ? -1 : 1;
                    p = lt + 1;
                }
                while (p < end && *p != '>')
                    p++;
                if (p < end)
                    p++;
                continue;
            }
            if (nl == 2 && ci_eq(name, "li", 2)) {
                if (!closing) {
                    sb_newline(&b, 1);
                    sb_flush_ws(&b);
                    sb_raw(&b, '-');
                    b.space = 1;
                }
            } else if ((nl == 2 && (ci_eq(name, "td", 2) || ci_eq(name, "th", 2)))) {
                b.space = 1;
            } else if (tag_is(name, nl, BLOCK_TAGS)) {
                int heading = nl == 2 && lc((uint8_t)name[0]) == 'h' && name[1] >= '1' && name[1] <= '6';
                sb_newline(&b, heading || (nl == 1 && lc((uint8_t)*name) == 'p') ? 2 : 1);
            }
            continue;
        }
        if (*p == '&') {
            uint32_t cp;
            p = entity(p, end, &cp);
            sb_cp(&b, cp);
            continue;
        }
        sb_cp(&b, utf8_next(&p, end));
    }
    out[b.n] = 0;
    return b.n;
}

/* ------------------------------------------------------------- JSON */
static int hexval(int c)
{
    c = lc(c);
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}

static uint32_t hex4(const char *p)
{
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int d = hexval((uint8_t)p[i]);
        if (d < 0)
            return 0xFFFFFFFF;
        v = v * 16 + (uint32_t)d;
    }
    return v;
}

size_t json_unescape(const char *p, const char *end, char *out, size_t cap)
{
    sbuf_t b = { out, 0, cap, 0, 0 };
    while (p < end && *p != '"' && b.n + 8 < cap) {
        if (*p == '\\' && p + 1 < end) {
            char e = p[1];
            p += 2;
            switch (e) {
            case 'n': sb_newline(&b, 1); break;
            case 't': case 'r': sb_char(&b, ' '); break;
            case 'u': {
                if (p + 4 > end)
                    goto done;
                uint32_t cp = hex4(p);
                p += 4;
                if (cp >= 0xD800 && cp < 0xDC00 && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    uint32_t lo = hex4(p + 2);
                    if (lo >= 0xDC00 && lo < 0xE000) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        p += 6;
                    }
                }
                if (cp != 0xFFFFFFFF && cp)
                    sb_cp(&b, cp);
                break;
            }
            default: sb_char(&b, e); break;
            }
            continue;
        }
        sb_cp(&b, utf8_next(&p, end));
    }
done:
    out[b.n] = 0;
    return b.n;
}

/* -------------------------------------------------------------- search */
static void pct_decode(const char *s, const char *end, char *out, size_t cap)
{
    size_t n = 0;
    while (s < end && *s != '&' && *s != '"' && n + 1 < cap) {
        if (*s == '%' && s + 2 < end && hexval((uint8_t)s[1]) >= 0 && hexval((uint8_t)s[2]) >= 0) {
            out[n++] = (char)(hexval((uint8_t)s[1]) * 16 + hexval((uint8_t)s[2]));
            s += 3;
        } else if (*s == '+') {
            out[n++] = ' ';
            s++;
        } else {
            out[n++] = *s++;
        }
    }
    out[n] = 0;
}

/* inner text of an element whose opening tag ends at p, up to `close` */
static const char *inner_text(const char *p, const char *end, const char *close, char *out, size_t cap)
{
    const char *e = ci_find(p, end, close);
    if (!e)
        e = end;
    html_to_text(p, (size_t)(e - p), out, cap);
    return e;
}

static int parse_ddg(const char *h, size_t n, web_result_t *res, int max)
{
    const char *p = h, *end = h + n;
    int k = 0;
    while (k < max && (p = ci_find(p, end, "class=\"result__a\""))) {
        const char *tag = p;
        while (tag > h && *tag != '<')
            tag--;
        const char *href = ci_find(tag, end, "href=\"");
        const char *gt = p;
        while (gt < end && *gt != '>')
            gt++;
        if (!href || href > gt || gt >= end)
            break;
        href += 6;
        web_result_t *r = &res[k];
        const char *ud = ci_find(href, gt, "uddg=");
        if (ud)
            pct_decode(ud + 5, gt, r->url, sizeof(r->url));
        else
            pct_decode(href, gt, r->url, sizeof(r->url));
        p = inner_text(gt + 1, end, "</a>", r->title, sizeof(r->title));
        r->snippet[0] = 0;
        const char *next = ci_find(p, end, "class=\"result__a\"");
        const char *sn = ci_find(p, next ? next : end, "class=\"result__snippet\"");
        if (sn) {
            while (sn < end && *sn != '>')
                sn++;
            if (sn < end)
                p = inner_text(sn + 1, end, "</a>", r->snippet, sizeof(r->snippet));
        }
        /* skip ads (served through duckduckgo.com/y.js) and empty entries */
        if (ci_find(r->url, r->url + strlen(r->url), "duckduckgo.com/y.js") || !r->title[0])
            continue;
        k++;
    }
    return k;
}

/* the API lists pages in arbitrary order; the search rank is their "index" */
static int parse_wiki(const char *h, size_t n, web_result_t *res, int max)
{
    const char *p = h, *end = h + n;
    int k = 0, rank[16];
    if (max > 16)
        max = 16;
    while (k < max && (p = ci_find(p, end, "\"title\":\""))) {
        web_result_t *r = &res[k];
        p += 9;
        json_unescape(p, end, r->title, sizeof(r->title));
        const char *next = ci_find(p, end, "\"title\":\"");
        const char *seg_end = next ? next : end;
        const char *ix = ci_find(p, seg_end, "\"index\":");
        rank[k] = ix ? (int)k_atol(ix + 8) : 1000 + k;
        const char *ex = ci_find(p, seg_end, "\"extract\":\"");
        r->snippet[0] = 0;
        if (ex)
            json_unescape(ex + 11, end, r->snippet, sizeof(r->snippet));
        char t[160];
        size_t i = 0;
        for (const char *s = r->title; *s && i + 1 < sizeof(t); s++)
            t[i++] = *s == ' ' ? '_' : *s;
        t[i] = 0;
        k_snprintf(r->url, sizeof(r->url), "https://en.wikipedia.org/wiki/%s", t);
        k++;
    }
    for (int i = 1; i < k; i++)         /* insertion sort by rank */
        for (int j = i; j > 0 && rank[j] < rank[j - 1]; j--) {
            web_result_t tmp = res[j];
            res[j] = res[j - 1];
            res[j - 1] = tmp;
            int t = rank[j];
            rank[j] = rank[j - 1];
            rank[j - 1] = t;
        }
    return k;
}

/* "weather in Paris today" -> wttr.in one-line report for Paris */
static int weather(const char *query, web_result_t *res)
{
    static const char *const drop[] = { "weather", "today", "todays", "today's", "now", "current",
                                        "currently", "forecast", "in", "the", "for", "what", "whats",
                                        "what's", "is", "like", "at", "of", "right", "tonight", "how",
                                        "temperature", "and", 0 };
    size_t ql = strlen(query);
    if (!ci_find(query, query + ql, "weather") && !ci_find(query, query + ql, "forecast") &&
        !ci_find(query, query + ql, "temperature in"))
        return 0;
    char place[128], url[400], enc[200];
    size_t n = 0;
    const char *p = query;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '?' || *p == '.')
            p++;
        const char *w = p;
        while (*p && *p != ' ' && *p != ',' && *p != '?' && *p != '.')
            p++;
        size_t wl = (size_t)(p - w);
        if (!wl)
            continue;
        int skip = 0;
        for (const char *const *d = drop; *d; d++)
            if (strlen(*d) == wl && ci_eq(w, *d, wl))
                skip = 1;
        if (!skip && n + wl + 2 < sizeof(place)) {
            if (n)
                place[n++] = ' ';
            memcpy(place + n, w, wl);
            n += wl;
        }
    }
    place[n] = 0;
    url_encode(enc, sizeof(enc), place);
    k_snprintf(url, sizeof(url),
               "https://wttr.in/%s?format=%%25l:+%%25C,+temperature+%%25t,+feels+like+%%25f,"
               "+wind+%%25w,+humidity+%%25h,+precipitation+%%25p&m",
               enc);
    http_resp_t r;
    if (http_get(url, g_resp, sizeof(g_resp) - 1, &r, WEB_TIMEOUT_MS) || r.status != 200 ||
        !r.len || r.len > 400 || r.body[0] == '<')
        return 0;
    k_snprintf(res->title, sizeof(res->title), "Current weather%s%s", n ? " in " : "", place);
    k_snprintf(res->url, sizeof(res->url), "https://wttr.in/%s", enc);
    char raw[480];
    html_to_text((const char *)r.body, r.len, raw, sizeof(raw));
    /* "Sunny , temperature +19°C" -> "Sunny, temperature 19°C" */
    size_t o = 0;
    for (const char *s = raw; *s && o + 1 < sizeof(res->snippet); s++) {
        if (*s == ' ' && s[1] == ',')
            continue;
        if (*s == '+' && s[1] >= '0' && s[1] <= '9')
            continue;
        res->snippet[o++] = *s;
    }
    res->snippet[o] = 0;
    return 1;
}

int web_search(const char *query, web_result_t *res, int max, const char **engine, char *err,
               size_t errcap)
{
    netp_cancel_reset();
    if (max > 0 && weather(query, res)) {
        *engine = "wttr.in";
        if (err && errcap)
            err[0] = 0;
        return 1;
    }
    char q[600], form[700], url[900];
    http_resp_t r;
    int rc = NET_ERR_PROTO;
    url_encode(q, sizeof(q), query);
    err[0] = 0;

    /* 1) DuckDuckGo HTML endpoint (POST is rate-limited less than GET) */
    k_snprintf(form, sizeof(form), "q=%s&kl=us-en", q);
    rc = http_request("https://html.duckduckgo.com/html/", form, g_resp, sizeof(g_resp) - 1, &r,
                      WEB_TIMEOUT_MS);
    if (rc == 0 && r.status == 200) {
        int k = parse_ddg((const char *)r.body, r.len, res, max);
        if (k > 0) {
            *engine = "duckduckgo";
            return k;
        }
    }
    if (rc < 0)
        k_snprintf(err, errcap, "duckduckgo: %s", r.err);
    else
        k_snprintf(err, errcap, "duckduckgo: HTTP %d", r.status);
    if (rc == NET_ERR_CANCEL || netp_cancelled())
        return NET_ERR_CANCEL;

    /* 2) Wikipedia full-text search with plain-text intro extracts */
    k_snprintf(url, sizeof(url),
               "https://en.wikipedia.org/w/api.php?action=query&format=json&formatversion=2"
               "&generator=search&gsrsearch=%s&gsrlimit=%d&prop=extracts&exintro=1"
               "&explaintext=1&exsentences=3&exlimit=max&redirects=1",
               q, max);
    rc = http_get(url, g_resp, sizeof(g_resp) - 1, &r, WEB_TIMEOUT_MS);
    if (rc == 0 && r.status == 200) {
        int k = parse_wiki((const char *)r.body, r.len, res, max);
        *engine = "wikipedia";
        return k;
    }
    size_t l = strlen(err);
    if (rc < 0)
        k_snprintf(err + l, errcap - l, "; wikipedia: %s", r.err);
    else
        k_snprintf(err + l, errcap - l, "; wikipedia: HTTP %d", r.status);
    return rc < 0 ? rc : NET_ERR_PROTO;
}

/* https://xx.wikipedia.org/wiki/Title -> the plain-text extract API */
static int wiki_api_url(const char *url, char *out, size_t cap)
{
    url_t u;
    if (url_parse(url, &u))
        return 0;
    size_t hl = strlen(u.host);
    if (hl < 14 || strcmp(u.host + hl - 14, ".wikipedia.org") || strncmp(u.path, "/wiki/", 6) ||
        strchr_(u.path + 6, '?') || strchr_(u.path + 6, ':'))
        return 0;
    char title[512];
    char *t = title;
    for (const char *s = u.path + 6; *s && *s != '#' && t < title + sizeof(title) - 1; s++)
        *t++ = *s == '_' ? ' ' : *s;
    *t = 0;
    char dec[512], enc[1024];
    pct_decode(title, title + strlen(title), dec, sizeof(dec));
    url_encode(enc, sizeof(enc), dec);
    k_snprintf(out, cap,
               "https://%s/w/api.php?action=query&format=json&formatversion=2&prop=extracts"
               "&explaintext=1&exsectionformat=plain&redirects=1&titles=%s",
               u.host, enc);
    return 1;
}

uint8_t *web_scratch(size_t *cap)
{
    *cap = sizeof(g_resp) - 1;
    return g_resp;
}

int web_fetch(const char *url, char *out, size_t cap, char *err, size_t errcap)
{
    http_resp_t r;
    err[0] = 0;
    netp_cancel_reset();
    char api[1400];
    if (wiki_api_url(url, api, sizeof(api))) {
        int rc = http_get(api, g_resp, sizeof(g_resp) - 1, &r, WEB_TIMEOUT_MS);
        if (rc == 0 && r.status == 200) {
            const char *b = (const char *)r.body, *e = b + r.len;
            const char *ti = ci_find(b, e, "\"title\":\""), *ex = ci_find(b, e, "\"extract\":\"");
            if (ex) {
                size_t n = 0;
                if (ti) {
                    n = json_unescape(ti + 9, e, out, cap > 200 ? 200 : cap);
                    if (n + 2 < cap) {
                        out[n++] = '\n';
                        out[n++] = '\n';
                    }
                }
                n += json_unescape(ex + 11, e, out + n, cap - n);
                return (int)n;
            }
        }
        /* fall through to the HTML page */
    }
    int rc = http_get(url, g_resp, sizeof(g_resp) - 1, &r, WEB_TIMEOUT_MS);
    if (rc < 0) {
        k_snprintf(err, errcap, "%s", r.err);
        return rc;
    }
    if (r.status != 200) {
        k_snprintf(err, errcap, "HTTP %d", r.status);
        if (r.status >= 400)
            return NET_ERR_PROTO;
    }
    const char *ct = r.content_type;
    size_t ctl = strlen(ct);
    if (ci_find(ct, ct + ctl, "html") || (!ctl && r.len && r.body[0] == '<'))
        return (int)html_to_text((const char *)r.body, r.len, out, cap);
    if (!ci_find(ct, ct + ctl, "text") && !ci_find(ct, ct + ctl, "json") &&
        !ci_find(ct, ct + ctl, "xml") && ctl) {
        k_snprintf(err, errcap, "unsupported content type %s", ct);
        return NET_ERR_PROTO;
    }
    size_t n = r.len < cap - 1 ? r.len : cap - 1;
    memcpy(out, r.body, n);
    out[n] = 0;
    return (int)n;
}
