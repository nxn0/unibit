/* net/http.h - HTTP/1.1 GET client over plain TCP or TLS 1.3 */
#ifndef UNIBIT_HTTP_H
#define UNIBIT_HTTP_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int status;                 /* HTTP status of the final response */
    char content_type[96];
    char final_url[768];        /* after redirects */
    uint8_t *body;              /* points into the caller's buffer */
    size_t len;
    int truncated;              /* body did not fit the buffer */
    int redirects;
    uint16_t tls_suite;         /* 0 for plain http */
    uint32_t ms;                /* wall time of the whole request */
    char err[128];              /* set when http_get returns < 0 */
} http_resp_t;

typedef struct {
    int https;
    char host[256];
    uint16_t port;
    char path[1024];
} url_t;

int    url_parse(const char *s, url_t *u);       /* 0 ok */
size_t url_encode(char *dst, size_t cap, const char *src);   /* form-style (+ for space) */

/* GET `url` following up to 5 redirects; the response (headers + body) is
 * read into buf[cap].  Returns 0 on any HTTP response (check r->status),
 * < 0 (NET_ERR_*) on transport errors with r->err describing the failure. */
int http_get(const char *url, uint8_t *buf, size_t cap, http_resp_t *r, int timeout_ms);
/* same, but POSTs `form` (application/x-www-form-urlencoded) when non-NULL */
int http_request(const char *url, const char *form, uint8_t *buf, size_t cap, http_resp_t *r,
                 int timeout_ms);

#endif
