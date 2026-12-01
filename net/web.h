/* net/web.h - the web tool the agent (and the model) can call:
 *   search  DuckDuckGo HTML results, falling back to Wikipedia's search API
 *   fetch   any http(s) URL, reduced to readable plain text
 */
#ifndef UNIBIT_WEB_H
#define UNIBIT_WEB_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char title[160];
    char url[320];
    char snippet[480];
} web_result_t;

/* returns number of results (>= 0) or NET_ERR_*; *engine names the source */
int    web_search(const char *query, web_result_t *res, int max, const char **engine,
                  char *err, size_t errcap);
/* readable text of a page; returns its length or NET_ERR_* */
int    web_fetch(const char *url, char *out, size_t cap, char *err, size_t errcap);

/* the 1.5 MiB response buffer the tool uses (for diagnostics like /get) */
uint8_t *web_scratch(size_t *cap);

size_t html_to_text(const char *html, size_t n, char *out, size_t cap);
/* decode a JSON string body starting just after its opening quote */
size_t json_unescape(const char *p, const char *end, char *out, size_t cap);

#endif
