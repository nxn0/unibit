/* scripts/host/web_host.c - drive the unikernel's TLS / HTTP / web-tool code
 * natively on Linux.
 *
 *   web_host selftest
 *   web_host get <url>           raw body + metadata
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../net/crypto.h"
#include "../../net/http.h"
#include "../../net/netapi.h"
#include "../../net/tls.h"
#include "../../net/web.h"

static uint8_t g_buf[2 << 20];

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: web_host selftest | get <url>\n");
        return 2;
    }
    if (!strcmp(argv[1], "selftest")) {
        int f = crypto_selftest();
        printf("crypto selftest: %d failures\n", f);
        return f != 0;
    }
    if (!strcmp(argv[1], "get") && argc > 2) {
        http_resp_t r;
        int rc = http_get(argv[2], g_buf, sizeof(g_buf), &r, 20000);
        if (rc < 0) {
            printf("ERROR %d: %s\n", rc, r.err);
            return 1;
        }
        printf("status %d  type '%s'  %zu bytes%s  %s  redirects %d  %u ms\nurl %s\n", r.status,
               r.content_type, r.len, r.truncated ? " (truncated)" : "",
               r.tls_suite ? tls_suite_name(r.tls_suite) : "plain", r.redirects, r.ms, r.final_url);
        fwrite(r.body, 1, r.len > 600 ? 600 : r.len, stdout);
        printf("\n");
        return 0;
    }
    if (!strcmp(argv[1], "search") && argc > 2) {
        web_result_t res[6];
        const char *eng = "?";
        char err[256];
        int k = web_search(argv[2], res, 5, &eng, err, sizeof(err));
        printf("%d results from %s%s%s\n", k, eng, err[0] ? "  (" : "", err[0] ? err : "");
        if (err[0])
            printf(")\n");
        for (int i = 0; i < k; i++)
            printf("[%d] %s\n    %s\n    %s\n", i + 1, res[i].title, res[i].url, res[i].snippet);
        return k <= 0;
    }
    if (!strcmp(argv[1], "fetch") && argc > 2) {
        static char out[256 * 1024];
        char err[256];
        int n = web_fetch(argv[2], out, sizeof(out), err, sizeof(err));
        if (n < 0) {
            printf("ERROR %d: %s\n", n, err);
            return 1;
        }
        int show = argc > 3 ? atoi(argv[3]) : 1500;
        printf("%d chars%s%s\n%.*s\n", n, err[0] ? " - " : "", err, n < show ? n : show, out);
        return 0;
    }
    return 2;
}
