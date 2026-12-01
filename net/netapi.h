/* net/netapi.h - the transport surface TLS / HTTP / the web tool are written
 * against.  Implemented by net/stack.c (bare metal: e1000 + own TCP/IP) and by
 * scripts/host/net_host.c (Linux sockets), so the whole application layer can
 * be developed and tested natively on the host. */
#ifndef UNIBIT_NETAPI_H
#define UNIBIT_NETAPI_H

#include <stddef.h>
#include <stdint.h>

typedef struct net_conn net_conn;

enum {
    NET_OK = 0,
    NET_ERR_DOWN = -1,      /* no link / not configured */
    NET_ERR_DNS = -2,
    NET_ERR_CONNECT = -3,   /* refused / unreachable */
    NET_ERR_TIMEOUT = -4,
    NET_ERR_RESET = -5,
    NET_ERR_PROTO = -6,     /* TLS / HTTP protocol error */
    NET_ERR_CANCEL = -7,    /* user pressed Ctrl-C */
    NET_ERR_NOMEM = -8,
};

int      netp_connect(const char *host, uint16_t port, int timeout_ms, net_conn **out);
int      netp_send(net_conn *c, const void *p, size_t n);            /* all bytes or <0 */
int      netp_recv(net_conn *c, void *p, size_t n, int timeout_ms);  /* >0, 0 = EOF, <0 */
void     netp_close(net_conn *c);
uint64_t netp_ms(void);                    /* monotonic milliseconds */
void     netp_random(void *p, size_t n);   /* unpredictable bytes (key material) */
int      netp_cancelled(void);             /* user asked to abort (Ctrl-C); sticky */
void     netp_cancel_reset(void);          /* clear it before starting a new operation */
void     netp_log(const char *fmt, ...);   /* debug / progress output */

const char *net_strerror(int err);

#endif
